// PORTE-395 HOST-SERVE: programa MKG1 do emissor no host do gfx1151, sem HIP (testável na CPU).
// Responsabilidades:
//   1. ler o MKG1 (`grafo.abi.serializar`) e o manifesto dos buffers que o emissor grava ao lado
//      (runtime/emissor_w8a16_395.py::gravar_programa: id, nome, dtype, categoria, elementos por linha);
//   2. ligar cada buffer a um banco: `peso` → banco do plano por `banco_do_binding` (tamanho e dtype conferidos,
//      imutável); `estado`, `temporario` e `entrada` → banco próprio do programa, zerado na carga (o TRAB do roteador
//      e os estados do ReplaySSM e da QSA começam em zero, como o contrato pede);
//   3. controle I32 [B][4] = {ini, w, modo, p} da recorrência da GDN, escrito pelo host antes de cada passo e avançado
//      depois com os aceitos (port literal de controle_gdn_antes/controle_gdn_depois do emissor, §9.gdnrec).
// @package megakernel.host_win
// @llmdoc A parte HIP (alocação, hipMemset, hipMemcpy do controle e mk_executar) fica no mk395_host.cpp. Os buffers de
//   controle são os de nome terminado em `.controle` (categoria entrada, I32 [B][4]); toda divergência é exceção.
#pragma once
#include <array>
#include <cstdint>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>
#include "leiaute_pesos.h"

namespace megakernel::host_win {

/** Linha do manifesto de um buffer do programa. */
struct BufferManifesto {
    uint32_t id=0;
    std::string nome, dtype, categoria;
    uint64_t elementos=0;
};

/** Ligação de um buffer do programa a um banco. */
struct Ligacao {
    uint32_t buffer=0;
    std::string nome, categoria, banco;  // banco: nome no plano (peso) ou "programa.<nome>" (próprio)
    uint32_t tipo=0;                     // TipoDado do grafo_abi.h (1 F32, 2 BF16, 3 FP8, 4 I32, 5 I64)
    uint64_t elementos=0, bytes=0;
    bool imutavel=false, proprio=false;
    int64_t banco_plano=-1;              // índice em Plano::bancos (peso)
};

/**
 * Largura em bytes e TipoDado de um dtype do emissor.
 *
 * @param dtype f32, bf16, fp8, i32 ou i64
 * @param tipo recebe o TipoDado
 * @return uint32_t bytes por elemento
 * @throws std::runtime_error: dtype desconhecido
 */
inline uint32_t largura_dtype(const std::string& dtype,uint32_t& tipo) {
    if(dtype=="f32") { tipo=1; return 4; }
    if(dtype=="bf16") { tipo=2; return 2; }
    if(dtype=="fp8") { tipo=3; return 1; }
    if(dtype=="i32") { tipo=4; return 4; }
    if(dtype=="i64") { tipo=5; return 8; }
    throw std::runtime_error("dtype do manifesto desconhecido: "+dtype);
}

/**
 * Lê o manifesto (TSV: id, nome, dtype, categoria, elementos; ids 0..n−1 em ordem).
 *
 * @param dados fluxo de bytes do TSV
 * @param rotulo nome exibido em caso de erro
 * @return std::vector<BufferManifesto>
 * @throws std::runtime_error: linha malformada, erro de leitura ou ids fora de ordem
 * @llmdoc Lê do fluxo que ler_manifesto abriu pelo caminho.
 */
inline std::vector<BufferManifesto> ler_linhas_manifesto(std::istream& dados,const std::string& rotulo) {
    std::vector<BufferManifesto> r;
    std::string linha;
    while(std::getline(dados,linha)) {
        if(linha.empty()) continue;
        std::istringstream s(linha);
        BufferManifesto b;
        if(!(s>>b.id>>b.nome>>b.dtype>>b.categoria>>b.elementos) || b.id!=r.size() || !b.elementos)
            throw std::runtime_error("linha do manifesto inválida: "+linha);
        r.push_back(b);
    }
    if(dados.bad() || !dados.eof()) throw std::runtime_error("leitura do manifesto falhou: "+rotulo);
    if(r.empty()) throw std::runtime_error("manifesto vazio: "+rotulo);
    return r;
}

/**
 * Abre e lê o manifesto de um programa.
 * @param caminho arquivo TSV
 * @return Ligações lidas na ordem dos IDs
 * @throws std::runtime_error Arquivo ausente, ilegível ou inválido
 * @llmdoc Usado por todas as formas, inclusive os programas J<n> do lote.
 */
inline std::vector<BufferManifesto> ler_manifesto(const std::filesystem::path& caminho) {
    std::ifstream arquivo(caminho);
    if(!arquivo) throw std::runtime_error("manifesto ausente: "+caminho.string());
    return ler_linhas_manifesto(arquivo,caminho.string());
}

/**
 * Lê o MKG1 e confere o cabeçalho contra o manifesto.
 *
 * @param caminho arquivo MKG1
 * @param nbuffers buffers do manifesto
 * @return std::vector<char> bytes do programa (entrada de mk_executar)
 * @throws std::runtime_error: ausente, sem a assinatura MKG1 ou com outro número de buffers
 * @llmdoc Cabeçalho "<4sIII": assinatura, versão, seções, buffers (grafo/abi.py::serializar); a versão e as seções
 *   são conferidas por mk_executar.
 */
inline std::vector<char> ler_mkg1(const std::filesystem::path& caminho,size_t nbuffers) {
    std::ifstream f(caminho,std::ios::binary);
    if(!f) throw std::runtime_error("MKG1 ausente: "+caminho.string());
    std::vector<char> v((std::istreambuf_iterator<char>(f)),{});
    uint32_t buffers=0;
    if(v.size()<16 || std::memcmp(v.data(),"MKG1",4)) throw std::runtime_error("arquivo sem assinatura MKG1: "+caminho.string());
    std::memcpy(&buffers,v.data()+12,4);
    if(buffers!=nbuffers) throw std::runtime_error("MKG1 com "+std::to_string(buffers)+" buffers e manifesto com "+std::to_string(nbuffers));
    return v;
}

/**
 * Liga os buffers do programa aos bancos do plano (pesos) ou a bancos próprios (o resto).
 *
 * @param p plano da carga
 * @param m manifesto
 * @return std::vector<Ligacao> na ordem dos ids
 * @throws std::runtime_error: peso sem banco, tamanho ou dtype divergente, categoria desconhecida
 * @llmdoc dtype do banco aceito por dtype do emissor: fp8 ← I8, U8_MXFP4, E8M0; f32 ← F32, F32_ESCALA; bf16 ← BF16;
 *   i64 ← I64 (os três vetores do PLE_HASH: layer_multipliers, ngram_heads_vocab_sizes e ngram_heads_offsets, que o
 *   plano sobe como vêm do checkpoint). O tamanho do banco é o do buffer alinhado a 256 B (Plano::banco). `peso` e `entrada` são vínculos readonly (o
 *   contrato do emissor e do harness de admissão: a tabela de páginas da QSA e a tabela do passo do Engram exigem
 *   readonly); o host escreve as entradas com a GPU parada, entre lançamentos.
 */
inline std::vector<Ligacao> ligar_programa(const Plano& p,const std::vector<BufferManifesto>& m) {
    std::vector<Ligacao> r;
    for(const auto& b:m) {
        Ligacao l;
        l.buffer=b.id;l.nome=b.nome;l.categoria=b.categoria;l.elementos=b.elementos;
        const uint32_t largura=largura_dtype(b.dtype,l.tipo);
        if(b.elementos>(UINT64_MAX-255)/largura)
            throw std::runtime_error("bytes do buffer não são representáveis com alinhamento: "+b.nome);
        l.bytes=b.elementos*largura;
        if(b.categoria=="peso") {
            l.banco=banco_do_binding(b.nome);
            const uint32_t i=p.exigir(l.banco);
            const auto& x=p.bancos[i];
            const bool mxfp4_densa_peso = p.gdn_mxfp4 && b.dtype == "fp8" && x.dtype == "U8_MXFP4_DENSA";
            const bool mxfp4_densa_escala = p.gdn_mxfp4 && b.dtype == "f32" && x.dtype == "E8M0_DENSA";
            const bool mxfp4_mtp_exp_peso = p.mtp_moe_mxfp4 && b.dtype == "fp8" && x.dtype == "U8_MXFP4" &&
                                            x.nome.rfind("mtp.moe.", 0) == 0;
            const bool mxfp4_mtp_exp_escala = p.mtp_moe_mxfp4 && b.dtype == "f32" && x.dtype == "E8M0" &&
                                              x.nome.rfind("mtp.moe.", 0) == 0;
            const bool dtype_ok = mxfp4_densa_peso || mxfp4_densa_escala || mxfp4_mtp_exp_peso || mxfp4_mtp_exp_escala ||
                (b.dtype=="fp8" && (x.dtype=="I8" || x.dtype=="U8_MXFP4" || x.dtype=="E8M0")) ||
                (b.dtype=="f32" && (x.dtype=="F32" || x.dtype=="F32_ESCALA")) || (b.dtype=="bf16" && x.dtype=="BF16") ||
                (b.dtype=="i64" && x.dtype=="I64");
            if(!dtype_ok) throw std::runtime_error("peso "+b.nome+" ("+b.dtype+") no banco "+x.nome+" ("+x.dtype+")");
            if(mxfp4_densa_peso) {
                const uint64_t bytes_reais = l.bytes / 2u;
                const uint64_t esperado = (bytes_reais + 255u) / 256u * 256u;
                if((l.bytes & 1u) != 0u || bytes_reais == 0u || esperado != x.bytes)
                    throw std::runtime_error("peso MXFP4 denso "+b.nome+" com "+std::to_string(l.bytes)+
                                             " B originais no banco "+x.nome+" de "+std::to_string(x.bytes)+" B");
                l.elementos = bytes_reais;
                l.bytes = bytes_reais;
            } else if(mxfp4_densa_escala) {
                // Escala E8M0 [N, K/32]: confere forma exata "[N, grupos_k]" e bytes alinhados no banco do plano.
                const std::string prefixo = "[" + std::to_string(l.elementos) + ", ";
                uint64_t grupos_k = 0;
                bool forma_ok = l.elementos > 0 && x.forma.size() > prefixo.size() + 1 &&
                                x.forma.compare(0, prefixo.size(), prefixo) == 0 && x.forma.back() == ']';
                if(forma_ok) {
                    const std::string meio = x.forma.substr(prefixo.size(), x.forma.size() - prefixo.size() - 1);
                    forma_ok = !meio.empty() && std::all_of(meio.begin(), meio.end(), [](unsigned char c){ return c >= '0' && c <= '9'; });
                    if(forma_ok) grupos_k = std::stoull(meio);
                }
                if(!forma_ok || grupos_k == 0 || l.elementos > (UINT64_MAX - 255u) / grupos_k)
                    throw std::runtime_error("escala MXFP4 densa incompatível em "+b.nome+" (forma banco "+x.forma+")");
                const uint64_t bytes_reais = l.elementos * grupos_k;
                const uint64_t esperado = (bytes_reais + 255u) / 256u * 256u;
                if(esperado != x.bytes)
                    throw std::runtime_error("escala MXFP4 densa "+b.nome+" esperava "+std::to_string(esperado)+
                                             " B no banco "+x.nome+" de "+std::to_string(x.bytes)+" B");
                l.tipo = 3;  // uint8 (1 B por elemento) consistente com IndicePrefillGrande e conferir_isolamento
                l.elementos = bytes_reais;
                l.bytes = bytes_reais;
            } else if(mxfp4_mtp_exp_peso) {
                const uint64_t bytes_reais = l.bytes / 2u;
                const uint64_t esperado = (bytes_reais + 255u) / 256u * 256u;
                if((l.bytes & 1u) != 0u || bytes_reais == 0u || esperado != x.bytes)
                    throw std::runtime_error("peso MXFP4 MTP MoE "+b.nome+" com "+std::to_string(l.bytes)+
                                             " B originais no banco "+x.nome+" de "+std::to_string(x.bytes)+" B");
                l.elementos = bytes_reais;
                l.bytes = bytes_reais;
            } else if(mxfp4_mtp_exp_escala) {
                const uint64_t k_exp = (x.nome.find(".down.") != std::string::npos)
                    ? uint64_t(dimensoes_modelo::MOE_INTERMEDIARIO)
                    : uint64_t(dimensoes_modelo::OCULTO);
                const uint64_t bytes_reais = l.elementos * (k_exp / 32u);
                const uint64_t esperado = (bytes_reais + 255u) / 256u * 256u;
                if(esperado != x.bytes)
                    throw std::runtime_error("escala MXFP4 MTP MoE "+b.nome+" esperava "+std::to_string(esperado)+
                                             " B no banco "+x.nome+" de "+std::to_string(x.bytes)+" B");
                l.tipo = 3;
                l.elementos = bytes_reais;
                l.bytes = bytes_reais;
            } else if((l.bytes+255)/256*256!=x.bytes)
                throw std::runtime_error("peso "+b.nome+" com "+std::to_string(l.bytes)+" B no banco "+x.nome+" de "+std::to_string(x.bytes)+" B");
            l.banco_plano=i;l.imutavel=true;
        } else if(b.categoria=="estado" || b.categoria=="temporario" || b.categoria=="entrada") {
            l.banco="programa."+b.nome;l.proprio=true;l.imutavel=b.categoria=="entrada";
        } else throw std::runtime_error("categoria desconhecida no manifesto: "+b.categoria);
        r.push_back(l);
    }
    return r;
}

/** Controle do passo da recorrência da GDN de uma requisição: {ini, w, modo, p}. */
using ControleGDN=std::array<int32_t,4>;

constexpr int32_t GDN_ANEL=8, GDN_CAP_MAX=16;

/**
 * Controle que o host grava antes do passo (port de emissor_w8a16_395.controle_gdn_antes).
 *
 * @param ini início dos registros válidos (0..CAP−1)
 * @param w registros válidos
 * @param p início do histórico da conv no anel de 8
 * @param T tokens do passo
 * @param cap CAP
 * @return ControleGDN {ini, w, modo, p}
 * @throws std::runtime_error: estado fora das faixas ou CAP < 2T no decode
 * @llmdoc modo 2 se T > 4 (prefill); senão modo 1 se w + 2T > CAP, modo 0 nos demais casos.
 */
inline ControleGDN controle_gdn_antes(int32_t ini,int32_t w,int32_t p,int32_t T,int32_t cap) {
    if(!(0<=ini && ini<cap && 0<=w && w<=cap && 0<=p && p<GDN_ANEL && cap<=GDN_CAP_MAX))
        throw std::runtime_error("controle GDN fora das faixas: ini="+std::to_string(ini)+" w="+std::to_string(w)+" p="+std::to_string(p));
    if(T>4) return {ini,w,2,p};
    if(cap<2*T) throw std::runtime_error("CAP="+std::to_string(cap)+" < 2T no decode");
    return {ini,w,w+2*T>cap ? 1 : 0,p};
}

/**
 * Estado {ini, w, p} depois do passo com `aceitos` tokens (port de emissor_w8a16_395.controle_gdn_depois).
 *
 * @param c controle gravado antes do passo
 * @param aceitos tokens aceitos (1..T; T no prefill)
 * @param T tokens do passo
 * @param cap CAP
 * @return std::array<int32_t,3> {ini, w, p}
 * @throws std::runtime_error: aceitos fora de 1..T
 */
inline std::array<int32_t,3> controle_gdn_depois(const ControleGDN& c,int32_t aceitos,int32_t T,int32_t cap) {
    if(aceitos<1 || aceitos>T) throw std::runtime_error("aceitos="+std::to_string(aceitos)+" fora de 1.."+std::to_string(T));
    const int32_t ini=c[0],w=c[1],modo=c[2],p=c[3];
    if(modo==2) return {0,0,(p+3)%GDN_ANEL};
    if(modo==1) return {(ini+w)%cap,aceitos,(p+aceitos)%GDN_ANEL};
    return {ini,w+aceitos,(p+aceitos)%GDN_ANEL};
}

/** Controles de todas as camadas GDN do programa (um por buffer `.controle`, B requisições). */
struct ControlesGDN {
    struct Camada { uint32_t buffer=0; std::vector<std::array<int32_t,3>> estado; std::vector<ControleGDN> atual; };
    std::vector<Camada> camadas;
    int32_t T=1, cap=8;
    /**
     * Acha os buffers de controle (I32 [B][4], nome terminado em `.controle`) e zera o estado (requisição nova).
     *
     * @param ligacoes ligações do programa
     * @param tokens T do passo
     * @param capacidade CAP da recorrência
     * @return void
     * @throws std::runtime_error: controle com elementos fora de múltiplo de 4
     */
    void preparar(const std::vector<Ligacao>& ligacoes,int32_t tokens,int32_t capacidade) {
        T=tokens;cap=capacidade;camadas.clear();
        for(const auto& l:ligacoes) {
            const std::string suf=".controle";
            if(l.nome.size()<suf.size() || l.nome.compare(l.nome.size()-suf.size(),suf.size(),suf)) continue;
            if(l.tipo!=4 || l.elementos%4 || l.categoria!="entrada") throw std::runtime_error("controle GDN fora de I32 [B][4]: "+l.nome);
            Camada c;c.buffer=l.buffer;c.estado.assign(size_t(l.elementos/4),{0,0,0});
            camadas.push_back(c);
        }
    }
    /**
     * Controle de cada camada para o passo (gravar antes do lançamento).
     *
     * @return void
     * @llmdoc `atual` fica inalterado até o próximo `antes`, `depois` só o lê: o laço MTP grava por
     *   ExecutorServe::enfileirar_escrita, cuja cópia termina na cerca do executar, antes desse ponto.
     */
    void antes() {
        for(auto& c:camadas) {
            c.atual.clear();
            for(const auto& e:c.estado) c.atual.push_back(controle_gdn_antes(e[0],e[1],e[2],T,cap));
        }
    }
    /**
     * Avança o estado com os aceitos de cada requisição (todas as camadas aceitam o mesmo).
     *
     * @param aceitos tokens aceitos por requisição
     * @return void
     * @throws std::runtime_error: tamanho divergente
     */
    void depois(const std::vector<int32_t>& aceitos) {
        for(auto& c:camadas) {
            if(aceitos.size()!=c.estado.size()) throw std::runtime_error("aceitos com outro número de requisições");
            for(size_t b=0;b<c.estado.size();++b) c.estado[b]=controle_gdn_depois(c.atual[b],aceitos[b],T,cap);
        }
    }
};

}  // namespace megakernel::host_win
