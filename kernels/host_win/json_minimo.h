// PORTE-395 F6: leitor JSON mínimo do host Windows (cabeçalhos safetensors e config.json do checkpoint).
// Responsabilidades:
//   1. converter um texto JSON em árvore (objeto, lista, texto, número, booleano, nulo), com a ordem das chaves
//      preservada;
//   2. acessores que recusam com exceção o que falta ou tem outro tipo (nada de valor padrão silencioso).
// Sem dependência externa: o host fino roda no Windows só com C++ padrão e HIP.
// @package megakernel.host_win
// @llmdoc Números ficam em double e em texto (inteiros grandes como data_offsets de shards de 3,4 GB cabem exatos no
//   double até 2^53; `inteiro` confere). Escapes \uXXXX viram '?' (os nomes de tensor e as chaves do config são ASCII).
#pragma once
#include <cctype>
#include <cmath>
#include <cstdint>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace megakernel::host_win::json {

/** Valor JSON. */
struct Valor {
    enum class Tipo { NULO, BOOLEANO, NUMERO, TEXTO, LISTA, OBJETO } tipo=Tipo::NULO;
    bool booleano=false;
    double numero=0;
    std::string texto;
    std::vector<Valor> lista;
    std::vector<std::string> chaves;  // objeto: chaves[i] -> valores[i] (vetores paralelos: Valor ainda incompleto aqui)
    std::vector<Valor> valores;

    /**
     * Membro de um objeto.
     *
     * @param chave nome do membro
     * @return const Valor& membro
     * @throws std::runtime_error: não é objeto ou não tem a chave
     */
    const Valor& operator[](const std::string& chave) const {
        if(tipo!=Tipo::OBJETO) throw std::runtime_error("JSON: '"+chave+"' requested from a value that is not an object");
        for(size_t i=0;i<chaves.size();++i) if(chaves[i]==chave) return valores[i];
        throw std::runtime_error("JSON: missing key '"+chave+"'");
    }
    /**
     * Existência de um membro.
     *
     * @param chave nome do membro
     * @return bool objeto com a chave
     */
    bool tem(const std::string& chave) const {
        if(tipo!=Tipo::OBJETO) return false;
        for(const auto& k:chaves) if(k==chave) return true;
        return false;
    }
    /**
     * Inteiro exato.
     *
     * @return int64_t valor
     * @throws std::runtime_error: não é número inteiro representável
     */
    int64_t inteiro() const {
        if(tipo!=Tipo::NUMERO || std::floor(numero)!=numero || std::fabs(numero)>9007199254740992.0)
            throw std::runtime_error("JSON: integer expected");
        return int64_t(numero);
    }
    /**
     * Texto.
     *
     * @return const std::string& texto
     * @throws std::runtime_error: não é texto
     */
    const std::string& str() const {
        if(tipo!=Tipo::TEXTO) throw std::runtime_error("JSON: string expected");
        return texto;
    }
};

/** Analisador recursivo sobre o texto inteiro. */
class Analisador {
public:
    /**
     * Prepara a análise.
     *
     * @param t texto JSON
     */
    explicit Analisador(const std::string& t):s(t) {}
    /**
     * Analisa o documento inteiro.
     *
     * @return Valor raiz
     * @throws std::runtime_error: JSON malformado ou com sobra
     */
    Valor documento() {
        Valor v=valor();
        espaco();
        if(i!=s.size()) falhar("data after the root value");
        return v;
    }
private:
    const std::string& s;
    size_t i=0;
    /** @param m mensagem @return void @throws std::runtime_error sempre */
    [[noreturn]] void falhar(const char* m) { throw std::runtime_error(std::string("malformed JSON (")+m+") at position "+std::to_string(i)); }
    /** Pula espaços. @return void */
    void espaco() { while(i<s.size() && (s[i]==' ' || s[i]=='\n' || s[i]=='\r' || s[i]=='\t')) ++i; }
    /** @param c caractere exigido @return void @throws std::runtime_error ausente */
    void exigir(char c) { espaco(); if(i>=s.size() || s[i]!=c) falhar("expected character"); ++i; }
    /** @return std::string texto entre aspas @throws std::runtime_error malformado */
    std::string texto() {
        exigir('"');
        std::string r;
        while(i<s.size() && s[i]!='"') {
            if(s[i]=='\\') {
                if(++i>=s.size()) falhar("truncated escape");
                const char e=s[i++];
                if(e=='u') { if(i+4>s.size()) falhar("truncated \\u escape"); i+=4; r+='?'; continue; }
                r+=e=='n' ? '\n' : e=='t' ? '\t' : e=='r' ? '\r' : e=='b' ? '\b' : e=='f' ? '\f' : e;
            } else r+=s[i++];
        }
        if(i>=s.size()) falhar("unterminated string");
        ++i;
        return r;
    }
    /** @return Valor próximo valor @throws std::runtime_error malformado */
    Valor valor() {
        espaco();
        if(i>=s.size()) falhar("unexpected end");
        Valor v;
        const char c=s[i];
        if(c=='{') {
            v.tipo=Valor::Tipo::OBJETO;++i;espaco();
            if(i<s.size() && s[i]=='}') { ++i; return v; }
            for(;;) {
                std::string k=texto();
                exigir(':');
                v.chaves.push_back(std::move(k));
                v.valores.push_back(valor());
                espaco();
                if(i<s.size() && s[i]==',') { ++i; continue; }
                exigir('}');
                return v;
            }
        }
        if(c=='[') {
            v.tipo=Valor::Tipo::LISTA;++i;espaco();
            if(i<s.size() && s[i]==']') { ++i; return v; }
            for(;;) {
                v.lista.push_back(valor());
                espaco();
                if(i<s.size() && s[i]==',') { ++i; continue; }
                exigir(']');
                return v;
            }
        }
        if(c=='"') { v.tipo=Valor::Tipo::TEXTO;v.texto=texto(); return v; }
        if(s.compare(i,4,"true")==0) { i+=4;v.tipo=Valor::Tipo::BOOLEANO;v.booleano=true; return v; }
        if(s.compare(i,5,"false")==0) { i+=5;v.tipo=Valor::Tipo::BOOLEANO; return v; }
        if(s.compare(i,4,"null")==0) { i+=4; return v; }
        const size_t ini=i;
        while(i<s.size() && (std::isdigit(static_cast<unsigned char>(s[i])) || s[i]=='-' || s[i]=='+' || s[i]=='.' || s[i]=='e' || s[i]=='E')) ++i;
        if(i==ini) falhar("unknown value");
        v.tipo=Valor::Tipo::NUMERO;v.numero=std::stod(s.substr(ini,i-ini));
        return v;
    }
};

/**
 * Analisa um texto JSON.
 *
 * @param t texto
 * @return Valor raiz
 * @throws std::runtime_error: malformado
 */
inline Valor analisar(const std::string& t) { return Analisador(t).documento(); }

}  // namespace megakernel::host_win::json
