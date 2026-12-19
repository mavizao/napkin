// Leitura em lote opcional; nenhum export/core existente é alterado aqui.
#pragma once
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <hip/hip_runtime_api.h>
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <utility>
#include <vector>

namespace megakernel::leitura {
struct LeituraGPU { uint64_t endereco, nbytes, offset_destino; };
static_assert(sizeof(LeituraGPU)==24);
static_assert(offsetof(LeituraGPU,offset_destino)==16);
using FaixasProprias=std::vector<std::pair<uint64_t,uint64_t>>; // endereço,tamanho
constexpr uint64_t LIMITE_PADRAO=64ULL*1024*1024;
constexpr uint32_t MAX_LEITURAS=100000;

// Somente metadata/CPU; não chama HIP, não escreve na tabela/destino.
inline uint64_t validar_leituras(const LeituraGPU* leituras,uint32_t n,uint64_t destino_bytes,
        const FaixasProprias& faixas,uint64_t limite=LIMITE_PADRAO,uint32_t alinhamento=1) {
    if (!limite || destino_bytes>limite || destino_bytes>std::numeric_limits<size_t>::max())
        throw std::runtime_error("Destino excede limite de leitura em lote");
    if (!alinhamento || alinhamento>16 || (alinhamento&(alinhamento-1)))
        throw std::runtime_error("Alinhamento deve ser potência de dois em 1–16");
    if (n>MAX_LEITURAS || (n && (!leituras || reinterpret_cast<uintptr_t>(leituras)%alignof(LeituraGPU))))
        throw std::runtime_error("Tabela de leituras ausente/desalinhada/excessiva");
    for (auto f:faixas) if (!f.first || !f.second || f.second>UINT64_MAX-f.first)
        throw std::runtime_error("Allocation própria inválida");
    uint64_t total=0;std::vector<std::pair<uint64_t,uint64_t>> destinos;destinos.reserve(n);
    for (uint32_t i=0;i<n;++i) {
        auto l=leituras[i];
        if (!l.endereco || !l.nbytes || l.nbytes>UINT64_MAX-l.endereco || l.nbytes>std::numeric_limits<size_t>::max())
            throw std::runtime_error("Faixa GPU vazia ou com overflow");
        if (l.endereco%alinhamento || l.offset_destino%alinhamento || l.nbytes%alinhamento)
            throw std::runtime_error("Leitura não respeita alinhamento declarado");
        if (l.offset_destino>destino_bytes || l.nbytes>destino_bytes-l.offset_destino)
            throw std::runtime_error("Faixa fora do destino HOST");
        bool propria=false;
        for (auto f:faixas) {
            if (l.endereco>=f.first && l.endereco-f.first<=f.second && l.nbytes<=f.second-(l.endereco-f.first)) {
                propria=true;break;
            }
        }
        if (!propria) throw std::runtime_error("Leitura fora das alocações da sessão");
        if (l.nbytes>limite-total) throw std::runtime_error("Total de bytes excede limite de leitura em lote");
        total+=l.nbytes;destinos.push_back({l.offset_destino,l.offset_destino+l.nbytes});
    }
    std::sort(destinos.begin(),destinos.end());
    for (size_t i=1;i<destinos.size();++i) if (destinos[i].first<destinos[i-1].second)
        throw std::runtime_error("Destinos de leituras sobrepostos");
    return total;
}

class LeitorLote {
    void* pinned_=nullptr;
    hipStream_t stream_=nullptr;
    uint64_t capacidade_=0,limite_;
    bool falhou_=false;
    static void conferir(hipError_t e) {
        if (e!=hipSuccess) throw std::runtime_error(hipGetErrorString(e));
    }
    void reservar(uint64_t bytes) {
        if (!stream_) conferir(hipStreamCreateWithFlags(&stream_,hipStreamNonBlocking));
        if (bytes<=capacidade_) return;
        uint64_t nova=capacidade_ ? capacidade_ : std::min(limite_,uint64_t(4096));
        while (nova<bytes) nova=nova>limite_/2 ? limite_ : nova*2;
        void* p=nullptr;conferir(hipHostMalloc(&p,size_t(nova),hipHostMallocDefault));
        if (pinned_) {
            auto erro=hipHostFree(pinned_);
            if (erro!=hipSuccess) { hipHostFree(p);conferir(erro); }
        }
        pinned_=p;capacidade_=nova;
    }
public:
    explicit LeitorLote(uint64_t limite=LIMITE_PADRAO):limite_(limite) {
        if (!limite || limite>std::numeric_limits<size_t>::max()) throw std::runtime_error("Limite pinned inválido");
    }
    LeitorLote(const LeitorLote&)=delete;
    LeitorLote& operator=(const LeitorLote&)=delete;
    ~LeitorLote() {
        if (stream_) { hipStreamSynchronize(stream_);hipStreamDestroy(stream_); }
        if (pinned_) hipHostFree(pinned_);
    }
    uint64_t capacidade_pinned() const { return capacidade_; }
    // Chamador segura mutex da sessão e garante que o kernel já concluiu.
    // Destino só é escrito depois de TODAS as cópias e sync terem sucesso.
    void ler(const LeituraGPU* leituras,uint32_t n,void* destino,uint64_t destino_bytes,
             const FaixasProprias& faixas,uint32_t alinhamento=1) {
        if (falhou_) throw std::runtime_error("Leitor invalidado por falha ao drenar stream");
        if (destino_bytes && !destino) throw std::runtime_error("Destino HOST nulo");
        // Valida pointer/count antes de copiar a tabela fornecida pelo chamador.
        if (n>MAX_LEITURAS || (n && (!leituras || reinterpret_cast<uintptr_t>(leituras)%alignof(LeituraGPU))))
            throw std::runtime_error("Tabela de leituras ausente/desalinhada/excessiva");
        std::vector<LeituraGPU> plano;if (n) plano.assign(leituras,leituras+n);
        validar_leituras(plano.data(),n,destino_bytes,faixas,limite_,alinhamento);
        if (!n) return;
        reservar(destino_bytes);
        std::memset(pinned_,0,size_t(destino_bytes)); // Padding determinístico.
        try {
            for (auto l:plano) conferir(hipMemcpyAsync(static_cast<char*>(pinned_)+l.offset_destino,
                reinterpret_cast<const void*>(l.endereco),size_t(l.nbytes),hipMemcpyDeviceToHost,stream_));
            conferir(hipStreamSynchronize(stream_));
        } catch (...) {
            if (hipStreamSynchronize(stream_)!=hipSuccess) falhou_=true;
            throw;
        }
        std::memcpy(destino,pinned_,size_t(destino_bytes));
    }
};
} // namespace megakernel::leitura
