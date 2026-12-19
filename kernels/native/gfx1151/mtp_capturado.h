// Controle finito MTP. Reutiliza forwards: somente move bytes e decide prefixos.
#pragma once
#include <cstdint>

#if defined(__HIPCC__)
#include <hip/hip_runtime.h>
#define MTP_HD __host__ __device__
// Em persistente.hip, --ocup-tid redefine threadIdx; todos os entrypoints MTP
// precisam inicializar o zero opaco antes de ler o índice. Fora desse módulo,
// o helper não altera o código do MTP.
#ifndef MK_OCUP_AUX_INICIAR
#define MK_OCUP_AUX_INICIAR() do {} while (0)
#endif
#else
#define MTP_HD
#endif

namespace megakernel::mtp_capturado {
enum class Etapa : uint32_t {
    INICIAR=0, BOOTSTRAP_ENTRADA=1, BOOTSTRAP_SAIDA=2, CICLO=3,
    DRAFT_ENTRADA=4, DRAFT_SAIDA=5, ALVO_ENTRADA=6, ALVO_SAIDA=7,
    COMPARAR=8, EXTRA_ENTRADA=9, EXTRA_SAIDA=10, PUBLICAR=11, VALIDAR_PUBLICACAO=12
};
enum class Erro : uint32_t {
    NENHUM=0, CONFIGURACAO=1, LOTE=2, CONTROLE=3, COMPRIMENTO=4,
    RUNTIME_ALVO=5, RUNTIME_DRAFT=6, PREFIXO=7
};
struct ControleRequisicao {
    int64_t limite, publicados, publicados_antes, quantidade, prefixo;
    int64_t bootstrap, ciclo, inicio_alvo, inicio_draft;
    int64_t consumos_alvo, consumos_draft, propostas, aceites, ciclos;
    int64_t reservado0, reservado1;
};
static_assert(sizeof(ControleRequisicao)==128);
struct Requisicao {
    int64_t *token_alvo, *token_draft, *greedy_alvo, *greedy_draft;
    float *hidden_alvo, *hidden_draft, *entrada_hidden_draft;
    int64_t *mascara_alvo, *mascara_draft, *comprimento_alvo, *comprimento_draft;
    int64_t *proximo_token;
    float *proximo_hidden;
    int64_t *candidatos;
    float *hidden_candidatos;
    int64_t *verificados;
    float *hidden_verificados;
    int64_t *token_pre;
    float *hidden_pre;
    ControleRequisicao* controle;
};
static_assert(sizeof(Requisicao)==160);
struct FaixaEstado {
    uint8_t *atual, *checkpoints;
    uint64_t bytes;
    uint32_t requisicao, participante;
};
static_assert(sizeof(FaixaEstado)==32);
struct Config {
    Requisicao* requisicoes;
    FaixaEstado* faixas;
    const int64_t* lote;
    const uint32_t *erro_alvo, *erro_draft;
    uint32_t* erro;
    uint32_t max_requisicoes, hidden_elementos, nfaixas, reservado;
};
static_assert(sizeof(Config)==64);

MTP_HD inline void falhar(const Config& c, Erro erro) {
    if (!c.erro)return;
#if defined(__HIP_DEVICE_COMPILE__)
    atomicCAS(c.erro,0u,uint32_t(erro));
#else
    if (!*c.erro)*c.erro=uint32_t(erro);
#endif
}
MTP_HD inline bool configuracao_valida(const Config& c) {
    return c.requisicoes && c.faixas && c.lote && c.erro && c.erro_alvo && c.erro_draft &&
        c.max_requisicoes>=1 && c.max_requisicoes<=8 && c.hidden_elementos>=1 &&
        c.hidden_elementos<=65536 && c.nfaixas && !c.reservado;
}
MTP_HD inline bool requisicao_valida(const Requisicao& r) {
    return r.token_alvo && r.token_draft && r.greedy_alvo && r.greedy_draft &&
        r.hidden_alvo && r.hidden_draft && r.entrada_hidden_draft && r.mascara_alvo &&
        r.mascara_draft && r.comprimento_alvo && r.comprimento_draft && r.proximo_token &&
        r.proximo_hidden && r.candidatos && r.hidden_candidatos && r.verificados &&
        r.hidden_verificados && r.token_pre && r.hidden_pre && r.controle;
}
MTP_HD inline int64_t quantidade_propostas(int64_t restantes) {
    return restantes<=1 ? 0 : (restantes>4 ? 3 : restantes-1);
}
MTP_HD inline int64_t prefixo_confirmado(const int64_t* candidatos, const int64_t* verificados, int64_t q) {
    if (!candidatos || !verificados || q<0 || q>3)return -1;
    int64_t p=0;
    while (p<q && candidatos[p]==verificados[p])++p;
    return p;
}
MTP_HD inline void observar_erro(const Config& c, uint32_t participante, bool ativo) {
    if (ativo && *(participante ? c.erro_draft : c.erro_alvo))
        falhar(c,participante ? Erro::RUNTIME_DRAFT : Erro::RUNTIME_ALVO);
}

// Um único CTA controla todas as requests; entre etapas há ordem de stream.
// O host não lê q/prefixo e não escolhe inputs durante replay.
MTP_HD inline void controlar(const Config& c, uint32_t req, Etapa etapa, uint32_t indice) {
    if (!configuracao_valida(c)) { falhar(c,Erro::CONFIGURACAO);return; }
    if (req>=c.max_requisicoes)return;
    Requisicao& r=c.requisicoes[req];
    if (!requisicao_valida(r)) { falhar(c,Erro::CONFIGURACAO);return; }
    auto& s=*r.controle;
    bool selecionada=int64_t(req)<*c.lote;
    auto mascaras=[&](bool alvo,bool draft) {
        *r.mascara_alvo=(alvo && !*c.erro) ? 0 : -1;
        *r.mascara_draft=(draft && !*c.erro) ? 0 : -1;
    };
    if (etapa==Etapa::INICIAR) {
        s.publicados_antes=s.publicados;s.bootstrap=0;s.ciclo=0;s.quantidade=0;s.prefixo=0;
        *r.token_pre=*r.proximo_token;
        mascaras(false,false);
        if (*c.lote<0 || *c.lote>int64_t(c.max_requisicoes)) { falhar(c,Erro::LOTE);return; }
        if (!selecionada)return;
        if (s.limite<0 || s.limite>1000 || s.publicados<0 || s.publicados>s.limite ||
            s.reservado0 || s.reservado1 || s.consumos_alvo<0 || s.consumos_draft<0) {
            falhar(c,Erro::CONTROLE);return;
        }
        if (!s.publicados) {
            s.inicio_alvo=*r.comprimento_alvo;s.inicio_draft=*r.comprimento_draft;
            if (s.inicio_alvo<0 || s.inicio_alvo>INT64_MAX-1004 || s.inicio_alvo!=s.inicio_draft) {
                falhar(c,Erro::COMPRIMENTO);return;
            }
        }
        int64_t draft_publicados=s.publicados>0 ? s.publicados-1 : 0;
        if (*r.comprimento_alvo!=s.inicio_alvo+s.publicados ||
            *r.comprimento_draft!=s.inicio_draft+draft_publicados) {
            falhar(c,Erro::COMPRIMENTO);return;
        }
        s.bootstrap=!s.publicados && s.limite>0;
        return;
    }
    if (etapa==Etapa::BOOTSTRAP_ENTRADA) {
        mascaras(s.bootstrap,false);
        if (*r.mascara_alvo>=0) { *r.token_alvo=*r.proximo_token;++s.consumos_alvo; }
    } else if (etapa==Etapa::BOOTSTRAP_SAIDA) {
        observar_erro(c,0,*r.mascara_alvo>=0);
        if (!*c.erro && s.bootstrap) {
            if (*r.comprimento_alvo!=s.inicio_alvo+1 || *r.comprimento_draft!=s.inicio_draft) {
                falhar(c,Erro::COMPRIMENTO);return;
            }
            *r.proximo_token=*r.greedy_alvo;s.publicados=1;
        }
    } else if (etapa==Etapa::CICLO) {
        s.ciclo=selecionada && s.publicados<s.limite && !*c.erro;
        s.quantidade=s.ciclo ? quantidade_propostas(s.limite-s.publicados) : 0;
        s.propostas+=s.quantidade;
        mascaras(false,false);
    } else if (etapa==Etapa::DRAFT_ENTRADA) {
        if (indice>2) { falhar(c,Erro::PREFIXO);mascaras(false,false);return; }
        bool ativo=s.ciclo && (indice==0 || int64_t(indice)<s.quantidade);
        mascaras(false,ativo);
        if (*r.mascara_draft>=0) {
            *r.token_draft=indice ? r.candidatos[indice-1] : *r.proximo_token;
            ++s.consumos_draft;
        }
    } else if (etapa==Etapa::DRAFT_SAIDA) {
        if (indice>2) { falhar(c,Erro::PREFIXO);return; }
        observar_erro(c,1,*r.mascara_draft>=0);
        if (!*c.erro && *r.mascara_draft>=0 && int64_t(indice)<s.quantidade)
            r.candidatos[indice]=*r.greedy_draft;
    } else if (etapa==Etapa::ALVO_ENTRADA) {
        if (indice>3) { falhar(c,Erro::PREFIXO);mascaras(false,false);return; }
        mascaras(s.ciclo && int64_t(indice)<=s.quantidade,false);
        if (*r.mascara_alvo>=0) {
            *r.token_alvo=indice ? r.candidatos[indice-1] : *r.proximo_token;
            ++s.consumos_alvo;
        }
    } else if (etapa==Etapa::ALVO_SAIDA) {
        if (indice>3) { falhar(c,Erro::PREFIXO);return; }
        observar_erro(c,0,*r.mascara_alvo>=0);
        if (!*c.erro && *r.mascara_alvo>=0)r.verificados[indice]=*r.greedy_alvo;
    } else if (etapa==Etapa::COMPARAR) {
        if (!*c.erro && s.ciclo) {
            s.prefixo=prefixo_confirmado(r.candidatos,r.verificados,s.quantidade);
            if (s.prefixo<0)falhar(c,Erro::PREFIXO);
        }
    } else if (etapa==Etapa::EXTRA_ENTRADA) {
        bool ativo=s.ciclo && s.quantidade>0 && s.prefixo==s.quantidade;
        mascaras(false,ativo);
        if (*r.mascara_draft>=0) { *r.token_draft=r.candidatos[s.quantidade-1];++s.consumos_draft; }
    } else if (etapa==Etapa::EXTRA_SAIDA) {
        observar_erro(c,1,*r.mascara_draft>=0);
    } else if (etapa==Etapa::VALIDAR_PUBLICACAO) {
        if (*c.erro || !s.ciclo)return;
        if (s.prefixo<0 || s.prefixo>s.quantidade || s.prefixo>3) {
            falhar(c,Erro::PREFIXO);return;
        }
        int64_t proximo=s.publicados+1+s.prefixo;
        if (proximo>s.limite || *r.comprimento_alvo!=s.inicio_alvo+proximo ||
            *r.comprimento_draft!=s.inicio_draft+proximo-1)falhar(c,Erro::COMPRIMENTO);
    } else if (etapa==Etapa::PUBLICAR) {
        if (*c.erro) {
            s.publicados=s.publicados_antes;*r.proximo_token=*r.token_pre;
            mascaras(false,false);return;
        }
        if (!s.ciclo)return;
        int64_t proximo=s.publicados+1+s.prefixo;
        *r.proximo_token=r.verificados[s.prefixo];
        s.publicados=proximo;s.aceites+=s.prefixo;++s.ciclos;
        *r.mascara_alvo=*r.mascara_draft=s.prefixo;
    } else { falhar(c,Erro::CONFIGURACAO);mascaras(false,false); }
}

MTP_HD inline void mover_hidden(const Config& c, uint32_t req, Etapa etapa, uint32_t indice, uint32_t h) {
    if (!configuracao_valida(c) || req>=c.max_requisicoes || h>=c.hidden_elementos)return;
    auto& r=c.requisicoes[req];if (!requisicao_valida(r))return;
    auto& s=*r.controle;uint64_t n=c.hidden_elementos;
    if (etapa==Etapa::INICIAR)r.hidden_pre[h]=r.proximo_hidden[h];
    else if (etapa==Etapa::BOOTSTRAP_SAIDA && !*c.erro && s.bootstrap)
        r.proximo_hidden[h]=r.hidden_alvo[h];
    else if (etapa==Etapa::DRAFT_ENTRADA && !*c.erro && *r.mascara_draft>=0)
        r.entrada_hidden_draft[h]=indice ? r.hidden_candidatos[(indice-1)*n+h] : r.proximo_hidden[h];
    else if (etapa==Etapa::DRAFT_SAIDA && !*c.erro && *r.mascara_draft>=0 && int64_t(indice)<s.quantidade)
        r.hidden_candidatos[indice*n+h]=r.hidden_draft[h];
    else if (etapa==Etapa::ALVO_SAIDA && !*c.erro && *r.mascara_alvo>=0)
        r.hidden_verificados[indice*n+h]=r.hidden_alvo[h];
    else if (etapa==Etapa::EXTRA_ENTRADA && !*c.erro && *r.mascara_draft>=0)
        r.entrada_hidden_draft[h]=r.hidden_candidatos[(s.quantidade-1)*n+h];
    else if (etapa==Etapa::PUBLICAR) {
        if (*c.erro)r.proximo_hidden[h]=r.hidden_pre[h];
        else if (s.ciclo)r.proximo_hidden[h]=r.hidden_verificados[s.prefixo*n+h];
    }
}

// Estados participantes0/1: slot4 pré-replay; 0..3 após âncora+prefixo.
// slot5 extra draft resolve q na GPU, sem parâmetro HOST variável.
// Auditoria participantes2/3: mesmos fontes, destinos separados e slots
// 0..3 por forward; slot4 guarda bootstrap. Nunca participa do restore.
MTP_HD inline int64_t slot_snapshot(const Config& c, const FaixaEstado& f, uint32_t participante, uint32_t slot) {
    if (!configuracao_valida(c) || f.requisicao>=c.max_requisicoes || f.participante!=participante ||
        !f.atual || !f.checkpoints || !f.bytes || slot>5 || participante>3)return -1;
    auto& r=c.requisicoes[f.requisicao];if (!requisicao_valida(r))return -1;
    auto& s=*r.controle;
    if (participante>=2) {
        if (slot>4 || *c.erro)return -1;
        int64_t mascara=(participante&1) ? *r.mascara_draft : *r.mascara_alvo;
        return mascara>=0 ? int64_t(slot) : -1;
    }
    if (slot==4)return int64_t(f.requisicao)<*c.lote ? 4 : -1;
    if (*c.erro || !s.ciclo)return -1;
    auto mascara=participante ? *r.mascara_draft : *r.mascara_alvo;
    if (mascara<0)return -1;
    if (slot==5 && (s.quantidade<1 || s.quantidade>3)) { falhar(c,Erro::PREFIXO);return -1; }
    return slot==5 ? s.quantidade : int64_t(slot);
}
MTP_HD inline int64_t slot_restaurar(const Config& c, const FaixaEstado& f, uint32_t participante) {
    if (!configuracao_valida(c) || f.requisicao>=c.max_requisicoes || f.participante!=participante ||
        !f.atual || !f.checkpoints || !f.bytes || participante>1 || int64_t(f.requisicao)>=*c.lote)return -1;
    auto& r=c.requisicoes[f.requisicao];if (!requisicao_valida(r))return -1;
    auto& s=*r.controle;
    if (s.ciclo && (s.prefixo<0 || s.prefixo>3)) { falhar(c,Erro::PREFIXO);return 4; }
    return *c.erro ? 4 : (s.ciclo ? s.prefixo : -1);
}
} // namespace megakernel::mtp_capturado

#if defined(__HIPCC__)
extern "C" __global__ void mtp_controlar_capturado(megakernel::mtp_capturado::Config c,uint32_t etapa,uint32_t indice) {
    MK_OCUP_AUX_INICIAR();
    using namespace megakernel::mtp_capturado;
    if (blockIdx.x)return;
    if (threadIdx.x==0 && Etapa(etapa)==Etapa::INICIAR && c.erro)*c.erro=0;
    __syncthreads();
    if (!configuracao_valida(c)) {
        if (threadIdx.x==0)falhar(c,Erro::CONFIGURACAO);
        return;
    }
    for (uint32_t req=0;req<c.max_requisicoes;++req) {
        if (threadIdx.x==0)controlar(c,req,Etapa(etapa),indice);
        __syncthreads();
        for (uint32_t h=threadIdx.x;h<c.hidden_elementos;h+=blockDim.x)mover_hidden(c,req,Etapa(etapa),indice,h);
        __syncthreads();
    }
}
extern "C" __global__ void mtp_snapshot_capturado(megakernel::mtp_capturado::Config c,uint32_t participante,uint32_t slot) {
    MK_OCUP_AUX_INICIAR();
    using namespace megakernel::mtp_capturado;
    if (blockIdx.x>=c.nfaixas)return;
    auto& f=c.faixas[blockIdx.x];int64_t s=slot_snapshot(c,f,participante,slot);
    if (s<0)return;
    for (uint64_t i=threadIdx.x;i<f.bytes;i+=blockDim.x)f.checkpoints[uint64_t(s)*f.bytes+i]=f.atual[i];
}
extern "C" __global__ void mtp_restaurar_capturado(megakernel::mtp_capturado::Config c,uint32_t participante) {
    MK_OCUP_AUX_INICIAR();
    using namespace megakernel::mtp_capturado;
    if (blockIdx.x>=c.nfaixas)return;
    auto& f=c.faixas[blockIdx.x];int64_t s=slot_restaurar(c,f,participante);
    if (s<0)return;
    for (uint64_t i=threadIdx.x;i<f.bytes;i+=blockDim.x)f.atual[i]=f.checkpoints[uint64_t(s)*f.bytes+i];
}
#endif
#undef MTP_HD
