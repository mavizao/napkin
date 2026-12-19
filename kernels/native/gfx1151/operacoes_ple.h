// PLE de dispositivo (camada 1): hash dos n-gramas, gather da tabela, gate, resíduo e publicação do estado.
//
// Responsabilidades:
// - os opcodes PLE_HASH, PLE_GATHER, PLE_GATE, PLE_RESIDUAL e PUBLICAR_ESTADO (contratos em validar_ple, corpos em
//   executar_ple), com as formas literais BF16 do gfx942 (ENTRADA_ISOLADA = 1) e as genéricas;
// - as formas do regime a16 do PORTE-395 (DEVICE-SERVE A4.2/A4.3, bloco "PLE no regime a16" abaixo): gate F32
//   vetorizado, resíduo com o RNE BF16 final, normas norm_key/norm_query/norm_conv F32 e a conv com dilatação ngram e
//   histórico BF16, todas com somas e produtos FP32 sem FMA, numa ordem fixa que o host repete bit a bit; a conv
//   também na forma de M tokens seguidos por requisição (DRAFT-M4, verificação do MTP com M = 4);
// - o gather Engram do PORTE-395 (ENGRAM-SERVE): PLE_GATHER que lê as linhas FP8 do nível quente residente na GPU
//   pelos slots que o host resolveu (native/gfx1151/engram/engram_sincrono.h), no lugar da tabela inteira.
// @package megakernel.native.gfx1151
// @llmdoc Incluído por operacoes.h depois dos auxiliares comuns (carregar, arredondar_bf16, faixa_float,
//   mul_f32_isolado, somar_f32_isolado, LDS da união), dentro de megakernel::operadores. Os ganchos das formas a16
//   ficam em operacoes.h (contrato_bf16_ple/executar_bf16_ple do CORPO 16, validar_ple_composto e o switch de
//   executar no CORPO 18, validar_tarefa e o ramo CONVOLUCAO de executar) e em validar_ple/executar_ple (gate). O
//   gather Engram e a publicação a16 do prefixo aceito têm contrato em validar_tarefa (antes do laço genérico)
//   e corpo em executar_ple; a conv M pode preservar o histórico até essa publicação.
#pragma once
#include "ple_linhas_residentes.h"
#include "dimensoes_modelo.h"

namespace megakernel::operadores {
__device__ bool implementado_ple(Opcode op) {
    return op == Opcode::PLE_HASH || op == Opcode::PLE_GATHER || op == Opcode::PLE_GATE ||
        op == Opcode::PLE_RESIDUAL || op == Opcode::PUBLICAR_ESTADO;
}
__device__ int64_t ler_i64_ple(const ConfigRuntime& c, const AcessoGPU& a, uint64_t i) {
    return reinterpret_cast<const int64_t*>(c.vinculos[a.buffer].endereco)[inicio(a)+i];
}
__device__ int64_t* saida_i64_ple(const ConfigRuntime& c, const AcessoGPU& a) {
    return reinterpret_cast<int64_t*>(c.vinculos[a.buffer].endereco)+inicio(a);
}
__device__ bool faixa_i64_ple(const ConfigRuntime& c, const AcessoGPU& a, uint32_t modo, uint64_t n) {
    return a.modo == modo && tamanho(a) == n && n && c.vinculos[a.buffer].dtype == uint32_t(TipoDado::I64);
}
__device__ uint64_t splitmix_ple(uint64_t v) {
    v += 0x9e3779b97f4a7c15ull;
    v = (v^(v>>30))*0xbf58476d1ce4e5b9ull;
    v = (v^(v>>27))*0x94d049bb133111ebull;
    return v^(v>>31);
}
__device__ uint64_t multiplicador_ple(uint32_t i, uint64_t vocab) {
    uint64_t limite=0x7fffffffffffffffull/vocab/2;
    if (!limite) limite=1;
    return 2*(splitmix_ple(1234ull+0x9e3779b97f4a7c15ull*(i+1))%limite)+1;
}
__device__ uint32_t proximo_primo_ple(uint32_t v) {
    for (;;) {
        bool primo=v>=2;
        for (uint32_t d=2;primo && uint64_t(d)*d<=v;++d) primo=v%d!=0;
        if (primo) return v;
        ++v;
    }
}
__device__ uint64_t linhas_ple(uint32_t base, uint32_t heads) {
    uint64_t linhas=0;
    for (uint32_t h=0;h<heads;++h) { base=proximo_primo_ple(base); linhas+=base++; }
    return linhas;
}
// PUBLICAR_ESTADO isolado: snapshots por request precedem qualquer commit.
// 1=ngram I64/context2, 2=conv BF16/history9; nenhum opcode/ABI novo.
__device__ bool validar_publicacao_ple_caller(const ConfigRuntime& c,const TarefaGPU& t) {
    const auto* a=c.acessos+t.acessos_inicio;
    const uint64_t fase=parametro(c,t,Parametro::ENTRADA_ISOLADA),m=parametro(c,t,Parametro::M),
        req=parametro(c,t,Parametro::PARTES),cap=parametro(c,t,Parametro::CONTEXTO),
        write=parametro(c,t,Parametro::K_QUANTIDADE),channels=fase==1?1:dimensoes_modelo::HC_LARGURA,width=fase==1?2:9;
    if(t.opcode!=uint32_t(Opcode::PUBLICAR_ESTADO) || (fase!=1 && fase!=2) ||
       t.acessos_quantidade!=(fase==1?9u:8u) || !req || req>8 ||
       (req==1 ? (m!=1 && m!=4) : (m!=req && m!=4*req)) ||
       (cap!=width && cap!=width+3) || (write!=width && write!=cap))return false;
    const uint32_t value_type=fase==1?uint32_t(TipoDado::I64):uint32_t(TipoDado::BF16);
    const uint64_t n[]={m*channels,req*channels*cap,0,req+1,req,req,req,req,req*width};
    for(uint32_t i=0;i<t.acessos_quantidade;++i) {
        if(a[i].buffer>=c.nbuffers || a[i].modo!=(i==2?3u:i==8?2u:1u))return false;
        const auto& b=c.vinculos[a[i].buffer];
        const uint32_t dtype=i<3?value_type:i==8?uint32_t(TipoDado::I64):uint32_t(TipoDado::I32);
        if(!b.endereco || b.dtype!=dtype || inicio(a[i])>b.elementos ||
           tamanho(a[i])>b.elementos-inicio(a[i]) || (i!=2 && tamanho(a[i])!=n[i]) ||
           ((a[i].modo&2) && b.imutavel))return false;
    }
    // PACOTE-PLE: publicação conv (fase 2) por faixa de canais [inicio, +quantidade) (quantidade 0 = todos). O pool
    // declara a faixa VIRTUAL canal-major [c0*slots*cap, +n*slots*cap) (disjunta entre as faixas; a escrita real são
    // os canais da faixa nas linhas dst), como as faixas virtuais da publicação GDN G2. Exige x e pool disjuntos
    // (o caminho PLE-SERIAL da faixa não tem o laço de aliasing).
    const bool faixa=fase==2 && t.quantidade;
    const uint64_t pool_el=c.vinculos[a[2].buffer].elementos;
    const uint64_t slots=faixa ? (pool_el%(channels*cap) ? 0 : pool_el/(channels*cap)) : tamanho(a[2])/(channels*cap);
    if(faixa && (t.inicio%64 || uint64_t(t.inicio)+t.quantidade>channels || !slots ||
                 inicio(a[2])!=uint64_t(t.inicio)*slots*cap || tamanho(a[2])!=uint64_t(t.quantidade)*slots*cap))return false;
    if(!faixa && (!slots || tamanho(a[2])!=slots*channels*cap))return false;
    const auto read=[&](uint32_t i,uint64_t j) {return reinterpret_cast<const int32_t*>(c.vinculos[a[i].buffer].endereco)[inicio(a[i])+j];};
    if(read(3,0)!=0 || read(3,req)<0 || read(3,req)>int32_t(m))return false;
    for(uint32_t r=0;r<req;++r) {
        const auto start=read(3,r),end=read(3,r+1),src=read(4,r),dst=read(5,r),has=read(6,r),accepted=read(7,r);
        if(start<0 || start>end || end-start>int32_t(m/req) || (has!=0 && has!=1) ||
           (src>=0 && uint64_t(src)>=slots) || (dst>=0 && uint64_t(dst)>=slots))return false;
        const bool valid=dst>=0 && end>start;
        if(valid && write>width && (accepted<1 || accepted>4 || uint64_t(accepted-1)+width>cap))return false;
        if(!valid)continue;
        for(uint32_t s=0;s<req;++s)if(s!=r && read(5,s)>=0 && read(3,s+1)>read(3,s)) {
            if(read(5,s)==dst || (has && src>=0 && read(5,s)==src))return false;
        }
    }
    // Snapshot e destino não podem compartilhar armazenamento: fork/in-place
    // leem o estado inteiro anterior, nunca uma escrita de outro CTA.
    const auto& old=c.vinculos[a[1].buffer];const auto& pool=c.vinculos[a[2].buffer];
    const uint64_t element=fase==1?8:2,old_begin=old.endereco+inicio(a[1])*element;
    if(faixa) {  // pool real inteiro (a faixa declarada é virtual); x também disjunto do pool
        const auto& xb=c.vinculos[a[0].buffer];
        const uint64_t pb=pool.endereco,pn=pool_el*element,xb0=xb.endereco+inicio(a[0])*element,xn=tamanho(a[0])*element;
        return (old_begin+tamanho(a[1])*element<=pb || pb+pn<=old_begin) && (xb0+xn<=pb || pb+pn<=xb0);
    }
    const uint64_t pool_begin=pool.endereco+inicio(a[2])*element;
    return old_begin+ tamanho(a[1])*element<=pool_begin || pool_begin+tamanho(a[2])*element<=old_begin;
}
// PACOTE-PLE: o corpo PLE-SERIAL (fase 2) restrito aos canais [c0, c0+n) da tarefa: para cada (request, canal) os
// mesmos valores nos mesmos destinos (mesma escolha por máscara x / snapshot / 0, mesmo empacotamento); canais
// disjuntos entre as faixas. O validador garante fase 2, write <= 12, x/snapshot/pool disjuntos e a faixa.
__device__ void executar_publicacao_ple_faixa(const ConfigRuntime& c,const TarefaGPU& t) {
    const auto* a=c.acessos+t.acessos_inicio;
    const uint32_t reqs=parametro(c,t,Parametro::PARTES),cap=parametro(c,t,Parametro::CONTEXTO),
        write=parametro(c,t,Parametro::K_QUANTIDADE),channels=dimensoes_modelo::HC_LARGURA,width=9,c0=t.inicio,nc=t.quantidade;
    const auto read=[&](uint32_t i,uint64_t j) {return reinterpret_cast<const int32_t*>(c.vinculos[a[i].buffer].endereco)[inicio(a[i])+j];};
    const uint64_t p_b=c.vinculos[a[2].buffer].endereco;
    int32_t st[8],en[8],ds[8],of[8];bool ha[8];
#pragma unroll
    for(uint32_t r=0;r<8;++r) {
        const bool v=r<reqs;
        st[r]=v?read(3,r):0;en[r]=v?read(3,r+1):0;const int32_t sr=v?read(4,r):-1;ds[r]=v?read(5,r):-1;
        ha[r]=v && read(6,r) && sr>=0;of[r]=(v && write>width)?read(7,r)-1:0;
    }
    const auto* x=reinterpret_cast<const uint16_t*>(c.vinculos[a[0].buffer].endereco)+inicio(a[0]);
    const auto* old0=reinterpret_cast<const uint16_t*>(c.vinculos[a[1].buffer].endereco)+inicio(a[1]);
    auto* pool=reinterpret_cast<uint16_t*>(p_b);
    const uint64_t total=uint64_t(reqs)*nc;
    const int64_t mlin=int64_t(tamanho(a[0])/channels);
    const bool emp=(p_b&7)==0 && cap%4==0,emp12=emp && write==12,emp9=emp && write==9;
    const auto ctl=[&](uint32_t r,int32_t& start,int32_t& end,int32_t& dst,int32_t& offset,bool& has) {
        start=st[0];end=en[0];dst=ds[0];offset=of[0];has=ha[0];
#pragma unroll
        for(uint32_t q=1;q<8;++q)if(r==q){start=st[q];end=en[q];dst=ds[q];offset=of[q];has=ha[q];}
    };
    for(uint64_t rc0=threadIdx.x;rc0<total;rc0+=2*blockDim.x) {
        uint16_t lx[2][12],lo[2][12];int32_t S_[2],E_[2],D_[2],O_[2];bool H_[2],K_[2];uint32_t CH[2];
#pragma unroll
        for(uint32_t u=0;u<2;++u) {
            const uint64_t rc=rc0+u*blockDim.x,rcv=rc<total?rc:0;
            const uint32_t r=uint32_t(rcv/nc),ch=c0+uint32_t(rcv%nc);CH[u]=ch;
            ctl(r,S_[u],E_[u],D_[u],O_[u],H_[u]);K_[u]=rc<total && D_[u]>=0 && E_[u]>S_[u];
            const auto* old=old0+(uint64_t(r)*channels+ch)*cap;
#pragma unroll
            for(uint32_t j=0;j<12;++j) {
                const int64_t pos=int64_t(write>width?S_[u]+1:E_[u])-width+j,oc0=int64_t(O_[u])+width+pos-S_[u];
                const int64_t pc=pos<0?0:(pos>=mlin?mlin-1:pos),oc=oc0<0?0:(oc0>=int64_t(cap)?int64_t(cap)-1:oc0);
                lx[u][j]=x[pc*channels+ch];lo[u][j]=old[oc];
            }
        }
#pragma unroll
        for(uint32_t u=0;u<2;++u) {
            if(!K_[u])continue;
            const uint32_t ch=CH[u];
            uint16_t* state=pool+(uint64_t(D_[u])*channels+ch)*cap;
            uint16_t v[12];
#pragma unroll
            for(uint32_t j=0;j<12;++j) {
                const int64_t pos=int64_t(write>width?S_[u]+1:E_[u])-width+j,old_pos=width+pos-S_[u];
                const uint16_t mx=(pos>=S_[u] && pos<E_[u])?uint16_t(0xffff):uint16_t(0),
                    mo=(pos<S_[u] && H_[u] && old_pos>=0)?uint16_t(0xffff):uint16_t(0);
                v[j]=uint16_t((lx[u][j]&mx)|(lo[u][j]&mo));
            }
            if(emp12 || emp9) {
                const uint64_t ad=p_b+(uint64_t(D_[u])*channels+ch)*cap*2;
                auto* s=reinterpret_cast<uint64_t*>(ad);
                const auto pk=[&](uint32_t b) {
                    return uint64_t(v[b])|(uint64_t(v[b+1])<<16)|(uint64_t(v[b+2])<<32)|(uint64_t(v[b+3])<<48);
                };
                s[0]=pk(0);s[1]=pk(4);
                if(emp12)s[2]=pk(8);
                else reinterpret_cast<uint16_t*>(ad+16)[0]=v[8];
            } else {
#pragma unroll
                for(uint32_t j=0;j<12;++j)if(j<write)state[j]=v[j];
            }
        }
    }
}
__device__ void executar_publicacao_ple_caller(const ConfigRuntime& c,const TarefaGPU& t) {
    const auto* a=c.acessos+t.acessos_inicio;
    const uint32_t fase=parametro(c,t,Parametro::ENTRADA_ISOLADA),reqs=parametro(c,t,Parametro::PARTES),
        cap=parametro(c,t,Parametro::CONTEXTO),write=parametro(c,t,Parametro::K_QUANTIDADE),
        channels=fase==1?1:dimensoes_modelo::HC_LARGURA,width=fase==1?2:9;
    const auto read=[&](uint32_t i,uint64_t j) {return reinterpret_cast<const int32_t*>(c.vinculos[a[i].buffer].endereco)[inicio(a[i])+j];};
    if(fase==2 && t.quantidade) {executar_publicacao_ple_faixa(c,t);return;}
    // PLE-SERIAL (conv, fase 2): os mesmos valores nos mesmos destinos, com os controles lidos uma vez por request e,
    // por canal, todas as leituras (x e snapshot) emitidas antes das gravações; 2 canais por volta. Só com x, snapshot
    // e pool disjuntos (o validador já garante snapshot × pool); senão, o laço abaixo.
    if(fase==2 && write<=12) {
        const uint64_t x_b=c.vinculos[a[0].buffer].endereco+inicio(a[0])*2,x_n=tamanho(a[0])*2,
            p_b=c.vinculos[a[2].buffer].endereco+inicio(a[2])*2,p_n=tamanho(a[2])*2;
        if(x_b+x_n<=p_b || p_b+p_n<=x_b) {
            int32_t st[8],en[8],ds[8],of[8];bool ha[8];  // validar_publicacao_ple_caller: req <= 8
#pragma unroll
            for(uint32_t r=0;r<8;++r) {
                const bool v=r<reqs;
                st[r]=v?read(3,r):0;en[r]=v?read(3,r+1):0;const int32_t sr=v?read(4,r):-1;ds[r]=v?read(5,r):-1;
                ha[r]=v && read(6,r) && sr>=0;of[r]=(v && write>width)?read(7,r)-1:0;
            }
            const auto* x=reinterpret_cast<const uint16_t*>(c.vinculos[a[0].buffer].endereco)+inicio(a[0]);
            const auto* old0=reinterpret_cast<const uint16_t*>(c.vinculos[a[1].buffer].endereco)+inicio(a[1]);
            auto* pool=reinterpret_cast<uint16_t*>(c.vinculos[a[2].buffer].endereco)+inicio(a[2]);
            const uint64_t total=uint64_t(reqs)*channels;
            // Fase 1: todas as cargas (x e snapshot) dos 2 canais da volta, sempre em índices válidos (pos em [0,m),
            // coluna do snapshot em [0,cap)), sem desvio; fase 2: o valor de cada posição por máscara de bits (a mesma
            // escolha do laço original: x se pos em [start,end), snapshot se pos < start com has e old_pos >= 0, senão 0).
            const int64_t mlin=int64_t(tamanho(a[0])/channels);
            // PLE-PUB (empacotamento): com o pool alinhado a 8 bytes e cap múltiplo de 4, toda linha (dst,canal) começa
            // alinhada a 8 bytes; write 12 grava 3 palavras de 64 bits e write 9 grava 2 de 64 + 1 de 16, com os mesmos
            // valores nos mesmos endereços. Qualquer outro caso (cap 9, write fora de {9,12}, base desalinhada) mantém
            // as gravações escalares de 16 bits abaixo.
            const bool emp=(p_b&7)==0 && cap%4==0,emp12=emp && write==12,emp9=emp && write==9;
            const auto ctl=[&](uint64_t rc,int32_t& start,int32_t& end,int32_t& dst,int32_t& offset,bool& has) {
                const uint32_t r=rc/channels;
                start=st[0];end=en[0];dst=ds[0];offset=of[0];has=ha[0];
#pragma unroll
                for(uint32_t q=1;q<8;++q)if(r==q){start=st[q];end=en[q];dst=ds[q];offset=of[q];has=ha[q];}
            };
            for(uint64_t rc0=threadIdx.x;rc0<total;rc0+=2*blockDim.x) {
                uint16_t lx[2][12],lo[2][12];int32_t S_[2],E_[2],D_[2],O_[2];bool H_[2],K_[2];
#pragma unroll
                for(uint32_t u=0;u<2;++u) {
                    const uint64_t rc=rc0+u*blockDim.x,rcv=rc<total?rc:0;const uint32_t ch=rcv%channels;
                    ctl(rcv,S_[u],E_[u],D_[u],O_[u],H_[u]);K_[u]=rc<total && D_[u]>=0 && E_[u]>S_[u];
                    const auto* old=old0+rcv*cap;
#pragma unroll
                    for(uint32_t j=0;j<12;++j) {
                        const int64_t pos=int64_t(write>width?S_[u]+1:E_[u])-width+j,oc0=int64_t(O_[u])+width+pos-S_[u];
                        const int64_t pc=pos<0?0:(pos>=mlin?mlin-1:pos),oc=oc0<0?0:(oc0>=int64_t(cap)?int64_t(cap)-1:oc0);
                        lx[u][j]=x[pc*channels+ch];lo[u][j]=old[oc];
                    }
                }
#pragma unroll
                for(uint32_t u=0;u<2;++u) {
                    if(!K_[u])continue;
                    const uint64_t rc=rc0+u*blockDim.x;const uint32_t ch=rc%channels;
                    uint16_t* state=pool+(uint64_t(D_[u])*channels+ch)*cap;
                    uint16_t v[12];
#pragma unroll
                    for(uint32_t j=0;j<12;++j) {
                        const int64_t pos=int64_t(write>width?S_[u]+1:E_[u])-width+j,old_pos=width+pos-S_[u];
                        const uint16_t mx=(pos>=S_[u] && pos<E_[u])?uint16_t(0xffff):uint16_t(0),
                            mo=(pos<S_[u] && H_[u] && old_pos>=0)?uint16_t(0xffff):uint16_t(0);
                        v[j]=uint16_t((lx[u][j]&mx)|(lo[u][j]&mo));
                    }
                    if(emp12 || emp9) {
                        // Endereço inteiro (com FLAT-GLOBAL nasce global); elemento j nos bits 16*(j%4) da palavra j/4.
                        const uint64_t ad=p_b+(uint64_t(D_[u])*channels+ch)*cap*2;
                        auto* s=reinterpret_cast<uint64_t*>(ad);
                        const auto pk=[&](uint32_t b) {
                            return uint64_t(v[b])|(uint64_t(v[b+1])<<16)|(uint64_t(v[b+2])<<32)|(uint64_t(v[b+3])<<48);
                        };
                        s[0]=pk(0);s[1]=pk(4);
                        if(emp12)s[2]=pk(8);
                        else reinterpret_cast<uint16_t*>(ad+16)[0]=v[8];
                    } else {
#pragma unroll
                        for(uint32_t j=0;j<12;++j)if(j<write)state[j]=v[j];
                    }
                }
            }
            return;
        }
    }
    for(uint64_t rc=threadIdx.x;rc<uint64_t(reqs)*channels;rc+=blockDim.x) {
        const uint32_t r=rc/channels,ch=rc%channels;
        const int32_t start=read(3,r),end=read(3,r+1),src=read(4,r),dst=read(5,r);
        const bool valid=dst>=0 && end>start,has=read(6,r) && src>=0;
        const int32_t offset=write>width?read(7,r)-1:0;
        if(fase==1) {
            const int64_t eos=parametro(c,t,Parametro::EOS);
            const auto* old=reinterpret_cast<const int64_t*>(c.vinculos[a[1].buffer].endereco)+inicio(a[1])+rc*cap;
            auto* context=saida_i64_ple(c,a[8])+r*width;
            int64_t past[2]={eos,eos};
            for(uint32_t j=0;j<width;++j) {if(valid && has)past[j]=old[offset+j];context[j]=past[j];}
            if(!valid)continue;
            auto* state=saida_i64_ple(c,a[2])+uint64_t(dst)*cap;
            for(uint32_t j=0;j<write;++j) {
                const int64_t pos=int64_t(write>width?start+1:end)-width+j;
                state[j]=pos>=start ? (pos<end?ler_i64_ple(c,a[0],pos):eos):past[width+pos-start];
            }
        } else if(valid) {
            const auto* old=reinterpret_cast<const uint16_t*>(c.vinculos[a[1].buffer].endereco)+inicio(a[1])+rc*cap;
            const auto* x=reinterpret_cast<const uint16_t*>(c.vinculos[a[0].buffer].endereco)+inicio(a[0]);
            auto* state=reinterpret_cast<uint16_t*>(c.vinculos[a[2].buffer].endereco)+inicio(a[2])+(uint64_t(dst)*channels+ch)*cap;
            for(uint32_t j=0;j<write;++j) {
                const int64_t pos=int64_t(write>width?start+1:end)-width+j,old_pos=width+pos-start;
                state[j]=pos>=start ? (pos<end?x[pos*channels+ch]:uint16_t(0)):
                    (has && old_pos>=0?old[offset+old_pos]:uint16_t(0));
            }
        }
    }
}
__device__ bool validar_ple_caller(const ConfigRuntime& c,const TarefaGPU& t) {
    const auto op=static_cast<Opcode>(t.opcode);const auto* a=c.acessos+t.acessos_inicio;
    const uint64_t m=parametro(c,t,Parametro::M),ng=parametro(c,t,Parametro::NGRAM),hp=parametro(c,t,Parametro::HEADS_NGRAM);
    if(op==Opcode::PLE_HASH) {
        const uint64_t heads=(ng-1)*hp,req=parametro(c,t,Parametro::PARTES);
        // @llmdoc Prefill de uma requisição: até 64 tokens; starts/contexto e limites multi-request inalterados.
        if(t.acessos_quantidade!=7 || !m || m>64 || ng!=3 || hp!=8 || !req || req>8 ||
           (req>1 && m!=req && m!=4*req)) return false;
        const uint64_t n[]={m,req*(ng-1),req+1,ng,heads,heads,m*heads};
        for(uint32_t i=0;i<7;++i) {
            if(a[i].modo!=(i==6?2u:1u) || tamanho(a[i])!=n[i] ||
               c.vinculos[a[i].buffer].dtype!=(i==2?uint32_t(TipoDado::I32):uint32_t(TipoDado::I64)))return false;
        }
        const auto* starts=reinterpret_cast<const int32_t*>(c.vinculos[a[2].buffer].endereco)+inicio(a[2]);
        if(starts[0]!=0 || (starts[req]<0 || starts[req]>int32_t(m)))return false;
        for(uint32_t r=0;r<req;++r)
            if(starts[r]<0 || starts[r]>starts[r+1] || (req>1 && starts[r+1]-starts[r]>4))return false;
        for(uint32_t h=0;h<heads;++h) {
            const auto size=ler_i64_ple(c,a[4],h),offset=ler_i64_ple(c,a[5],h);
            if(size<=0 || offset<0 || uint64_t(size)+uint64_t(offset)>320001446ull)return false;
        }
        for(uint32_t i=3;i<6;++i)if(!c.vinculos[a[i].buffer].imutavel)return false;
        return true;
    }
    if(op==Opcode::PLE_GATHER) {
        if(t.acessos_quantidade!=4 || !m || m>32 ||
           !faixa_i64_ple(c,a[0],1,m*16) || a[1].modo!=1 || inicio(a[1]) ||
           c.vinculos[a[1].buffer].dtype!=uint32_t(TipoDado::FP8) ||
           !c.vinculos[a[1].buffer].imutavel || c.vinculos[a[1].buffer].elementos!=51200245760ull ||
           !faixa_float(c,a[2],1,1) || !c.vinculos[a[2].buffer].imutavel ||
           !faixa_float(c,a[3],2,m*2560))return false;
        const float scale=arredondar_bf16(ler_float(c,a[2],0));
        if(!__builtin_isfinite(scale) || scale<=0)return false;
        for(uint64_t i=0;i<m*16;++i) {
            const int64_t id=ler_i64_ple(c,a[0],i);
            if(id<0 || uint64_t(id)>=320001536ull)return false;
        }
        return true;
    }
    return false;
}
// P3-CAMADA0 (opt-in --p3c0-ple): mesmas contas por elemento do PLE_HASH/PLE_GATHER literais abaixo, com mais
// paralelismo. HASH: uma thread por (token, head), com as constantes lidas uma vez por thread (antes: uma thread
// por token, 16 restos de 64 bits e leituras dependentes em série). GATHER: a tabela FP8 está na RAM do host
// (empréstimo PLE HOST) e cada linha de 160 B começa em row*160, múltiplo de 16 sobre a base alinhada a página.
// Cada thread lê 16 bytes por carga, até 8 cargas em voo antes de converter (antes: uma carga de 1 byte por
// elemento, em série por thread). A conversão é a mesma por byte (casts BF16 de peso/escala/produto).
__device__ void executar_ple_caller_p3c0(const ConfigRuntime& c,const TarefaGPU& t) {
    const auto* a=c.acessos+t.acessos_inicio;const uint32_t m=parametro(c,t,Parametro::M);
    if(t.opcode==uint32_t(Opcode::PLE_HASH)) {
        const uint32_t reqs=parametro(c,t,Parametro::PARTES),ng=3,hp=8,heads=(ng-1)*hp;
        const int64_t eos=parametro(c,t,Parametro::EOS);
        const auto* starts=reinterpret_cast<const int32_t*>(c.vinculos[a[2].buffer].endereco)+inicio(a[2]);
        for(uint32_t th=threadIdx.x;th<m*heads;th+=blockDim.x) {
            const uint32_t token=th/heads,h=th%heads,ultimo=h/hp+1;
            uint32_t req=0;
            while(req+1<reqs && token>=uint32_t(starts[req+1]))++req;
            const int64_t local=int64_t(token)-starts[req];
            uint64_t mixed=uint64_t(ler_i64_ple(c,a[0],token))*uint64_t(ler_i64_ple(c,a[3],0));bool live=true;
            for(uint32_t shift=1;shift<=ultimo;++shift) {
                const int64_t previous=local>=shift ? ler_i64_ple(c,a[0],token-shift):
                    ler_i64_ple(c,a[1],uint64_t(req)*(ng-1)+(ng-1+local-shift));
                live=live && previous!=eos;
                mixed^=uint64_t(live?previous:eos)*uint64_t(ler_i64_ple(c,a[3],shift));
            }
            const int64_t signed_mixed=__builtin_bit_cast(int64_t,mixed);const int64_t size=ler_i64_ple(c,a[4],h);
            int64_t remainder=signed_mixed%size;if(remainder<0)remainder+=size;
            saida_i64_ple(c,a[6])[token*16+h]=remainder+ler_i64_ple(c,a[5],h);
        }
    } else {
        const auto* table=reinterpret_cast<const uint8_t*>(c.vinculos[a[1].buffer].endereco);
        const float scale=arredondar_bf16(ler_float(c,a[2],0));
        constexpr uint32_t CARGAS=8,GRUPOS=160/16;
        const uint64_t total=uint64_t(m)*16*GRUPOS;  // m*16 linhas x 10 grupos de 16 bytes
        float* out=saida_float(c,a[3]);
        for(uint64_t base=uint64_t(threadIdx.x);base<total;base+=uint64_t(blockDim.x)*CARGAS) {
            uint4 v[CARGAS];
#pragma unroll
            for(uint32_t j=0;j<CARGAS;++j) {
                const uint64_t g=base+uint64_t(j)*blockDim.x;
                if(g<total) {
                    const uint64_t row=uint64_t(ler_i64_ple(c,a[0],g/GRUPOS));
                    v[j]=*reinterpret_cast<const uint4*>(table+row*160+(g%GRUPOS)*16);
                }
            }
#pragma unroll
            for(uint32_t j=0;j<CARGAS;++j) {
                const uint64_t g=base+uint64_t(j)*blockDim.x;
                if(g<total) {
                    const uint8_t* b=reinterpret_cast<const uint8_t*>(&v[j]);
                    float* o=out+g*16;  // i = linha*160 + grupo*16 + k
#pragma unroll
                    for(uint32_t k=0;k<16;++k)o[k]=arredondar_bf16(arredondar_bf16(fp8(b[k]))*scale);
                }
            }
        }
    }
}
__device__ void executar_ple_caller(const ConfigRuntime& c,const TarefaGPU& t) {
    const auto* a=c.acessos+t.acessos_inicio;const uint32_t m=parametro(c,t,Parametro::M);
    // PLE-LOOKUP (gfx950, 16/10/2026) e FRENTE-A-T4C0 (gfx942, 24/10/2026): caminho rápido em todo M. No B4 (M=16) o
    // literal fazia 320 cargas de 1 byte em série por thread e o `ple.lookup` virava um nó de ~1 ms no CP do t4c0
    // (gfx950 PERFIL-MODERNO 0,9 ms; gfx942 OCUPACAO-MI300 §6, 1 016 µs no CTA 170 com a GPU parada). Sem limite de
    // M: a produção é o programa estático (D-P5-11). Mesmos bits (contas por elemento iguais;
    // docs/entregas/porte-gfx950-relatorios/PLE-LOOKUP.md).
    (void)m;executar_ple_caller_p3c0(c,t);return;
    if(t.opcode==uint32_t(Opcode::PLE_HASH)) {
        const uint32_t reqs=parametro(c,t,Parametro::PARTES),ng=3,hp=8;
        const int64_t eos=parametro(c,t,Parametro::EOS);
        for(uint32_t token=threadIdx.x;token<m;token+=blockDim.x) {
            uint32_t req=0;const auto* starts=reinterpret_cast<const int32_t*>(c.vinculos[a[2].buffer].endereco)+inicio(a[2]);
            while(req+1<reqs && token>=uint32_t(starts[req+1]))++req;
            const int64_t local=int64_t(token)-starts[req];
            uint64_t mixed=uint64_t(ler_i64_ple(c,a[0],token))*uint64_t(ler_i64_ple(c,a[3],0));bool live=true;
            for(uint32_t shift=1;shift<ng;++shift) {
                const int64_t previous=local>=shift ? ler_i64_ple(c,a[0],token-shift):
                    ler_i64_ple(c,a[1],uint64_t(req)*(ng-1)+(ng-1+local-shift));
                live=live && previous!=eos;
                mixed^=uint64_t(live?previous:eos)*uint64_t(ler_i64_ple(c,a[3],shift));
                const int64_t signed_mixed=__builtin_bit_cast(int64_t,mixed);
                for(uint32_t head=0;head<hp;++head) {
                    const uint32_t h=(shift-1)*hp+head;const int64_t size=ler_i64_ple(c,a[4],h);
                    int64_t remainder=signed_mixed%size;if(remainder<0)remainder+=size;
                    saida_i64_ple(c,a[6])[token*16+h]=remainder+ler_i64_ple(c,a[5],h);
                }
            }
        }
    } else {
        // Equação do gather FP8 proprietário: casts BF16 de peso/escala/produto.
        const auto* table=reinterpret_cast<const uint8_t*>(c.vinculos[a[1].buffer].endereco);
        const float scale=arredondar_bf16(ler_float(c,a[2],0));
        for(uint64_t i=threadIdx.x;i<uint64_t(m)*2560;i+=blockDim.x) {
            const uint64_t row=uint64_t(ler_i64_ple(c,a[0],i/160));
            saida_float(c,a[3])[i]=arredondar_bf16(arredondar_bf16(fp8(table[row*160+i%160]))*scale);
        }
    }
}
// ===== PLE no regime a16 (PORTE-395 DEVICE-SERVE A4.2/A4.3) =====
// Conta da F5 (modelo/referencia.py::ple sob a ReferenciaA16): key = norma(linear(emb)), query = norma(x),
// score = Σ key·query / √2560, gate = sigmoid(sinal·√max(|score|, 1e-6)), gated = gate·value, conv = SiLU da conv
// de decode com dilatação ngram sobre norma(gated) e histórico BF16, saída = RNE_BF16(x + (gated + conv)). Tudo em
// FP32 com produtos e somas sem FMA (mul_f32_isolado/somar_f32_isolado), divisão e raiz corretamente arredondadas;
// a única função aproximada é o exp2f (v_exp_f32). A ordem de cada redução está descrita no corpo e é a que o host da
// prova (integ/prova_integ_ple.hip) repete.
constexpr uint32_t PLE_A16_H=dimensoes_modelo::OCULTO,PLE_A16_HC=dimensoes_modelo::HC_RAMOS,PLE_A16_B_MAX=64,PLE_A16_KERNEL=4,PLE_A16_DILATACAO=3,PLE_A16_JANELA=9;
constexpr uint32_t PLE_A16_EPS_BITS=0x358637bdu;  // 1e-6f, o eps da F5 (Configuracao.eps)
constexpr float PLE_A16_LOG2E=0x1.715476p+0f;

/**
 * Bytes por elemento de um tipo de vínculo.
 *
 * @param dt tipo do vínculo
 * @return uint64_t 8 (I64), 4 (F32, I32), 2 (BF16) ou 1 (FP8, que também carrega INT8 e MXFP4)
 * @llmdoc Constante nos pontos de chamada (o tipo é literal), então não custa registrador.
 */
__device__ __forceinline__ constexpr uint64_t ple_a16_largura(TipoDado dt) {
    return dt==TipoDado::I64 ? 8 : dt==TipoDado::BF16 ? 2 : dt==TipoDado::FP8 ? 1 : 4;
}

/**
 * Faixa de um acesso num vínculo do tipo pedido, com o endereço inicial alinhado.
 *
 * @param c configuração do runtime
 * @param a acesso
 * @param modo 1 ler, 2 gravar, 3 atualizar
 * @param dt tipo exigido do vínculo (F32, BF16, FP8, I32 ou I64)
 * @param n elementos exigidos
 * @param alinhamento bytes do alinhamento do primeiro elemento
 * @return bool faixa dentro do vínculo, modo e tipo conferidos, gravação só em vínculo mutável
 * @llmdoc Só metadados do descritor (ponteiro, tipo, faixa): serve à classe DESCRITOR da validação.
 */
__device__ inline bool ple_a16_faixa(const ConfigRuntime& c,const AcessoGPU& a,uint32_t modo,TipoDado dt,uint64_t n,
                                     uint32_t alinhamento) {
    if(a.buffer>=c.nbuffers || a.modo!=modo || !n)return false;
    const VinculoGPU& b=c.vinculos[a.buffer];
    const uint64_t largura=ple_a16_largura(dt);
    return b.endereco && b.dtype==uint32_t(dt) && inicio(a)<=b.elementos && tamanho(a)==n &&
        n<=b.elementos-inicio(a) && (!(modo&2) || !b.imutavel) && (b.endereco+inicio(a)*largura)%alinhamento==0;
}

/**
 * Tipo do vínculo de um acesso, sem ler fora da tabela.
 *
 * @param c configuração do runtime
 * @param a acesso
 * @return uint32_t TipoDado do vínculo (0 se o buffer não existe)
 * @llmdoc Usado pelos seletores de forma, que decidem pelo tipo antes do contrato.
 */
__device__ inline uint32_t ple_a16_tipo(const ConfigRuntime& c,const AcessoGPU& a) {
    return a.buffer<c.nbuffers ? c.vinculos[a.buffer].dtype : 0u;
}

/**
 * Divisão FP32 corretamente arredondada, sem contração.
 *
 * @param x dividendo
 * @param y divisor
 * @return float x / y (IEEE RN)
 * @llmdoc A divisão FP32 do HIP é corretamente arredondada por padrão (-fhip-fp32-correctly-rounded-divide-sqrt).
 */
__device__ __forceinline__ float ple_a16_div(float x,float y) {
#pragma clang fp contract(off)
    return x/y;
}

/**
 * Sigmoide da F5 em FP32: 1 / (1 + exp(−x)), com exp(−x) = exp2(−x·log2 e).
 *
 * @param x argumento
 * @return float sigmoide
 * @llmdoc O produto e a soma são RN sem FMA, a divisão é RN; o exp2f é o v_exp_f32 do alvo (a prova o avalia na GPU).
 */
__device__ __forceinline__ float ple_a16_sigmoide(float x) {
    return ple_a16_div(1.0f,somar_f32_isolado(1.0f,exp2f(mul_f32_isolado(-x,PLE_A16_LOG2E))));
}

/**
 * RNE para BF16 com NaN canônico (o .to(torch.bfloat16) da F5), devolvido em FP32.
 *
 * @param x valor FP32
 * @return float valor representável em BF16
 * @llmdoc Mesmo arredondamento do gdn_rne (0x7fc0 no NaN), sem sair do FP32.
 */
__device__ __forceinline__ float ple_a16_rne(float x) {
    return x!=x ? __uint_as_float(0x7fc00000u) : arredondar_bf16(x);
}

/**
 * Seletor do PLE_GATE a16: os três bindings de entrada (key, query, value) são F32.
 *
 * @param c configuração do runtime
 * @param t tarefa
 * @return bool forma a16 pedida (o contrato decide se ela vale)
 * @llmdoc Só com ENTRADA_ISOLADA = 0, HIDDEN = 2560 e HC = 4; o F32 com outra forma segue o genérico de sempre.
 */
__device__ bool ple_gate_a16_forma(const ConfigRuntime& c,const TarefaGPU& t) {
    if(t.opcode!=uint32_t(Opcode::PLE_GATE) || t.acessos_quantidade!=4 || parametro(c,t,Parametro::ENTRADA_ISOLADA) ||
       parametro(c,t,Parametro::HIDDEN)!=PLE_A16_H || parametro(c,t,Parametro::HC)!=PLE_A16_HC)return false;
    const auto* a=c.acessos+t.acessos_inicio;
    for(uint32_t i=0;i<3;++i)if(ple_a16_tipo(c,a[i])!=uint32_t(TipoDado::F32))return false;
    return true;
}

/**
 * Contrato do PLE_GATE a16.
 *
 * @param c configuração do runtime
 * @param t tarefa (ple_gate_a16_forma verdadeira)
 * @return bool forma aceita
 * @llmdoc Acessos: a0 key normada F32 [B][4][2560], a1 query normada F32 [B][4][2560], a2 value F32 [B][2560],
 *   a3 gated F32 [B][4][2560]; 1 ≤ B ≤ 64 (o teto dos GEMV W8A16 da A4.1, sem o B ≤ 8 do genérico); as quatro
 *   faixas alinhadas a 16 B (cargas float4); blockDim múltiplo de 32 (um grupo por meia-wave).
 */
__device__ bool contrato_ple_gate_a16(const ConfigRuntime& c,const TarefaGPU& t) {
    const auto* a=c.acessos+t.acessos_inicio;
    const uint64_t linha=uint64_t(PLE_A16_HC)*PLE_A16_H,b=tamanho(a[0])/linha;
    return blockDim.x%32==0 && b && b<=PLE_A16_B_MAX && tamanho(a[0])==b*linha &&
        ple_a16_faixa(c,a[0],1,TipoDado::F32,b*linha,16) && ple_a16_faixa(c,a[1],1,TipoDado::F32,b*linha,16) &&
        ple_a16_faixa(c,a[2],1,TipoDado::F32,b*PLE_A16_H,16) && ple_a16_faixa(c,a[3],2,TipoDado::F32,b*linha,16);
}

/**
 * PLE_GATE a16: gated[g] = sigmoid(sinal·√max(|score|, 1e-6)) · value[g / 4], score = Σ key·query / √2560.
 *
 * @param c configuração do runtime
 * @param t tarefa (contrato_ple_gate_a16 aceito)
 * @return void
 * @llmdoc Forma vetorizada do PACOTE-PLE do literal (um grupo de 2560 por meia-wave, cargas de 16 B, árvore
 *   __shfl_down), com entradas F32 e sem nenhum arredondamento BF16. Ordem: a lane l soma, em sequência, os produtos
 *   k·q dos elementos 4l + 128i + e (i = 0..19, e = 0..3), começando de 0; depois a árvore s[l] += s[l + d] com
 *   d = 16, 8, 4, 2, 1 e o total da lane 0. score = total / √2560 (√ e divisão RN), sigmoide de ple_a16_sigmoide
 *   (a sigmoid_triton do genérico com operações explícitas) e gated = gate · value (um produto RN por elemento).
 *   Grupos além das meias-waves do bloco seguem em laço (g += blockDim.x / 32).
 */
__device__ __noinline__ void executar_ple_gate_a16(const ConfigRuntime& c,const TarefaGPU& t) {
    const auto* a=c.acessos+t.acessos_inicio;
    const float* pk=reinterpret_cast<const float*>(c.vinculos[a[0].buffer].endereco)+inicio(a[0]);
    const float* pq=reinterpret_cast<const float*>(c.vinculos[a[1].buffer].endereco)+inicio(a[1]);
    const float* pv=reinterpret_cast<const float*>(c.vinculos[a[2].buffer].endereco)+inicio(a[2]);
    float* out=reinterpret_cast<float*>(c.vinculos[a[3].buffer].endereco)+inicio(a[3]);
    constexpr uint32_t VETORES=PLE_A16_H/128,LOTE=(VETORES%5==0) ? 5 : 4;  // float4 por lane, LOTE em voo por vez
    const uint32_t lane=threadIdx.x%32,meias=blockDim.x/32;
    const uint64_t grupos=tamanho(a[0])/PLE_A16_H;
    const float raiz_h=sqrtf(float(PLE_A16_H));
    for(uint64_t g=threadIdx.x/32;g<grupos;g+=meias) {
        const float4* k4=reinterpret_cast<const float4*>(pk+g*PLE_A16_H)+lane;
        const float4* q4=reinterpret_cast<const float4*>(pq+g*PLE_A16_H)+lane;
        float soma=0.0f;
#pragma unroll 1
        for(uint32_t i0=0;i0<VETORES;i0+=LOTE) {
            float4 xk[LOTE],xq[LOTE];
#pragma unroll
            for(uint32_t u=0;u<LOTE;++u) { xk[u]=k4[32*(i0+u)]; xq[u]=q4[32*(i0+u)]; }
#pragma unroll
            for(uint32_t u=0;u<LOTE;++u) {
                soma=somar_f32_isolado(soma,mul_f32_isolado(xk[u].x,xq[u].x));
                soma=somar_f32_isolado(soma,mul_f32_isolado(xk[u].y,xq[u].y));
                soma=somar_f32_isolado(soma,mul_f32_isolado(xk[u].z,xq[u].z));
                soma=somar_f32_isolado(soma,mul_f32_isolado(xk[u].w,xq[u].w));
            }
        }
        for(uint32_t d=16;d;d/=2)soma=somar_f32_isolado(soma,__shfl_down(soma,d,32));
        const float score=ple_a16_div(__shfl(soma,0,32),raiz_h);
        const float sinal=score>0.0f ? 1.0f : score<0.0f ? -1.0f : 0.0f;
        const float gate=ple_a16_sigmoide(mul_f32_isolado(sinal,sqrtf(fmaxf(fabsf(score),1e-6f))));
        const float4* v4=reinterpret_cast<const float4*>(pv+(g/PLE_A16_HC)*PLE_A16_H)+lane;
        float4* o4=reinterpret_cast<float4*>(out+g*PLE_A16_H)+lane;
#pragma unroll 1
        for(uint32_t i0=0;i0<VETORES;i0+=LOTE) {
            float4 xv[LOTE];
#pragma unroll
            for(uint32_t u=0;u<LOTE;++u)xv[u]=v4[32*(i0+u)];
#pragma unroll
            for(uint32_t u=0;u<LOTE;++u)
                o4[32*(i0+u)]=make_float4(mul_f32_isolado(gate,xv[u].x),mul_f32_isolado(gate,xv[u].y),
                                          mul_f32_isolado(gate,xv[u].z),mul_f32_isolado(gate,xv[u].w));
        }
    }
}

/**
 * Seletor do PLE_RESIDUAL a16: PLE_RESIDUAL pedido com CORPO 16 (a publicação BF16 RNE da PLE).
 *
 * @param c configuração do runtime
 * @param t tarefa
 * @return bool forma a16 pedida
 * @llmdoc A saída continua num binding F32 (o resíduo HC do a16 é F32 com valores BF16, o que o combine + norma
 *   do HC lê), então o tipo não distingue a forma: o sinal é o CORPO 16, o mesmo "publicar em BF16 RNE" do caller.
 *   Sem CORPO, o PLE_RESIDUAL genérico continua sem arredondar.
 */
__device__ bool ple_residual_a16_forma(const ConfigRuntime& c,const TarefaGPU& t) {
    return t.opcode==uint32_t(Opcode::PLE_RESIDUAL) && parametro(c,t,Parametro::CORPO)==16;
}

/**
 * Contrato do PLE_RESIDUAL a16 (CORPO 16).
 *
 * @param c configuração do runtime
 * @param t tarefa (ple_residual_a16_forma verdadeira)
 * @return bool forma aceita
 * @llmdoc Acessos: a0 x F32, a1 gated F32, a2 conv F32 (todos de n elementos), a3 saída F32 de n; n múltiplo de 4,
 *   até 64 × 4 × 2560, faixas alinhadas a 16 B.
 */
__device__ bool contrato_ple_residual_a16(const ConfigRuntime& c,const TarefaGPU& t) {
    if(t.acessos_quantidade!=4)return false;
    const auto* a=c.acessos+t.acessos_inicio;
    const uint64_t n=tamanho(a[0]);
    if(!n || n%4 || n>uint64_t(PLE_A16_B_MAX)*PLE_A16_HC*PLE_A16_H)return false;
    for(uint32_t i=0;i<4;++i)if(!ple_a16_faixa(c,a[i],i==3 ? 2 : 1,TipoDado::F32,n,16))return false;
    return true;
}

/**
 * PLE_RESIDUAL a16: saída = RNE_BF16(x + (gated + conv)), gravada em F32.
 *
 * @param c configuração do runtime
 * @param t tarefa (contrato_ple_residual_a16 aceito)
 * @return void
 * @llmdoc As duas somas RN na ordem da F5 e o arredondar_bf16 da ReferenciaA16.ple: bit a bit a conta da F5 com as
 *   mesmas entradas. Cargas e gravações float4.
 */
__device__ __noinline__ void executar_ple_residual_a16(const ConfigRuntime& c,const TarefaGPU& t) {
    const auto* a=c.acessos+t.acessos_inicio;
    const float4* x=reinterpret_cast<const float4*>(reinterpret_cast<const float*>(c.vinculos[a[0].buffer].endereco)+inicio(a[0]));
    const float4* g=reinterpret_cast<const float4*>(reinterpret_cast<const float*>(c.vinculos[a[1].buffer].endereco)+inicio(a[1]));
    const float4* v=reinterpret_cast<const float4*>(reinterpret_cast<const float*>(c.vinculos[a[2].buffer].endereco)+inicio(a[2]));
    float4* y=reinterpret_cast<float4*>(reinterpret_cast<float*>(c.vinculos[a[3].buffer].endereco)+inicio(a[3]));
    const auto r=[](float xi,float gi,float vi){ return ple_a16_rne(somar_f32_isolado(xi,somar_f32_isolado(gi,vi))); };
    for(uint64_t i=threadIdx.x;i<tamanho(a[0])/4;i+=blockDim.x) {
        const float4 xi=x[i],gi=g[i],vi=v[i];
        y[i]=make_float4(r(xi.x,gi.x,vi.x),r(xi.y,gi.y,vi.y),r(xi.z,gi.z,vi.z),r(xi.w,gi.w,vi.w));
    }
}

/**
 * Seletor da norma PLE a16: NORMA CORPO 18 (normas da PLE) com entrada e saída F32.
 *
 * @param c configuração do runtime
 * @param t tarefa
 * @return bool forma a16 pedida
 * @llmdoc O CORPO 18 BF16 (árvore HC do caller) segue como antes; o F32 genérico sem CORPO também.
 */
__device__ bool norma_ple_a16_forma(const ConfigRuntime& c,const TarefaGPU& t) {
    if(t.opcode!=uint32_t(Opcode::NORMA) || t.acessos_quantidade!=3 || parametro(c,t,Parametro::CORPO)!=18)return false;
    const auto* a=c.acessos+t.acessos_inicio;
    return ple_a16_tipo(c,a[0])==uint32_t(TipoDado::F32) && ple_a16_tipo(c,a[2])==uint32_t(TipoDado::F32);
}

/**
 * Contrato da norma PLE a16 (norm_key, norm_query, norm_conv).
 *
 * @param c configuração do runtime
 * @param t tarefa (norma_ple_a16_forma verdadeira)
 * @return bool forma aceita
 * @llmdoc Uma linha de 2560 por tarefa (um ramo HC de uma requisição, como a norma do grafo/decode.py): a0 entrada
 *   F32 alinhada a 16 B, a1 peso BF16 readonly alinhado a 8 B (a linha do ramo no peso [4][2560]), a2 saída F32
 *   alinhada a 16 B; Gemma (1 + peso), eps 1e-6, sem flags, blockDim 128.
 */
__device__ bool contrato_norma_ple_a16(const ConfigRuntime& c,const TarefaGPU& t) {
    const auto* a=c.acessos+t.acessos_inicio;
    return !t.flags && blockDim.x==128 && t.quantidade==PLE_A16_H && parametro(c,t,Parametro::GEMMA)==1 &&
        parametro(c,t,Parametro::EPS_BITS)==PLE_A16_EPS_BITS && ple_a16_faixa(c,a[0],1,TipoDado::F32,PLE_A16_H,16) &&
        ple_a16_faixa(c,a[1],1,TipoDado::BF16,PLE_A16_H,8) && c.vinculos[a[1].buffer].imutavel &&
        ple_a16_faixa(c,a[2],2,TipoDado::F32,PLE_A16_H,16);
}

/**
 * Norma PLE a16: y = (x · 1/√(Σx²/2560 + eps)) · (1 + w), em FP32.
 *
 * @param c configuração do runtime
 * @param t tarefa (contrato_norma_ple_a16 aceito)
 * @return void
 * @llmdoc A operacoes.norm Gemma da F5 em FP32. Ordem: a thread j soma, em sequência a partir de 0, os quadrados dos
 *   elementos 4j + 512i + e (i = 0..4, e = 0..3); árvore s[l] += s[l + d] (d = 16..1) em cada meia-wave; total =
 *   (s0 + s1) + (s2 + s3) das 4 meias-waves; média = total / 2560, inversa = 1 / √(média + eps) (divisões e raiz RN).
 *   Os 4 parciais passam pela LDS da FOLHA (a tarefa anterior já saiu pela barreira do escalonador).
 */
__device__ __noinline__ void executar_norma_ple_a16(const ConfigRuntime& c,const TarefaGPU& t) {
    const auto* a=c.acessos+t.acessos_inicio;
    const float4* x=reinterpret_cast<const float4*>(reinterpret_cast<const float*>(c.vinculos[a[0].buffer].endereco)+inicio(a[0]));
    const uint2* w=reinterpret_cast<const uint2*>(reinterpret_cast<const uint16_t*>(c.vinculos[a[1].buffer].endereco)+inicio(a[1]));
    float4* y=reinterpret_cast<float4*>(reinterpret_cast<float*>(c.vinculos[a[2].buffer].endereco)+inicio(a[2]));
    constexpr uint32_t POR=PLE_A16_H/512;  // 5 float4 por thread
    const uint32_t j=threadIdx.x;
    float4 xv[POR];
#pragma unroll
    for(uint32_t i=0;i<POR;++i)xv[i]=x[j+128*i];
    float soma=0.0f;
#pragma unroll
    for(uint32_t i=0;i<POR;++i) {
        soma=somar_f32_isolado(soma,mul_f32_isolado(xv[i].x,xv[i].x));
        soma=somar_f32_isolado(soma,mul_f32_isolado(xv[i].y,xv[i].y));
        soma=somar_f32_isolado(soma,mul_f32_isolado(xv[i].z,xv[i].z));
        soma=somar_f32_isolado(soma,mul_f32_isolado(xv[i].w,xv[i].w));
    }
    for(uint32_t d=16;d;d/=2)soma=somar_f32_isolado(soma,__shfl_down(soma,d,32));
    MK_LDS_FOLHA(float,parciais,0,4);
    if(j%32==0)parciais[j/32]=soma;
    __syncthreads();
    const float total=somar_f32_isolado(somar_f32_isolado(parciais[0],parciais[1]),somar_f32_isolado(parciais[2],parciais[3]));
    const float media=ple_a16_div(total,float(PLE_A16_H));
    const float inversa=ple_a16_div(1.0f,sqrtf(somar_f32_isolado(media,__uint_as_float(PLE_A16_EPS_BITS))));
    auto bf=[](uint32_t v){ return __uint_as_float(v<<16); };
    const auto y1=[&](float xi,uint32_t wi){ return mul_f32_isolado(mul_f32_isolado(xi,inversa),somar_f32_isolado(1.0f,bf(wi))); };
#pragma unroll
    for(uint32_t i=0;i<POR;++i) {
        const uint2 wv=w[j+128*i];
        y[j+128*i]=make_float4(y1(xv[i].x,wv.x&0xffffu),y1(xv[i].y,wv.x>>16),y1(xv[i].z,wv.y&0xffffu),y1(xv[i].w,wv.y>>16));
    }
}

/**
 * Seletor da conv PLE a16: CONVOLUCAO sem CORPO e sem ENTRADA_ISOLADA com entrada F32 e histórico BF16.
 *
 * @param c configuração do runtime
 * @param t tarefa
 * @return bool forma a16 pedida
 * @llmdoc O histórico BF16 é o estado BF16 do a16 (Estado.conv_ple); o genérico grava histórico F32 e o validador
 *   genérico recusa gravação BF16, então nenhuma forma de antes muda.
 */
__device__ bool conv_ple_a16_forma(const ConfigRuntime& c,const TarefaGPU& t) {
    if(t.opcode!=uint32_t(Opcode::CONVOLUCAO) || t.acessos_quantidade!=4 || parametro(c,t,Parametro::CORPO) ||
       parametro(c,t,Parametro::ENTRADA_ISOLADA))return false;
    const auto* a=c.acessos+t.acessos_inicio;
    return ple_a16_tipo(c,a[0])==uint32_t(TipoDado::F32) && ple_a16_tipo(c,a[2])==uint32_t(TipoDado::BF16);
}

/**
 * Contrato da conv PLE a16 (kernel 4, dilatação ngram = 3, histórico de 9).
 *
 * @param c configuração do runtime
 * @param t tarefa (conv_ple_a16_forma verdadeira)
 * @return bool forma aceita
 * @llmdoc Acessos (os do grafo/decode.py convolucao, quantidade n canais): a0 x F32 [n], a1 peso BF16 readonly
 *   [n][4] alinhado a 8 B, a2 histórico BF16 [n][9] (atualizar, modo 3), a3 saída F32 [n].
 */
__device__ bool contrato_conv_ple_a16(const ConfigRuntime& c,const TarefaGPU& t) {
    const auto* a=c.acessos+t.acessos_inicio;
    const uint64_t n=t.quantidade;
    return n && parametro(c,t,Parametro::KERNEL)==PLE_A16_KERNEL && parametro(c,t,Parametro::DILATACAO)==PLE_A16_DILATACAO &&
        ple_a16_faixa(c,a[0],1,TipoDado::F32,n,4) && ple_a16_faixa(c,a[1],1,TipoDado::BF16,n*PLE_A16_KERNEL,8) &&
        c.vinculos[a[1].buffer].imutavel && ple_a16_faixa(c,a[2],3,TipoDado::BF16,n*PLE_A16_JANELA,2) &&
        ple_a16_faixa(c,a[3],2,TipoDado::F32,n,4);
}

/**
 * Conv PLE a16: y = SiLU(Σ_tap janela[3·tap]·w[tap]) sobre a janela (histórico BF16 de 9, x), e o histórico avança.
 *
 * @param c configuração do runtime
 * @param t tarefa (contrato_conv_ple_a16 aceito)
 * @return void
 * @llmdoc O operacoes.conv_decode da F5 com dilatação 3: janela = (h0..h8, x), taps h0, h3, h6 e x (o x em FP32, sem
 *   arredondar). Soma a partir de 0 na ordem dos taps, produtos e somas RN sem FMA; SiLU = s / (1 + exp(−s)) com
 *   exp(−s) = exp2(−s·log2 e). Histórico novo = (h1..h8, RNE_BF16(x)), o copy_ da janela[1:] para o estado BF16.
 *   Uma thread por canal.
 */
__device__ __noinline__ void executar_conv_ple_a16(const ConfigRuntime& c,const TarefaGPU& t) {
    const auto* a=c.acessos+t.acessos_inicio;
    const float* x=reinterpret_cast<const float*>(c.vinculos[a[0].buffer].endereco)+inicio(a[0]);
    const uint2* w=reinterpret_cast<const uint2*>(reinterpret_cast<const uint16_t*>(c.vinculos[a[1].buffer].endereco)+inicio(a[1]));
    uint16_t* hist=reinterpret_cast<uint16_t*>(c.vinculos[a[2].buffer].endereco)+inicio(a[2]);
    float* y=reinterpret_cast<float*>(c.vinculos[a[3].buffer].endereco)+inicio(a[3]);
    auto bf=[](uint32_t v){ return __uint_as_float(v<<16); };
    for(uint32_t i=threadIdx.x;i<t.quantidade;i+=blockDim.x) {
        uint16_t h[PLE_A16_JANELA];
#pragma unroll
        for(uint32_t k=0;k<PLE_A16_JANELA;++k)h[k]=hist[uint64_t(i)*PLE_A16_JANELA+k];
        const uint2 wv=w[i];
        const float xi=x[i];
        float soma=0.0f;
        soma=somar_f32_isolado(soma,mul_f32_isolado(bf(h[0]),bf(wv.x&0xffffu)));
        soma=somar_f32_isolado(soma,mul_f32_isolado(bf(h[3]),bf(wv.x>>16)));
        soma=somar_f32_isolado(soma,mul_f32_isolado(bf(h[6]),bf(wv.y&0xffffu)));
        soma=somar_f32_isolado(soma,mul_f32_isolado(xi,bf(wv.y>>16)));
        y[i]=ple_a16_div(soma,somar_f32_isolado(1.0f,exp2f(mul_f32_isolado(-soma,PLE_A16_LOG2E))));
#pragma unroll
        for(uint32_t k=0;k+1<PLE_A16_JANELA;++k)hist[uint64_t(i)*PLE_A16_JANELA+k]=h[k+1];
        hist[uint64_t(i)*PLE_A16_JANELA+PLE_A16_JANELA-1]=uint16_t(__float_as_uint(ple_a16_rne(xi))>>16);
    }
}

// Conv PLE a16 de M tokens seguidos por requisição (PORTE-395 DRAFT-M4): a verificação do MTP roda [t, d1, d2, d3]
// como M = 4 tokens do alvo, e a F5 (modelo/mtp.py::verificar_propostas) faz isso como M decodes em sequência, cada
// um com o conv_decode e o copy_ do histórico BF16. Esta forma é a mesma conta numa tarefa: o token j vê o histórico
// depois dos j anteriores, cujo fim são os x anteriores já arredondados a BF16.
constexpr uint32_t PLE_A16_CONV_M_MAX=4;

/**
 * Seletor da conv PLE a16 de M tokens: CONVOLUCAO sem CORPO e sem ENTRADA_ISOLADA, TAMANHO = M de 2 a 4, 2M + 2
 * acessos, entrada F32 e histórico BF16.
 *
 * @param c configuração do runtime
 * @param t tarefa
 * @return bool forma de M tokens pedida (o contrato decide se ela vale)
 * @llmdoc A forma de 1 token (conv_ple_a16_forma) tem 4 acessos e nenhum TAMANHO; esta tem 6, 8 ou 10, então as
 *   duas não se sobrepõem, e o genérico (4 acessos, histórico F32) também não.
 */
__device__ bool conv_ple_a16_m_forma(const ConfigRuntime& c,const TarefaGPU& t) {
    const uint64_t m=parametro(c,t,Parametro::TAMANHO);
    if(t.opcode!=uint32_t(Opcode::CONVOLUCAO) || m<2 || m>PLE_A16_CONV_M_MAX || t.acessos_quantidade!=2*m+2 ||
       parametro(c,t,Parametro::CORPO) || parametro(c,t,Parametro::ENTRADA_ISOLADA))return false;
    const auto* a=c.acessos+t.acessos_inicio;
    return ple_a16_tipo(c,a[0])==uint32_t(TipoDado::F32) && ple_a16_tipo(c,a[m+1])==uint32_t(TipoDado::BF16);
}

/**
 * Contrato da conv PLE a16 de M tokens (kernel 4, dilatação 3, histórico de 9, M = TAMANHO).
 *
 * @param c configuração do runtime
 * @param t tarefa (conv_ple_a16_m_forma verdadeira)
 * @return bool forma aceita
 * @llmdoc Uma requisição e uma faixa de n = quantidade canais, os tokens em linhas de CANAIS = 4 × 2560 (o leiaute
 *   [B·M][10240] da verificação): a0..a(M−1) x F32 [n] do token j, no mesmo binding, com início(a_j) = início(a0) +
 *   j·CANAIS; aM peso BF16 readonly [n][4] alinhado a 8 B; a(M+1) histórico BF16 [n][9] da requisição (atualizar,
 *   modo 3 avança M tokens; modo 1 preserva o histórico para publicar somente o prefixo aceito depois da
 *   verificação); a(M+2)..a(2M+1) saída F32 [n] do token j, no mesmo binding,
 *   que não é o de x, com o mesmo passo de CANAIS. Só metadados (classe DESCRITOR).
 */
__device__ bool contrato_conv_ple_a16_m(const ConfigRuntime& c,const TarefaGPU& t) {
    const auto* a=c.acessos+t.acessos_inicio;
    const uint64_t n=t.quantidade,m=parametro(c,t,Parametro::TAMANHO),canais=uint64_t(PLE_A16_HC)*PLE_A16_H;
    if(!n || n>canais || parametro(c,t,Parametro::KERNEL)!=PLE_A16_KERNEL ||
       parametro(c,t,Parametro::DILATACAO)!=PLE_A16_DILATACAO || parametro(c,t,Parametro::CANAIS)!=canais ||
       !ple_a16_faixa(c,a[m],1,TipoDado::BF16,n*PLE_A16_KERNEL,8) || !c.vinculos[a[m].buffer].imutavel ||
       (a[m+1].modo!=1 && a[m+1].modo!=3) ||
       !ple_a16_faixa(c,a[m+1],a[m+1].modo,TipoDado::BF16,n*PLE_A16_JANELA,2) || a[m+2].buffer==a[0].buffer)return false;
    for(uint64_t j=0;j<m;++j) {
        const AcessoGPU& x=a[j];const AcessoGPU& y=a[m+2+j];
        if(!ple_a16_faixa(c,x,1,TipoDado::F32,n,4) || x.buffer!=a[0].buffer || inicio(x)!=inicio(a[0])+j*canais ||
           !ple_a16_faixa(c,y,2,TipoDado::F32,n,4) || y.buffer!=a[m+2].buffer || inicio(y)!=inicio(a[m+2])+j*canais)
            return false;
    }
    return true;
}

/**
 * Conv PLE a16 de Q tokens de um canal: os Q decodes em sequência da F5 sobre a janela estendida.
 *
 * @param h histórico BF16 [9] do canal antes do passo (lido)
 * @param w peso BF16 [4] do canal (dois uint32 com dois BF16 cada)
 * @param x entrada do token 0 do canal; o token j está em x[j·CANAIS]
 * @param y saída do token 0 do canal; o token j vai para y[j·CANAIS]
 * @param hn histórico BF16 [9] do canal (gravado depois dos Q tokens); nulo preserva o histórico
 * @return void
 * @llmdoc Janela estendida e[0..8] = h, e[9 + j] = RNE_BF16(x_j). O token j soma, a partir de 0 e nesta ordem,
 *   e[j]·w0, e[j + 3]·w1, e[j + 6]·w2 e x_j·w3 (o x_j em FP32, sem arredondar, como na forma de 1 token), produtos e
 *   somas RN sem FMA; y_j = s / (1 + exp2(−s·log2 e)). Histórico novo = e[Q..Q + 8]. Com Q constante todo índice é
 *   literal (nada vai para a scratch). Mesmos bits que Q tarefas de executar_conv_ple_a16 em sequência.
 *   Com hn nulo só as saídas são publicadas; o PUBLICAR_ESTADO a16 aplica depois o prefixo aceito.
 */
template<uint32_t Q>
__device__ __forceinline__ void conv_ple_a16_canal(const uint16_t* h,uint2 w,const float* x,float* y,uint16_t* hn) {
    constexpr uint64_t CANAIS=uint64_t(PLE_A16_HC)*PLE_A16_H;
    auto bf=[](uint32_t v){ return __uint_as_float(v<<16); };
    uint32_t e[PLE_A16_JANELA+Q];
    float xv[Q];
#pragma unroll
    for(uint32_t k=0;k<PLE_A16_JANELA;++k)e[k]=h[k];
#pragma unroll
    for(uint32_t j=0;j<Q;++j) { xv[j]=x[j*CANAIS]; e[PLE_A16_JANELA+j]=__float_as_uint(ple_a16_rne(xv[j]))>>16; }
    const float w0=bf(w.x&0xffffu),w1=bf(w.x>>16),w2=bf(w.y&0xffffu),w3=bf(w.y>>16);
#pragma unroll
    for(uint32_t j=0;j<Q;++j) {
        float soma=0.0f;
        soma=somar_f32_isolado(soma,mul_f32_isolado(bf(e[j]),w0));
        soma=somar_f32_isolado(soma,mul_f32_isolado(bf(e[j+PLE_A16_DILATACAO]),w1));
        soma=somar_f32_isolado(soma,mul_f32_isolado(bf(e[j+2*PLE_A16_DILATACAO]),w2));
        soma=somar_f32_isolado(soma,mul_f32_isolado(xv[j],w3));
        y[j*CANAIS]=ple_a16_div(soma,somar_f32_isolado(1.0f,exp2f(mul_f32_isolado(-soma,PLE_A16_LOG2E))));
    }
    if(hn) {
#pragma unroll
        for(uint32_t k=0;k<PLE_A16_JANELA;++k)hn[k]=uint16_t(e[Q+k]);
    }
}

/**
 * Conv PLE a16 de M tokens de uma requisição e de uma faixa de canais.
 *
 * @param c configuração do runtime
 * @param t tarefa (contrato_conv_ple_a16_m aceito)
 * @return void
 * @llmdoc Uma thread por canal; o M do TAMANHO escolhe a instância de conv_ple_a16_canal (2, 3 ou 4), sem índice de
 *   registrador variável. Cada thread lê o histórico inteiro antes de gravá-lo, e os canais são disjuntos.
 *   Histórico em modo 1 é somente leitura: permite verificar o bloco e publicar o prefixo depois do aceite.
 */
__device__ __noinline__ void executar_conv_ple_a16_m(const ConfigRuntime& c,const TarefaGPU& t) {
    const auto* a=c.acessos+t.acessos_inicio;
    const uint32_t m=uint32_t(parametro(c,t,Parametro::TAMANHO));
    const float* x=reinterpret_cast<const float*>(c.vinculos[a[0].buffer].endereco)+inicio(a[0]);
    const uint2* w=reinterpret_cast<const uint2*>(reinterpret_cast<const uint16_t*>(c.vinculos[a[m].buffer].endereco)+inicio(a[m]));
    uint16_t* hist=reinterpret_cast<uint16_t*>(c.vinculos[a[m+1].buffer].endereco)+inicio(a[m+1]);
    float* y=reinterpret_cast<float*>(c.vinculos[a[m+2].buffer].endereco)+inicio(a[m+2]);
    for(uint32_t i=threadIdx.x;i<t.quantidade;i+=blockDim.x) {
        uint16_t h[PLE_A16_JANELA];
        uint16_t* hi=hist+uint64_t(i)*PLE_A16_JANELA;
#pragma unroll
        for(uint32_t k=0;k<PLE_A16_JANELA;++k)h[k]=hi[k];
        uint16_t* destino=a[m+1].modo==3 ? hi : nullptr;
        if(m==2) conv_ple_a16_canal<2>(h,w[i],x+i,y+i,destino);
        else if(m==3) conv_ple_a16_canal<3>(h,w[i],x+i,y+i,destino);
        else conv_ple_a16_canal<4>(h,w[i],x+i,y+i,destino);
    }
}

/**
 * Seletor da publicação a16 do prefixo do bloco MTP, depois da verificação.
 *
 * @param c configuração @param t tarefa
 * @return bool forma pedida
 * @llmdoc PUBLICAR_ESTADO sem CORPO/ENTRADA_ISOLADA, TAMANHO 2..4, M entradas F32, histórico BF16 e num_bonus I32.
 *   O histórico deve ser o anterior à conv M em modo 1, ou um snapshot restaurado, nunca o fim especulativo.
 */
__device__ bool publicar_ple_a16_forma(const ConfigRuntime& c,const TarefaGPU& t) {
    const uint64_t m=parametro(c,t,Parametro::TAMANHO);
    if(t.opcode!=uint32_t(Opcode::PUBLICAR_ESTADO) || m<2 || m>PLE_A16_CONV_M_MAX || t.acessos_quantidade!=m+2 ||
       parametro(c,t,Parametro::CORPO) || parametro(c,t,Parametro::ENTRADA_ISOLADA))return false;
    const auto* a=c.acessos+t.acessos_inicio;
    return ple_a16_tipo(c,a[0])==uint32_t(TipoDado::F32) && ple_a16_tipo(c,a[m])==uint32_t(TipoDado::BF16);
}

/**
 * Disjunção física entre dois acessos já conferidos por ple_a16_faixa.
 *
 * @param c configuração @param a primeiro acesso @param b segundo acesso
 * @return bool intervalos de bytes disjuntos, inclusive entre vínculos de ids diferentes
 * @llmdoc A diferença entre endereços evita somar o tamanho à ponta superior do intervalo.
 */
__device__ inline bool ple_a16_disjuntos(const ConfigRuntime& c,const AcessoGPU& a,const AcessoGPU& b) {
    const uint64_t la=ple_a16_largura(static_cast<TipoDado>(c.vinculos[a.buffer].dtype)),lb=ple_a16_largura(static_cast<TipoDado>(c.vinculos[b.buffer].dtype));
    const uint64_t pa=c.vinculos[a.buffer].endereco+inicio(a)*la,pb=c.vinculos[b.buffer].endereco+inicio(b)*lb;
    return pa<=pb ? pb-pa>=tamanho(a)*la : pa-pb>=tamanho(b)*lb;
}

/**
 * Contrato completo da publicação PLE a16, incluindo o aceite vivo produzido pelo CORPO 64.
 *
 * @param c configuração @param t tarefa
 * @return bool descritor e num_bonus válidos
 * @llmdoc M linhas x F32 de n canais, stride CANAIS=10240; histórico BF16 [n][9] modo 3; num_bonus I32 [1] em
 *   0..M-1. Publica p=1+num_bonus tokens (âncora incluída). A leitura do aceite ocorre no dequeue, classe VIVA.
 *   Histórico disjunto fisicamente das entradas e do aceite; faixas/mutabilidade/alinhamentos conferidos antes da leitura.
 */
__device__ bool contrato_publicar_ple_a16(const ConfigRuntime& c,const TarefaGPU& t) {
    if(!publicar_ple_a16_forma(c,t))return false;
    const auto* a=c.acessos+t.acessos_inicio;
    const uint64_t n=t.quantidade,m=parametro(c,t,Parametro::TAMANHO),canais=uint64_t(PLE_A16_HC)*PLE_A16_H;
    if(!n || n>canais || parametro(c,t,Parametro::CANAIS)!=canais ||
       parametro(c,t,Parametro::KERNEL)!=PLE_A16_KERNEL || parametro(c,t,Parametro::DILATACAO)!=PLE_A16_DILATACAO ||
       !ple_a16_faixa(c,a[m],3,TipoDado::BF16,n*PLE_A16_JANELA,2) ||
       !ple_a16_faixa(c,a[m+1],1,TipoDado::I32,1,4) || !ple_a16_disjuntos(c,a[m],a[m+1]))return false;
    for(uint64_t j=0;j<m;++j)
        if(!ple_a16_faixa(c,a[j],1,TipoDado::F32,n,4) || a[j].buffer!=a[0].buffer ||
           inicio(a[j])!=inicio(a[0])+j*canais || !ple_a16_disjuntos(c,a[j],a[m]))return false;
    const int32_t bonus=reinterpret_cast<const int32_t*>(c.vinculos[a[m+1].buffer].endereco)[inicio(a[m+1])];
    return bonus>=0 && uint64_t(bonus)<m;
}

/**
 * Publicação de P tokens consumidos de um canal, com índices constantes.
 *
 * @param hist histórico BF16 [9] antes do bloco @param x entrada F32 do primeiro token deste canal
 * @return void
 * @llmdoc Primeiro carrega toda a nova janela e só então escreve: histórico[k+P] ou RNE(x[k+P-9]); P=1..4.
 *   Não calcula conv nem SiLU novamente, não usa LDS e não grava entradas ou posições além dos nove elementos.
 */
template<uint32_t P>
__device__ __forceinline__ void publicar_ple_a16_canal(uint16_t* hist,const float* x) {
    constexpr uint64_t CANAIS=uint64_t(PLE_A16_HC)*PLE_A16_H;
    uint16_t novo[PLE_A16_JANELA];
#pragma unroll
    for(uint32_t k=0;k<PLE_A16_JANELA-P;++k)novo[k]=hist[k+P];
#pragma unroll
    for(uint32_t j=0;j<P;++j)novo[PLE_A16_JANELA-P+j]=uint16_t(__float_as_uint(ple_a16_rne(x[j*CANAIS]))>>16);
#pragma unroll
    for(uint32_t k=0;k<PLE_A16_JANELA;++k)hist[k]=novo[k];
}

/**
 * Publica o histórico do prefixo aceito depois da conv especulativa em modo somente leitura.
 *
 * @param c configuração @param t tarefa admitida por contrato_publicar_ple_a16
 * @return void
 * @llmdoc Uma thread por canal; num_bonus=0 publica só a âncora, num_bonus=3 publica os quatro tokens. O programa deve
 *   ordenar esta tarefa depois da conv e da verificação; o estado anterior e normc ficam vivos até a publicação.
 */
__device__ __noinline__ void executar_publicar_ple_a16(const ConfigRuntime& c,const TarefaGPU& t) {
    const auto* a=c.acessos+t.acessos_inicio;
    const uint32_t m=uint32_t(parametro(c,t,Parametro::TAMANHO));
    const uint32_t p=uint32_t(reinterpret_cast<const int32_t*>(c.vinculos[a[m+1].buffer].endereco)[inicio(a[m+1])])+1;
    const float* x=reinterpret_cast<const float*>(c.vinculos[a[0].buffer].endereco)+inicio(a[0]);
    uint16_t* hist=reinterpret_cast<uint16_t*>(c.vinculos[a[m].buffer].endereco)+inicio(a[m]);
    for(uint32_t i=threadIdx.x;i<t.quantidade;i+=blockDim.x) {
        uint16_t* h=hist+uint64_t(i)*PLE_A16_JANELA;
        if(p==1)publicar_ple_a16_canal<1>(h,x+i);
        else if(p==2)publicar_ple_a16_canal<2>(h,x+i);
        else if(p==3)publicar_ple_a16_canal<3>(h,x+i);
        else publicar_ple_a16_canal<4>(h,x+i);
    }
}

// ===== Gather da PLE sobre o nível quente do Engram (PORTE-395 ENGRAM-SERVE) =====
// A tabela n-gram FP8 (51,2 GB) não cabe na GPU junto do modelo. O host (native/gfx1151/engram/engram_sincrono.h)
// calcula os ids do passo pelo mesmo hash do PLE_HASH, resolve cada um no nível quente (buffer FP8 [S][160] residente
// na GPU, diretório LRU no host), grava as linhas que faltam nos slots e escreve a tabela do passo (ids e slots) antes
// do lançamento. Esta forma lê as linhas pelos slots e desquantiza como a desquantizar_fp8_por_tensor da F5.
constexpr uint32_t PLE_ENGRAM_LARGURA=dimensoes_modelo::ENGRAM_LARGURA,PLE_ENGRAM_CABECAS=dimensoes_modelo::ENGRAM_CABECAS,PLE_ENGRAM_M_MAX=64,PLE_ENGRAM_GRUPOS=PLE_ENGRAM_LARGURA/16;
constexpr uint64_t PLE_ENGRAM_LINHAS_LOGICAS=320001446ull;  // Σ ngram_heads_vocab_sizes do checkpoint

/**
 * Seletor do gather Engram: PLE_GATHER do caller (ENTRADA_ISOLADA = 1) com 6 acessos.
 *
 * @param c configuração do runtime
 * @param t tarefa
 * @return bool forma pedida (o contrato decide se ela vale)
 * @llmdoc O caller de 4 acessos (tabela FP8 inteira num binding) segue como antes; a contagem de acessos é o sinal,
 *   como no embedding INT8 do CORPO 60. Nenhum parâmetro novo.
 */
__device__ bool ple_gather_engram_forma(const ConfigRuntime& c,const TarefaGPU& t) {
    return t.opcode==uint32_t(Opcode::PLE_GATHER) && t.acessos_quantidade==6 &&
        parametro(c,t,Parametro::ENTRADA_ISOLADA)==1;
}

/**
 * Contrato do gather Engram (o validador inteiro roda na admissão: lê os ids do hash, valor da lista).
 *
 * @param c configuração do runtime
 * @param t tarefa (ple_gather_engram_forma verdadeira)
 * @return bool forma aceita
 * @llmdoc Parâmetro M = m tokens do passo (1..64, o teto do PLE_HASH caller); n = 16·m entradas na ordem do hash
 *   (token·16 + cabeça). Acessos:
 *   a0 ids do PLE_HASH caller, I64 [n], ler;
 *   a1 ids do host, I64 [n], ler, vínculo readonly (escrito pelo host antes do lançamento);
 *   a2 slots do nível quente, I32 [n], ler, readonly, alinhado a 4 B;
 *   a3 nível quente, FP8 [S·160] inteiro (início 0, quantidade = elementos, S ≥ 1, S < 2³¹), ler, readonly,
 *      alinhado a 16 B: a linha do slot s ocupa os bytes [160·s, 160·s + 160);
 *   a4 escala da tabela, F32 [1], ler, readonly: o valor tem de ser exatamente um BF16 finito e positivo;
 *   a5 emb, BF16 [m·2560], gravar, alinhado a 16 B (a entrada do key/value W8A16 da A4.1).
 *   Por entrada i: ids do hash e do host iguais, id em [0, 320001446) e slot em [0, S). Qualquer falha é
 *   DESCRITOR_INVALIDO na admissão da tarefa; o conteúdo do slot é responsabilidade do diretório do host.
 */
__device__ bool contrato_ple_gather_engram(const ConfigRuntime& c,const TarefaGPU& t) {
    const auto* a=c.acessos+t.acessos_inicio;
    const uint64_t m=parametro(c,t,Parametro::M),n=m*PLE_ENGRAM_CABECAS;
    if(!m || m>PLE_ENGRAM_M_MAX || a[3].buffer>=c.nbuffers)return false;
    const VinculoGPU& q=c.vinculos[a[3].buffer];
    const uint64_t s=q.elementos/PLE_ENGRAM_LARGURA;
    if(!ple_a16_faixa(c,a[0],1,TipoDado::I64,n,8) || !ple_a16_faixa(c,a[1],1,TipoDado::I64,n,8) ||
       !ple_a16_faixa(c,a[2],1,TipoDado::I32,n,4) || !ple_a16_faixa(c,a[3],1,TipoDado::FP8,q.elementos,16) ||
       !ple_a16_faixa(c,a[4],1,TipoDado::F32,1,4) || !ple_a16_faixa(c,a[5],2,TipoDado::BF16,m*PLE_A16_H,16) ||
       inicio(a[3]) || !s || q.elementos%PLE_ENGRAM_LARGURA || s>0x7fffffffull || !c.vinculos[a[1].buffer].imutavel ||
       !c.vinculos[a[2].buffer].imutavel || !q.imutavel || !c.vinculos[a[4].buffer].imutavel)return false;
    const float escala=ler_float(c,a[4],0);
    if(!__builtin_isfinite(escala) || escala<=0.0f || __float_as_uint(escala)&0xffffu)return false;
    const int32_t* slots=reinterpret_cast<const int32_t*>(c.vinculos[a[2].buffer].endereco)+inicio(a[2]);
    for(uint64_t i=0;i<n;++i) {
        const int64_t id=ler_i64_ple(c,a[0],i);
        if(id!=ler_i64_ple(c,a[1],i) || id<0 || uint64_t(id)>=PLE_ENGRAM_LINHAS_LOGICAS || slots[i]<0 ||
           uint64_t(slots[i])>=s)return false;
    }
    return true;
}

/**
 * Gather Engram: emb[i·160 + k] = BF16 RNE(fp8(linha do slot i)[k] · escala), i = token·16 + cabeça.
 *
 * @param c configuração do runtime
 * @param t tarefa (contrato_ple_gather_engram aceito)
 * @return void
 * @llmdoc A desquantizar_fp8_por_tensor da F5: o FP8 E4M3 é exato em FP32, o produto pela escala BF16 é exato (4 × 8
 *   bits de mantissa) e há um só arredondamento, o RNE para BF16 (NaN canônico 0x7fc0; o host recusa linha com código
 *   NaN, como a F5). Uma volta por grupo de 16 bytes da linha (10 por linha): uma carga de 16 B do nível quente e duas
 *   gravações de 16 B do emb. Fora de linha, sem LDS.
 */
__device__ __noinline__ void executar_ple_gather_engram(const ConfigRuntime& c,const TarefaGPU& t) {
    const auto* a=c.acessos+t.acessos_inicio;
    const uint64_t total=parametro(c,t,Parametro::M)*PLE_ENGRAM_CABECAS*PLE_ENGRAM_GRUPOS;
    const int32_t* slots=reinterpret_cast<const int32_t*>(c.vinculos[a[2].buffer].endereco)+inicio(a[2]);
    const uint8_t* quente=reinterpret_cast<const uint8_t*>(c.vinculos[a[3].buffer].endereco);
    const float escala=ler_float(c,a[4],0);
    uint4* emb=reinterpret_cast<uint4*>(reinterpret_cast<uint16_t*>(c.vinculos[a[5].buffer].endereco)+inicio(a[5]));
    const auto bf16=[&](uint8_t b){ return __float_as_uint(ple_a16_rne(mul_f32_isolado(fp8(b),escala)))>>16; };
    for(uint64_t g=threadIdx.x;g<total;g+=blockDim.x) {
        const uint64_t slot=uint64_t(slots[g/PLE_ENGRAM_GRUPOS]);
        const uint4 v=*reinterpret_cast<const uint4*>(quente+slot*PLE_ENGRAM_LARGURA+(g%PLE_ENGRAM_GRUPOS)*16);
        const uint32_t p[4]={v.x,v.y,v.z,v.w};
        uint32_t w[8];
#pragma unroll
        for(uint32_t k=0;k<8;++k) {
            const uint32_t par=p[k/2]>>(16*(k%2));
            w[k]=bf16(uint8_t(par&0xffu))|(bf16(uint8_t((par>>8)&0xffu))<<16);
        }
        emb[2*g]=make_uint4(w[0],w[1],w[2],w[3]);
        emb[2*g+1]=make_uint4(w[4],w[5],w[6],w[7]);
    }
}

__device__ bool validar_ple(const ConfigRuntime& c, const TarefaGPU& t) {
    const auto op=static_cast<Opcode>(t.opcode);
    const auto* a=c.acessos+t.acessos_inicio;
    if(op==Opcode::PUBLICAR_ESTADO && parametro(c,t,Parametro::ENTRADA_ISOLADA))return validar_publicacao_ple_caller(c,t);
    if((op==Opcode::PLE_HASH || op==Opcode::PLE_GATHER) && parametro(c,t,Parametro::ENTRADA_ISOLADA)==1)
        return validar_ple_caller(c,t);
    if (op == Opcode::PLE_HASH || op == Opcode::PLE_GATHER) {
        uint64_t ng=parametro(c,t,Parametro::NGRAM), hp=parametro(c,t,Parametro::HEADS_NGRAM),
            base=parametro(c,t,Parametro::BASE_PLE);
        if (t.acessos_quantidade!=3 || ng<2 || ng>16 || !hp || hp>16 || (ng-1)*hp>128 || base<2 || base>20000003) return false;
        uint64_t heads=(ng-1)*hp;
        if (op == Opcode::PLE_HASH) {
            uint64_t b=tamanho(a[0]),vocab=parametro(c,t,Parametro::VOCAB),eos=parametro(c,t,Parametro::EOS);
            if (!b || b>8 || !vocab || vocab>0x7fffffffffffffffull || eos>=vocab ||
                !faixa_i64_ple(c,a[0],1,b) || !faixa_i64_ple(c,a[1],1,b*(ng-1)) || !faixa_i64_ple(c,a[2],2,b*heads)) return false;
            // A primitiva aceita bits int64 arbitrários para provar wraparound.
            // A fronteira do decode completo valida tokens no vocabulário.
            return true;
        }
        uint64_t embed=parametro(c,t,Parametro::PLE_EMBED),b=tamanho(a[0])/heads;
        const auto& peso=c.vinculos[a[1].buffer];
        if (ple_linhas::tipo(peso.dtype)) {
            if (!embed || embed>65536 || embed%heads || !b || b>8 || !faixa_i64_ple(c,a[0],1,b*heads) ||
                a[1].modo!=1 || tamanho(a[1])!=b*embed || inicio(a[1])!=0 ||
                !faixa_float(c,a[2],2,b*embed) || ple_linhas::effectivecolumns(peso.dtype)!=embed/heads) return false;
            const auto* h=reinterpret_cast<const ple_linhas::Header*>(peso.endereco);
            if (!ple_linhas::conferir_conteudo(h,peso))return false;
            for(uint64_t i=0;i<b*heads;++i)
                if(ple_linhas::slot(h,ler_i64_ple(c,a[0],i))==UINT64_MAX)return false;
            return true;
        }
        uint64_t linhas=linhas_ple(uint32_t(base),uint32_t(heads));
        if (!embed || embed>65536 || embed%heads || !b || b>8 || !faixa_i64_ple(c,a[0],1,b*heads) ||
            !faixa_float(c,a[1],1,b*embed) || inicio(a[1])!=0 || !c.vinculos[a[1].buffer].imutavel ||
            c.vinculos[a[1].buffer].elementos!=linhas*(embed/heads) || !faixa_float(c,a[2],2,b*embed)) return false;
        for (uint64_t i=0;i<b*heads;++i) if (ler_i64_ple(c,a[0],i)<0 || uint64_t(ler_i64_ple(c,a[0],i))>=linhas) return false;
        return true;
    }
    if (op == Opcode::PLE_GATE) {
        if(ple_gate_a16_forma(c,t))return contrato_ple_gate_a16(c,t);  // PORTE-395 DEVICE-SERVE A4.2: forma a16
        uint64_t hc=parametro(c,t,Parametro::HC),h=parametro(c,t,Parametro::HIDDEN);
        if (t.acessos_quantidade!=4 || !hc || hc>64 || !h || h>65536) return false;
        uint64_t b=tamanho(a[0])/(hc*h);
        const uint64_t max_b=
            parametro(c,t,Parametro::ENTRADA_ISOLADA)==1 ? 32 :
            8;
        return b && b<=max_b && faixa_float(c,a[0],1,b*hc*h) && faixa_float(c,a[1],1,b*hc*h) &&
            faixa_float(c,a[2],1,b*h) && faixa_float(c,a[3],2,b*hc*h);
    }
    if (op == Opcode::PLE_RESIDUAL) {
        if (t.acessos_quantidade!=4) return false;
        uint64_t n=tamanho(a[0]);
        for (uint32_t i=0;i<4;++i) if (!faixa_float(c,a[i],i==3 ? 2 : 1,n)) return false;
        // O executar grava float* (saida_float): saída BF16 não é forma deste opcode. O RNE BF16 do a16 é o
        // PLE_RESIDUAL com CORPO 16 (contrato_ple_residual_a16), sempre com saída F32.
        return c.vinculos[a[3].buffer].dtype==uint32_t(TipoDado::F32);
    }
    if (op == Opcode::PUBLICAR_ESTADO) {
        uint64_t b=parametro(c,t,Parametro::M),ng=parametro(c,t,Parametro::NGRAM);
        if (t.acessos_quantidade!=3 || !b || b>8 || ng<2 || ng>16 || !faixa_i64_ple(c,a[0],1,b) ||
            !faixa_i64_ple(c,a[1],3,b*(ng-1)) || !faixa_i64_ple(c,a[2],3,b)) return false;
        for (uint64_t r=0;r<b;++r) if (ler_i64_ple(c,a[2],r)<0 || ler_i64_ple(c,a[2],r)==INT64_MAX) return false;
        return true;
    }
    return false;
}
/** @llmdoc Despacha os corpos PLE; publicação a16 consome o aceite vivo antes dos contratos legados. */
__device__ void executar_ple(const ConfigRuntime& c, const TarefaGPU& t) {
    const auto op=static_cast<Opcode>(t.opcode);
    const auto* a=c.acessos+t.acessos_inicio;
    if(publicar_ple_a16_forma(c,t)) {executar_publicar_ple_a16(c,t);return;}
    if(op==Opcode::PUBLICAR_ESTADO && parametro(c,t,Parametro::ENTRADA_ISOLADA)) {executar_publicacao_ple_caller(c,t);return;}
    if(ple_gather_engram_forma(c,t)) {executar_ple_gather_engram(c,t);return;}  // PORTE-395 ENGRAM-SERVE
    if((op==Opcode::PLE_HASH || op==Opcode::PLE_GATHER) && parametro(c,t,Parametro::ENTRADA_ISOLADA)==1) {
        executar_ple_caller(c,t);return;
    }
    if (op == Opcode::PLE_HASH) {
        uint32_t ng=parametro(c,t,Parametro::NGRAM),hp=parametro(c,t,Parametro::HEADS_NGRAM),base=parametro(c,t,Parametro::BASE_PLE);
        uint64_t vocab=parametro(c,t,Parametro::VOCAB),eos=parametro(c,t,Parametro::EOS);
        // Multiplicação unsigned define wraparound; divisão signed mantém remainder PyTorch.
        for (uint32_t r=threadIdx.x;r<tamanho(a[0]);r+=blockDim.x) {
            uint64_t mixed=uint64_t(ler_i64_ple(c,a[0],r))*multiplicador_ple(0,vocab),offset=0;
            bool vivo=true;
            uint32_t primo=base;
            for (uint32_t shift=1;shift<ng;++shift) {
                uint64_t anterior=uint64_t(ler_i64_ple(c,a[1],uint64_t(r)*(ng-1)+(ng-1-shift)));
                vivo=vivo && anterior!=eos;
                mixed^=(vivo ? anterior : eos)*multiplicador_ple(shift,vocab);
                // Conversão preserva os bits; não depende de overflow signed em C++.
                int64_t signed_mixed=__builtin_bit_cast(int64_t,mixed);
                for (uint32_t j=0;j<hp;++j) {
                    primo=proximo_primo_ple(primo);
                    int64_t resto=signed_mixed%int64_t(primo);
                    if (resto<0) resto+=primo;
                    saida_i64_ple(c,a[2])[uint64_t(r)*(ng-1)*hp+(shift-1)*hp+j]=resto+offset;
                    offset+=primo++;
                }
            }
        }
    } else if (op == Opcode::PLE_GATHER) {
        uint64_t ng=parametro(c,t,Parametro::NGRAM),hp=parametro(c,t,Parametro::HEADS_NGRAM),
            embed=parametro(c,t,Parametro::PLE_EMBED),dim=embed/((ng-1)*hp);
        for (uint64_t i=threadIdx.x;i<tamanho(a[2]);i+=blockDim.x) {
            uint64_t row=uint64_t(ler_i64_ple(c,a[0],i/dim));
            const auto& peso=c.vinculos[a[1].buffer];
            if(ple_linhas::tipo(peso.dtype)) {
                const auto* h=reinterpret_cast<const ple_linhas::Header*>(peso.endereco);
                const auto pos=ple_linhas::slot(h,int64_t(row));
                saida_float(c,a[2])[i]=ple_linhas::rows(h)[pos*dim+i%dim];
            } else saida_float(c,a[2])[i]=carregar(peso,row*dim+i%dim);
        }
    } else if (op == Opcode::PLE_GATE) {
        if(ple_gate_a16_forma(c,t)) { executar_ple_gate_a16(c,t); return; }  // PORTE-395 DEVICE-SERVE A4.2
        // P3-CAMADA0 (--p3c0-ple-cp): caminho literal (ENTRADA_ISOLADA=1) com a MESMA partição (grupo por meia-wave de
        // 32 lanes), a MESMA ordem de soma por lane (j=lane, lane+32, ...) e a mesma árvore __shfl_down; muda só o
        // acesso: ponteiros resolvidos uma vez por tipo e as cargas de 8 produtos em voo antes de somar em ordem.
        // Sem desvio por tipo dentro do laço (o `carregar` genérico serializava as cargas): só BF16 nas três
        // entradas (a lista de produção); outro tipo segue o caminho de antes.
        const VinculoGPU vk=c.vinculos[a[0].buffer],vq=c.vinculos[a[1].buffer],vv=c.vinculos[a[2].buffer];
        if(parametro(c,t,Parametro::ENTRADA_ISOLADA)==1 && blockDim.x%32==0 && vk.dtype==uint32_t(TipoDado::BF16) &&
           vq.dtype==uint32_t(TipoDado::BF16) && vv.dtype==uint32_t(TipoDado::BF16)) {
            const uint32_t h=parametro(c,t,Parametro::HIDDEN),hc=parametro(c,t,Parametro::HC),
                lane=threadIdx.x%32,wave=threadIdx.x/32;
            const uint16_t* pk=reinterpret_cast<const uint16_t*>(vk.endereco)+inicio(a[0]);
            const uint16_t* pq=reinterpret_cast<const uint16_t*>(vq.endereco)+inicio(a[1]);
            const uint16_t* pvv=reinterpret_cast<const uint16_t*>(vv.endereco)+inicio(a[2]);
            auto bf=[](uint16_t v){return __uint_as_float(uint32_t(v)<<16);};
            float* out=saida_float(c,a[3]);
            const uint64_t grupos=tamanho(a[0])/h;
            constexpr uint32_t LOTE=8;
            MK_MARCA_CORPO_ESPERA(0);  // CONTA-PASSO (só perfil-salto 3): entrada (ponteiros e parâmetros)
            // PACOTE-PLE (gate): com h = 2560, um grupo por meia-wave e V/saída alinhados a 16 bytes, as 10 cargas de
            // 16 B do V da linha (8 BF16 por lane) saem antes do score, e as de k/q em 2 lotes de 40 por lane (antes:
            // 10 lotes de 8 para k/q e mais 10 para V, cada um com espera). Mesma partição (grupo por meia-wave),
            // mesma ordem de soma por lane (j = lane, lane+32, ...), mesma árvore __shfl_down e o mesmo gate; a saída
            // gate*V por elemento (BF16 RNE em F32) não depende da ordem: só muda qual lane grava cada elemento.
            if(h==2560 && grupos<=blockDim.x/32 &&
               ((reinterpret_cast<uintptr_t>(pvv)|reinterpret_cast<uintptr_t>(out))&15)==0) {
                const uint64_t grupo=wave;
                if(grupo<grupos) {
                    constexpr uint32_t LK=40;
                    const uint16_t* vrow=pvv+(grupo/hc)*h;
                    uint4 vv[10];
#pragma unroll
                    for(uint32_t i=0;i<10;++i)vv[i]=*reinterpret_cast<const uint4*>(vrow+8*lane+256*i);
                    float soma=0;
#pragma unroll 1
                    for (uint32_t j0=lane;j0<h;j0+=32*LK) {
                        uint16_t xk[LK],xq[LK];
#pragma unroll
                        for(uint32_t u=0;u<LK;++u) {
                            const uint32_t j=j0+u*32;
                            xk[u]=j<h ? pk[grupo*h+j] : uint16_t(0);
                            xq[u]=j<h ? pq[grupo*h+j] : uint16_t(0);
                        }
#pragma unroll
                        for(uint32_t u=0;u<LK;++u)
                            if(j0+u*32<h)soma+=arredondar_bf16(bf(xk[u])*bf(xq[u]));
                    }
                    for (uint32_t d=16;d;d/=2) soma+=__shfl_down(soma,d,32);
                    float score=arredondar_bf16(arredondar_bf16(__shfl(soma,0,32))/sqrtf(float(h)));
                    float sinal=score>0 ? 1.0f : score<0 ? -1.0f : 0.0f;
                    const float magnitude=arredondar_bf16(fmaxf(fabsf(score),1e-6f));
                    const float gate=arredondar_bf16(sigmoid_triton(sinal*arredondar_bf16(sqrtf(magnitude))));
                    float* o=out+grupo*h;
#pragma unroll
                    for(uint32_t i=0;i<10;++i) {
                        const uint32_t w4[4]={vv[i].x,vv[i].y,vv[i].z,vv[i].w};
                        float r8[8];
#pragma unroll
                        for(uint32_t e=0;e<8;++e)
                            r8[e]=arredondar_bf16(gate*bf(uint16_t(e&1 ? w4[e/2]>>16 : w4[e/2]&0xffffu)));
                        auto* o4=reinterpret_cast<float4*>(o+8*lane+256*i);
                        o4[0]=make_float4(r8[0],r8[1],r8[2],r8[3]);o4[1]=make_float4(r8[4],r8[5],r8[6],r8[7]);
                    }
                }
                MK_MARCA_CORPO(1);
                return;
            }
            for (uint64_t grupo=wave;grupo<grupos;grupo+=blockDim.x/32) {
                float soma=0;
                for (uint32_t j0=lane;j0<h;j0+=32*LOTE) {
                    uint16_t xk[LOTE],xq[LOTE];
#pragma unroll
                    for(uint32_t u=0;u<LOTE;++u) {
                        const uint32_t j=j0+u*32;
                        xk[u]=j<h ? pk[grupo*h+j] : uint16_t(0);
                        xq[u]=j<h ? pq[grupo*h+j] : uint16_t(0);
                    }
#pragma unroll
                    for(uint32_t u=0;u<LOTE;++u)
                        if(j0+u*32<h)soma+=arredondar_bf16(bf(xk[u])*bf(xq[u]));
                }
                for (uint32_t d=16;d;d/=2) soma+=__shfl_down(soma,d,32);
                float score=arredondar_bf16(arredondar_bf16(__shfl(soma,0,32))/sqrtf(float(h)));
                float sinal=score>0 ? 1.0f : score<0 ? -1.0f : 0.0f;
                const float magnitude=arredondar_bf16(fmaxf(fabsf(score),1e-6f));
                const float gate=arredondar_bf16(sigmoid_triton(sinal*arredondar_bf16(sqrtf(magnitude))));
                for (uint32_t j0=lane;j0<h;j0+=32*LOTE) {
                    uint16_t xv[LOTE];
#pragma unroll
                    for(uint32_t u=0;u<LOTE;++u) {
                        const uint32_t j=j0+u*32;
                        xv[u]=j<h ? pvv[(grupo/hc)*h+j] : uint16_t(0);
                    }
#pragma unroll
                    for(uint32_t u=0;u<LOTE;++u)
                        if(j0+u*32<h)out[grupo*h+j0+u*32]=arredondar_bf16(gate*bf(xv[u]));
                }
            }
            MK_MARCA_CORPO(1);  // CONTA-PASSO (só perfil-salto 3): score (K·Q) + gate + V emitidos
            return;
        }
        uint32_t h=parametro(c,t,Parametro::HIDDEN),hc=parametro(c,t,Parametro::HC),lane=threadIdx.x%32,wave=threadIdx.x/32;
        uint64_t grupos=tamanho(a[0])/h;
        for (uint64_t grupo=wave;grupo<grupos;grupo+=blockDim.x/32) {
            float soma=0;
            for (uint32_t j=lane;j<h;j+=32) {
                float produto=ler_float(c,a[0],grupo*h+j)*ler_float(c,a[1],grupo*h+j);
                if(parametro(c,t,Parametro::ENTRADA_ISOLADA)==1)produto=arredondar_bf16(produto);
                soma+=produto;
            }
            for (uint32_t d=16;d;d/=2) soma+=__shfl_down(soma,d,32);
            float score=__shfl(soma,0,32)/sqrtf(float(h));
            const bool literal=parametro(c,t,Parametro::ENTRADA_ISOLADA)==1;
            if(literal)score=arredondar_bf16(arredondar_bf16(__shfl(soma,0,32))/sqrtf(float(h)));
            float sinal=score>0 ? 1.0f : score<0 ? -1.0f : 0.0f;
            // ple.py:330: gate=tl.sigmoid(sign*root), forma exp2 do Original.
            float gate=sigmoid_triton(sinal*sqrtf(fmaxf(fabsf(score),1e-6f)));
            if(literal) {
                const float magnitude=arredondar_bf16(fmaxf(fabsf(score),1e-6f));
                gate=arredondar_bf16(sigmoid_triton(sinal*arredondar_bf16(sqrtf(magnitude))));
            }
            for (uint32_t j=lane;j<h;j+=32) {
                float value=gate*ler_float(c,a[2],(grupo/hc)*h+j);
                if(literal)value=arredondar_bf16(value);
                saida_float(c,a[3])[grupo*h+j]=value;
            }
        }
    } else if (op == Opcode::PLE_RESIDUAL) {
        for (uint64_t i=threadIdx.x;i<tamanho(a[0]);i+=blockDim.x)
            saida_float(c,a[3])[i]=ler_float(c,a[0],i)+(ler_float(c,a[1],i)+ler_float(c,a[2],i));
    } else if (op == Opcode::PUBLICAR_ESTADO) {
        uint32_t ng=parametro(c,t,Parametro::NGRAM),b=parametro(c,t,Parametro::M);
        int64_t* hist=saida_i64_ple(c,a[1]); int64_t* comprimentos=saida_i64_ple(c,a[2]);
        for (uint32_t r=threadIdx.x;r<b;r+=blockDim.x) {
            uint64_t base=uint64_t(r)*(ng-1);
            for (uint32_t i=0;i+1<ng-1;++i) hist[base+i]=hist[base+i+1];
            hist[base+ng-2]=ler_i64_ple(c,a[0],r);
            ++comprimentos[r];
        }
    }
}
} // namespace megakernel::operadores
