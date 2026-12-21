// QSA paginada: incluído por operacoes.h depois dos helpers comuns.
// @package megakernel.native.gfx1151
// @llmdoc PORTE-395: cabeçalho do alvo gfx1151; a descrição e as responsabilidades estão no comentário de abertura acima.
#pragma once
#include "alvo_gpu.h"  // constantes do alvo (tabela runtime/alvo_gpu.py)
// R31 (D-R32-1): o Triton Original lowera tl.math.exp2 F32 para
// llvm.amdgcn.exp2.f32 (v_exp_f32 cru, sem escalonamento de denormais). O
// caminho CONFIG_ORIGINAL usa a mesma instrucao; demais perfis mantem exp2f.
__device__ inline float qsa_exp2_original(float x) {
#if defined(__HIP_DEVICE_COMPILE__)
    return __builtin_amdgcn_exp2f(x);
#else
    return exp2f(x);
#endif
}
// R39: workspace global das parciais da atencao split (contrato e ownership em
// runtime_hip.h, megakernel::qsa_parciais). Publicado pela Sessao.
__device__ megakernel::qsa_parciais::WorkspaceGPU mk_qsa_parciais_global;
namespace megakernel::operadores {
// R38 (scratch): particoes ativas da atencao split (n==2051, familia validada)
// cabem em 33; acima disso a particao nunca e gravada e vale zero.
constexpr uint32_t QSA_PARTES_MAX=qsa_parciais::PARTES_MAX;
// R39: destino das parciais da atencao split. Cada lane grava e le somente as
// suas dimensoes j (j=threadIdx.x+k*blockDim.x), na mesma ordem de antes:
//  - workspace global da CTA (corpos dentro do persistente, único chamador): [p][256], coluna j;
//  - array privado float[2*33] quando executar_qsa recebe parciais_privadas: [p][2],
//    coluna j/128 (o ramo split exige blockDim.x==128).
struct ParciaisQSA { float* base; uint32_t passo; uint32_t desloc; };
__device__ __forceinline__ float* parcial_qsa_ptr(const ParciaisQSA& w,uint32_t p,uint32_t j) {
    return w.base+p*w.passo+(j>>w.desloc);
}
// Particoes p>=ativos nunca sao gravadas e valem +0, como o antigo zero-init
// do array privado; p>=QSA_PARTES_MAX idem (fora do workspace).
__device__ __forceinline__ float parcial_qsa(const ParciaisQSA& w,uint32_t ativos,uint32_t p,uint32_t j) {
    return p<ativos && p<QSA_PARTES_MAX ? *parcial_qsa_ptr(w,p,j) : 0.0f;
}
// Bounds do workspace (validador, thread 0 da CTA que executa a tarefa).
__device__ inline bool qsa_parciais_cta_admitida() {
    const auto w=mk_qsa_parciais_global;
    return w.base && w.floats_por_cta==qsa_parciais::FLOATS_POR_CTA && blockIdx.x<w.ctas;
}
__device__ __forceinline__ ParciaisQSA qsa_parciais_cta() {
    return {reinterpret_cast<float*>(mk_qsa_parciais_global.base)+
        uint64_t(blockIdx.x)*qsa_parciais::FLOATS_POR_CTA,qsa_parciais::DIM,0};
}
// Ordem numerica F32. gfx942: zeros de sinais opostos equivalentes como no >=; NaN nao entra na selecao radix
// (conserva o caminho Native legado abaixo). gfx950: a chave do Original FlyDSL (ver MK_QSA_NAN_RECUSA).
#if !defined(MK_QSA_NAN_RECUSA)
// Seletor QSA: NaN recusa o radix (caminho legado) no gfx942; no gfx950 a chave do FlyDSL `_f32_to_ord` põe todo NaN
// em 0xFFFFFFFF (acima de +inf, empate pelo menor índice), então o radix o seleciona como o Original (D-R32-1).
#define MK_QSA_NAN_RECUSA(v) ((__float_as_uint(v)&0x7fffffffu)>0x7f800000u)
#endif
__device__ inline uint32_t qsa_chave_escore(float valor) {
    uint32_t bits=__float_as_uint(valor);
    if ((bits&0x7fffffffu)==0) bits=0;
    return (bits&0x80000000u) ? ~bits : (bits^0x80000000u);
}

}  // namespace megakernel::operadores
#define MK_P5_MARCA(i) MK_MARCA_RADIX(i)
#include "radix_scan_p2.h"
namespace megakernel::operadores {
#include "qsa_latencia_p3.h"
__device__ inline bool qsa_selecionar_radix(const ConfigRuntime& c,const AcessoGPU& scores,
                                           int64_t* ids,uint32_t grupos,uint32_t n) {
#if defined(__HIP_DEVICE_COMPILE__)
    // Mesmo CTA128 do selector ATOM. Outros launches mantem o corpo legado.
    if (blockDim.x!=128 || blockDim.y!=1 || blockDim.z!=1 || !n || n>grupos) return false;
    // R35: corpo folha (nenhum outro array LDS vivo no ramo QSA_SELECIONAR).
    MK_LDS_FOLHA(uint32_t,hist,0,256);
    MK_LDS_FOLHA_VAR(uint32_t,prefixo,1024);MK_LDS_FOLHA_VAR(uint32_t,mascara,1028);
    MK_LDS_FOLHA_VAR(uint32_t,rank,1032);MK_LDS_FOLHA_VAR(uint32_t,nan_visto,1036);
    MK_LDS_FOLHA_VAR(uint32_t,emitidos,1040);MK_LDS_FOLHA_VAR(uint32_t,empates_vistos,1044);
    MK_LDS_FOLHA(uint32_t,empates_wave,1048,2);MK_LDS_FOLHA(uint32_t,emitidos_wave,1056,2);
    const uint32_t tid=threadIdx.x,lane=tid%64,wave=tid/64;
    if (!tid) { prefixo=0;mascara=0;rank=n;nan_visto=0;emitidos=0;empates_vistos=0; }
    __syncthreads();
    // Quatro histogramas do prefixo vencedor: nao escreve nem reordena scores.
    for (int shift=24;shift>=0;shift-=8) {
        for (uint32_t b=tid;b<256;b+=128) hist[b]=0;
        __syncthreads();
        for (uint32_t g=tid;g<grupos;g+=128) {
            const float valor=ler_float(c,scores,g);
            if (MK_QSA_NAN_RECUSA(valor)) atomicOr(&nan_visto,1u);
            const uint32_t chave=qsa_chave_escore(valor);
            if ((chave&mascara)==prefixo) atomicAdd(&hist[(chave>>shift)&255u],1u);
        }
        __syncthreads();
        if (nan_visto) return false; // uniforme, ids ainda intactos
        // P2-DRAFT: mesma escolha por varredura paralela da wave 0 (native/radix_scan_p2.h).
        if (wave==0) {
            namespace rs=::megakernel::radix_scan_p2;
            uint32_t h[rs::BALDES_POR_LANE],soma=0;
#pragma unroll
            for (uint32_t i=0;i<rs::BALDES_POR_LANE;++i) { h[i]=hist[rs::balde(lane,i)];soma+=h[i]; }
            uint32_t incl=soma;
#pragma unroll
            for (uint32_t d=1;d<64;d*=2) { const uint32_t v=__shfl_up(incl,d,64);if (lane>=d) incl+=v; }
            const uint32_t r=rank;
            uint32_t b=0,novo=0;
            const bool cruza=rs::cruzar(h,lane,incl-soma,incl,r,b,novo);
            __builtin_amdgcn_wave_barrier();  // todas as lanes leram rank antes da escrita da lane que cruza
            if (cruza) { prefixo|=b<<shift;rank=novo; }
            if (!lane) mascara|=255u<<shift;
        }
        __syncthreads();
    }
    // prefixo = escore de corte; rank = quantos empates menores-ID admitir.
    // Varre IDs crescentes, compactando por ballot das duas waves na mesma CTA.
    const uint64_t anteriores=lane ? ((uint64_t(1)<<lane)-1):0;
    for (uint32_t base=0;base<grupos;base+=128) {
        const uint32_t g=base+tid;
        const uint32_t chave=g<grupos ? qsa_chave_escore(ler_float(c,scores,g)):0;
        const bool igual=g<grupos && chave==prefixo;
        const uint64_t votos_iguais=__ballot(igual);
        if (!lane) empates_wave[wave]=__builtin_popcountll(votos_iguais);
        __syncthreads();
        const uint32_t empate=empates_vistos+(wave ? empates_wave[0]:0)+
            __builtin_popcountll(votos_iguais&anteriores);
        const bool manter=g<grupos && (chave>prefixo || (igual && empate<rank));
        const uint64_t votos_manter=__ballot(manter);
        if (!lane) emitidos_wave[wave]=__builtin_popcountll(votos_manter);
        __syncthreads();
        const uint32_t destino=emitidos+(wave ? emitidos_wave[0]:0)+
            __builtin_popcountll(votos_manter&anteriores);
        if (manter) ids[destino]=g;
        __syncthreads();
        if (!tid) { emitidos+=emitidos_wave[0]+emitidos_wave[1];empates_vistos+=empates_wave[0]+empates_wave[1]; }
        __syncthreads();
    }
    // Sao exatamente n IDs, ja ascendentes; expansao backward do caller intacta.
    return true;
#else
    return false;
#endif
}

// P2-DRAFT (sobre o radix_scan_p2): o MESMO radix-select de qsa_selecionar_radix com as
// chaves em registradores (scores lidos uma vez, vínculo resolvido uma vez) (até RADIX_REG_R por thread: grupos <= 128*R) e menos sincronização. Perfil-salto 3 do t1
// com contexto 16k (--cadeia-qsa-contexto 16000): a seleção custava ~114 us por linha (89 com a varredura paralela
// dos baldes): 4 passadas relendo os scores da memória global, atômicos de LDS no mesmo balde (passada 0: quase todas
// as chaves têm o mesmo byte alto) e 32 blocos de compactação com 4 barreiras cada.
// Mesmo resultado bit a bit:
//  - chaves: qsa_chave_escore(ler_float(scores,g)) lidas uma vez (g = tid + 128*r); NaN em qualquer g -> false antes
//    de escrever ids (como a 1a passada de antes);
//  - histogramas: mesmas contagens (soma inteira de atômicos, comutativa);
//  - escolha do balde: radix_scan_p2 (igual ao laço serial);
//  - compactação: mesma ordem de g (bloco r = [128r,128r+128), wave 0 antes da wave 1, lane crescente); o número de
//    empates antes de g e a posição de destino são as mesmas somas prefixadas que o laço por bloco acumulava
//    (empates_vistos/emitidos + parcela da wave 0 + popcount dos anteriores), agora calculadas de uma vez pelas
//    contagens por (bloco, wave) em LDS.
// P3-QSA: 40 chaves por lane (até 5120 grupos = 20480 tokens): o serving 16k->512 passa de 4096 grupos logo no 1o
// token (16384/4) e os frames B2 têm ~5000; acima do limite caía no radix de antes (~136 us por linha no t2).
// Mesma seleção (o algoritmo não depende de R); contagens por (bloco, wave) em LDS reposicionadas para 2R.
constexpr uint32_t RADIX_REG_R=40;
__device__ __attribute__((noinline)) bool qsa_selecionar_radix_reg(const ConfigRuntime& c,const AcessoGPU& scores,
                                                                   int64_t* ids,uint32_t grupos,uint32_t n) {
#if defined(__HIP_DEVICE_COMPILE__)
    if (blockDim.x!=128 || blockDim.y!=1 || blockDim.z!=1 || !n || n>grupos || grupos>128*RADIX_REG_R) return false;
    MK_LDS_FOLHA(uint32_t,hist,0,256);
    MK_LDS_FOLHA_VAR(uint32_t,prefixo,1024);MK_LDS_FOLHA_VAR(uint32_t,mascara,1028);
    MK_LDS_FOLHA_VAR(uint32_t,rank,1032);MK_LDS_FOLHA_VAR(uint32_t,nan_visto,1036);
    MK_LDS_FOLHA(uint32_t,cont_igual,1088,2*RADIX_REG_R);
    MK_LDS_FOLHA(uint32_t,cont_manter,1088+8*RADIX_REG_R,2*RADIX_REG_R);
    namespace rs=::megakernel::radix_scan_p2;
    const uint32_t tid=threadIdx.x,lane=tid%64,wave=tid/64;
    if (!tid) { prefixo=0;mascara=0;rank=n;nan_visto=0; }
    uint32_t chave[RADIX_REG_R];
    uint32_t nan=0;
    // ler_float(c,scores,g) = carregar(vínculo, inicio+g): vínculo lido uma vez; F32 por ponteiro direto (as 32
    // cargas saem juntas), outro dtype pelo mesmo carregar().
    const VinculoGPU vs=c.vinculos[scores.buffer];
    const uint64_t i0=inicio(scores);
    const bool f32=!gguf_vinculos::tipo(vs.dtype) && vs.dtype==uint32_t(TipoDado::F32);
    const float* pf=reinterpret_cast<const float*>(vs.endereco)+i0;
    float valor[RADIX_REG_R];
#pragma unroll
    for (uint32_t r=0;r<RADIX_REG_R;++r) {
        const uint32_t g=tid+128*r;
        valor[r]=0.0f;
        if (g<grupos) valor[r]=f32 ? pf[g] : carregar(vs,i0+g);
    }
#pragma unroll
    for (uint32_t r=0;r<RADIX_REG_R;++r) {
        const uint32_t g=tid+128*r;
        chave[r]=0;
        if (g<grupos) {
            nan|=MK_QSA_NAN_RECUSA(valor[r]);
            chave[r]=qsa_chave_escore(valor[r]);
        }
    }
    __syncthreads();  // estado inicial publicado
    if (nan) atomicOr(&nan_visto,1u);
    __syncthreads();
    if (nan_visto) return false;  // uniforme, ids intactos
    MK_MARCA_RADIX(0);
    for (int shift=24;shift>=0;shift-=8) {
        for (uint32_t b=tid;b<256;b+=128) hist[b]=0;
        __syncthreads();
        const uint32_t pre=prefixo,msk=mascara;
#pragma unroll
        for (uint32_t r=0;r<RADIX_REG_R;++r) {
            const uint32_t g=tid+128*r;
            const bool conta=g<grupos && (chave[r]&msk)==pre;
            if (conta) atomicAdd(&hist[(chave[r]>>shift)&255u],1u);
        }
        __syncthreads();
        if (wave==0) {
            uint32_t h[rs::BALDES_POR_LANE],soma=0;
#pragma unroll
            for (uint32_t i=0;i<rs::BALDES_POR_LANE;++i) { h[i]=hist[rs::balde(lane,i)];soma+=h[i]; }
            uint32_t incl=soma;
#pragma unroll
            for (uint32_t d=1;d<64;d*=2) { const uint32_t v=__shfl_up(incl,d,64);if (lane>=d) incl+=v; }
            const uint32_t r=rank;
            uint32_t b=0,novo=0;
            const bool cruza=rs::cruzar(h,lane,incl-soma,incl,r,b,novo);
            __builtin_amdgcn_wave_barrier();
            if (cruza) { prefixo|=b<<shift;rank=novo; }
            if (!lane) mascara|=255u<<shift;
        }
        __syncthreads();
    }
    MK_MARCA_RADIX(1);
    const uint32_t corte=prefixo,admitir=rank;
    const uint64_t anteriores=lane ? ((uint64_t(1)<<lane)-1):0;
    const uint32_t blocos=(grupos+127)/128;
    // Contagens de empates por (bloco, wave).
#pragma unroll
    for (uint32_t r=0;r<RADIX_REG_R;++r) {
        if (r>=blocos) break;
        const uint32_t g=tid+128*r;
        const uint64_t v=__ballot(g<grupos && chave[r]==corte);
        if (!lane) cont_igual[2*r+wave]=uint32_t(__builtin_popcountll(v));
    }
    __syncthreads();
    // Mantidos: maior que o corte, ou empate com menos de `admitir` empates antes dele (ordem de g).
    uint64_t manter_bits=0;uint32_t empates=0;  // R=40 > 32 bits
#pragma unroll
    for (uint32_t r=0;r<RADIX_REG_R;++r) {
        if (r>=blocos) break;
        const uint32_t g=tid+128*r;
        const bool igual=g<grupos && chave[r]==corte;
        const uint64_t v=__ballot(igual);
        const uint32_t empate=empates+(wave ? cont_igual[2*r]:0)+uint32_t(__builtin_popcountll(v&anteriores));
        const bool manter=g<grupos && (chave[r]>corte || (igual && empate<admitir));
        manter_bits|=decltype(manter_bits)(manter)<<r;
        const uint64_t vm=__ballot(manter);
        if (!lane) cont_manter[2*r+wave]=uint32_t(__builtin_popcountll(vm));
        empates+=cont_igual[2*r]+cont_igual[2*r+1];
    }
    __syncthreads();
    MK_MARCA_RADIX(2);
    uint32_t emitidos=0;
#pragma unroll
    for (uint32_t r=0;r<RADIX_REG_R;++r) {
        if (r>=blocos) break;
        const bool manter=(manter_bits>>r)&1u;
        const uint64_t vm=__ballot(manter);
        const uint32_t destino=emitidos+(wave ? cont_manter[2*r]:0)+uint32_t(__builtin_popcountll(vm&anteriores));
        if (manter) ids[destino]=tid+128*r;
        emitidos+=cont_manter[2*r]+cont_manter[2*r+1];
    }
    __syncthreads();
    MK_MARCA_RADIX(3);
    return true;
#else
    (void)c;(void)scores;(void)ids;(void)grupos;(void)n;
    return false;
#endif
}

__device__ bool implementado_qsa(Opcode op) {
    return op==Opcode::QSA_PREPARAR || op==Opcode::QSA_CACHE || op==Opcode::QSA_COMPRIMIR ||
        op==Opcode::QSA_PONTUAR || op==Opcode::QSA_SELECIONAR || op==Opcode::QSA_ATENDER;
}
__device__ int64_t qsa_i64(const ConfigRuntime& c,const AcessoGPU& a,uint64_t i=0) {
    return reinterpret_cast<const int64_t*>(c.vinculos[a.buffer].endereco)[inicio(a)+i];
}
__device__ bool qsa_inteiro(const ConfigRuntime& c,const AcessoGPU& a,uint32_t modo,uint64_t n,TipoDado tipo) {
    return a.modo==modo && tamanho(a)==n && n && c.vinculos[a.buffer].dtype==uint32_t(tipo);
}
__device__ uint64_t qsa_fisico(const ConfigRuntime& c,const AcessoGPU& tabela,uint64_t token,uint32_t pagina,
                               bool tabela_lds=false) {
    const uint64_t endereco=c.vinculos[tabela.buffer].endereco;
    const uint64_t i=inicio(tabela)+token/pagina;
    // FLAT-GLOBAL força apenas ponteiros U64 globais; os callers ATOM dos
    // QSA_CACHE 0x51434216/4b16/5064 guardam &pagina_fisica na LDS como U64.
    // O cast C explícito conserva flat_load somente nessa origem compartilhada;
    // todas as tabelas reais da lista mantêm global_load e o mesmo endereço/bounds.
    int32_t p=tabela_lds ? ((const int32_t*)endereco)[i]
                         : reinterpret_cast<const int32_t*>(endereco)[i];
    return uint64_t(p)*pagina+token%pagina;
}
__device__ bool qsa_paginas(const ConfigRuntime& c,const AcessoGPU& tabela,uint32_t pagina,uint64_t tokens_fisicos) {
    if (!pagina || pagina>4096 || !tokens_fisicos || tokens_fisicos%pagina ||
        c.vinculos[tabela.buffer].elementos!=tokens_fisicos/pagina ||
        !qsa_inteiro(c,tabela,1,tamanho(tabela),TipoDado::I32)) return false;
    for (uint64_t i=0;i<tamanho(tabela);++i) {
        int32_t p=reinterpret_cast<const int32_t*>(c.vinculos[tabela.buffer].endereco)[inicio(tabela)+i];
        if (p<0 || uint64_t(p)>=tokens_fisicos/pagina) return false;
    }
    // Ausência de alias entre requisições é contrato do binding host.
    return true;
}
__device__ bool qsa_requisicao(const ConfigRuntime& c,const TarefaGPU& t,const AcessoGPU& tabela) {
    uint64_t n=tamanho(tabela),total=c.vinculos[tabela.buffer].elementos;
    return t.requisicao>=0 && t.requisicao<8 && n && total%n==0 &&
        uint64_t(t.requisicao)<total/n && inicio(tabela)==uint64_t(t.requisicao)*n;
}
__device__ bool qsa_rope_parametros(const ConfigRuntime& c,const TarefaGPU& t,uint64_t dim) {
    uint64_t rot=parametro(c,t,Parametro::ROTARY);
    float eps=__uint_as_float(uint32_t(parametro(c,t,Parametro::EPS_BITS))),
        theta=__uint_as_float(uint32_t(parametro(c,t,Parametro::THETA_BITS)));
    return rot && !(rot%2) && rot<=dim && isfinite(eps) && eps>0 && isfinite(theta) && theta>1 &&
        parametro(c,t,Parametro::ROPE_DESLOCAMENTO)<=1;
}
__device__ bool qsa_frequencias(const ConfigRuntime& c,const TarefaGPU& t,const AcessoGPU& a) {
    uint64_t n=parametro(c,t,Parametro::ROTARY)/2;
    const auto b=c.vinculos[a.buffer];
    if (inicio(a) || !faixa_float(c,a,1,n) || b.dtype!=uint32_t(TipoDado::F32) || !b.imutavel) return false;
    for (uint64_t i=0;i<n;++i) if (!isfinite(ler_float(c,a,i)) || ler_float(c,a,i)<=0) return false;
    return true;
}
// R69: 8 BF16 contiguos (16 B) por load; a conversao BF16->F32 e exata.
typedef uint32_t QsaU32x4 __attribute__((ext_vector_type(4)));
__device__ __forceinline__ float qsa_bf16_lo(uint32_t w) { return __uint_as_float(w<<16); }
__device__ __forceinline__ float qsa_bf16_hi(uint32_t w) { return __uint_as_float(w&0xffff0000u); }
// Produto escalar de 8 dimensões contíguas de uma lane dos logits do indexer (_qsa_paged_mqa_logits_kernel).
// gfx942: produto da 1a dimensão e __fadd_rn sequencial (o Original do gfx942). gfx950 (Triton 3.9 sem contração,
// FICHAS-GFX950-GDN-QSA-ROTEADOR §3.6): produtos F32 isolados e a árvore ((d0+d2)+(d4+d6))+((d1+d3)+(d5+d7)).
__device__ __forceinline__ float qsa_dot8_original(const float* q,const float* k) {
    float s=__fmul_rn(q[0],k[0]);
#pragma unroll
    for (uint32_t i=1;i<8;++i) s=__fadd_rn(s,__fmul_rn(q[i],k[i]));
    return s;
}
// R69 (opt-in --qsa-seletor-paralelo): QSA_PONTUAR com 16 lanes por grupo, como
// o _qsa_paged_mqa_logits_kernel Original (lane l = dimensoes l*8..l*8+7). Antes
// cada lane fazia um grupo inteiro em serie (4x128 loads escalares de query e
// key por grupo; ~5000 grupos/linha em 20k = 13,6 ms por tarefa). Mesma
// aritmetica por elemento do ramo Triton abaixo: produto da 1a dimensao,
// __fadd_rn sequencial das 8 dimensoes, borboleta xor 8,4,2,1 (= ArvoreFluxo<4>
// na ordem bit-reversa: cada nivel soma os mesmos pares; a+b==b+a bit a bit),
// score+=fmaxf(0,dot) nas heads em ordem e score/=sqrtf(di). Recusa (false)
// fora da forma de producao: o chamador segue o corpo anterior.
__device__ __attribute__((noinline)) bool qsa_pontuar_paralelo(const ConfigRuntime& c,const TarefaGPU& t,const AcessoGPU* a,
        uint32_t hi,uint32_t di,uint32_t ratio,uint32_t pagina) {
    const VinculoGPU keys=c.vinculos[a[1].buffer],query=c.vinculos[a[0].buffer];
    if (di!=128 || !hi || hi>4 || blockDim.x!=128 || blockDim.y!=1 || blockDim.z!=1 ||
        keys.dtype!=uint32_t(TipoDado::BF16) || query.dtype!=uint32_t(TipoDado::BF16) ||
        (keys.endereco&15u)) return false;
    const uint32_t l=threadIdx.x%16,sg=threadIdx.x/16;
    const auto* qb=reinterpret_cast<const uint16_t*>(query.endereco)+inicio(a[0]);
    float qv[4][8];
#pragma unroll
    for (uint32_t h=0;h<4;++h)
#pragma unroll
        for (uint32_t k=0;k<8;++k)
            qv[h][k]=h<hi ? __uint_as_float(uint32_t(qb[h*128+l*8+k])<<16) : 0.0f;
    const auto* kb=reinterpret_cast<const uint16_t*>(keys.endereco);
    float* saida=saida_float(c,a[3]);
    constexpr uint32_t U=4;  // grupos em voo por sub-grupo de 16 lanes
    const uint32_t quantidade=t.quantidade;
    for (uint32_t i0=0;i0<quantidade;i0+=8*U) {
        QsaU32x4 kv[U];
#pragma unroll
        for (uint32_t u=0;u<U;++u) {
            const uint32_t i=i0+u*8+sg;
            kv[u]=QsaU32x4{0,0,0,0};
            if (i<quantidade) {
                const uint64_t fisico=qsa_fisico(c,a[2],uint64_t(t.inicio+i)*ratio,pagina)/ratio;
                kv[u]=*reinterpret_cast<const QsaU32x4*>(kb+fisico*128+l*8);
            }
        }
#pragma unroll
        for (uint32_t u=0;u<U;++u) {
            const uint32_t i=i0+u*8+sg;
            float k8[8];
#pragma unroll
            for (uint32_t w=0;w<4;++w) { k8[2*w]=qsa_bf16_lo(kv[u][w]);k8[2*w+1]=qsa_bf16_hi(kv[u][w]); }
            float score=0;
#pragma unroll
            for (uint32_t h=0;h<4;++h) {
                if (h>=hi) break;
                float s=qsa_dot8_original(qv[h],k8);
#pragma unroll
                for (uint32_t d=8;d;d>>=1) s=somar_f32_isolado(s,__shfl_xor(s,d,16));
                score+=fmaxf(0.0f,s);
            }
            score/=sqrtf(float(di));
            if (i<quantidade && !l) saida[i]=score;
        }
    }
    return true;
}
__device__ bool validar_qsa(const ConfigRuntime& c,const TarefaGPU& t) {
    const auto* a=c.acessos+t.acessos_inicio;
    auto op=static_cast<Opcode>(t.opcode);
    uint64_t dim=parametro(c,t,Parametro::DIM),di=parametro(c,t,Parametro::DIM_INDICE),
        hk=parametro(c,t,Parametro::HEADS_KV),hq=parametro(c,t,Parametro::HEADS_Q),
        hi=parametro(c,t,Parametro::HEADS_INDICE),pos=parametro(c,t,Parametro::CONTEXTO),
        pagina=parametro(c,t,Parametro::PAGINA),ratio=parametro(c,t,Parametro::COMPRESSAO);
    if (op==Opcode::QSA_PREPARAR) {
        if (t.acessos_quantidade!=11 || !hq || hq>128 || !hk || hk>128 || hq%hk || !hi || hi>128 ||
            !dim || dim>512 || !di || di>512 || !qsa_rope_parametros(c,t,dim) || !qsa_rope_parametros(c,t,di) ||
            !qsa_frequencias(c,t,a[10]) ||
            t.requisicao<0 || t.requisicao>=8 || !qsa_inteiro(c,a[3],1,1,TipoDado::I64) ||
            inicio(a[3])!=uint64_t(t.requisicao) || qsa_i64(c,a[3])!=int64_t(pos)) return false;
        uint64_t counts[]={2*hq*dim,hk*dim,hi*di,1,hq*dim,hk*dim,hi*di,dim,dim,di};
        for (uint32_t i=0;i<10;++i) if (i!=3 && !faixa_float(c,a[i],i>=4 && i<=6 ? 2 : 1,counts[i])) return false;
        uint64_t req=t.requisicao;
        return inicio(a[0])==req*2*hq*dim && inicio(a[1])==req*hk*dim && inicio(a[2])==req*(hi+1)*di &&
            inicio(a[4])==req*hq*dim && inicio(a[5])==req*hk*dim && inicio(a[6])==req*hi*di &&
            inicio(a[7])==0 && inicio(a[8])==0 && inicio(a[9])==0;
    }
    if (op==Opcode::QSA_CACHE) {
        if (t.acessos_quantidade!=8 || !hk || hk>128 || !dim || dim>512 || !di || di>512 ||
            !faixa_float(c,a[0],1,hk*dim) || !faixa_float(c,a[1],1,hk*dim) || !faixa_float(c,a[2],1,di) ||
            !qsa_inteiro(c,a[4],1,1,TipoDado::I64) || qsa_i64(c,a[4])!=int64_t(pos) ||
            !faixa_float(c,a[5],2,hk*dim) || !faixa_float(c,a[6],2,hk*dim) || !faixa_float(c,a[7],2,di)) return false;
        uint64_t cap=c.vinculos[a[5].buffer].elementos/(hk*dim);
        uint64_t req=t.requisicao,base=req*tamanho(a[3])*pagina+pos;
        return qsa_requisicao(c,t,a[3]) && c.vinculos[a[5].buffer].elementos==cap*hk*dim &&
            c.vinculos[a[6].buffer].elementos==cap*hk*dim && c.vinculos[a[7].buffer].elementos==cap*di &&
            qsa_paginas(c,a[3],pagina,cap) && pos<tamanho(a[3])*pagina && inicio(a[4])==req &&
            inicio(a[0])==req*hk*dim && inicio(a[1])==req*hk*dim && inicio(a[5])==base*hk*dim &&
            inicio(a[6])==base*hk*dim && inicio(a[7])==base*di;
    }
    if (op==Opcode::QSA_COMPRIMIR) {
        if (t.acessos_quantidade!=5 || !di || di>512 || !ratio || ratio>32 || !pagina || pagina%ratio ||
            (pos+1)%ratio || !qsa_rope_parametros(c,t,di) || !faixa_float(c,a[0],1,ratio*di) ||
            !faixa_float(c,a[1],1,di) || !faixa_float(c,a[3],2,di) || !qsa_frequencias(c,t,a[4])) return false;
        uint64_t cap=c.vinculos[a[0].buffer].elementos/di;
        uint64_t base=uint64_t(t.requisicao)*tamanho(a[2])*pagina+pos+1-ratio;
        return qsa_requisicao(c,t,a[2]) && c.vinculos[a[0].buffer].elementos==cap*di &&
            c.vinculos[a[3].buffer].elementos==(cap/ratio)*di && qsa_paginas(c,a[2],pagina,cap) &&
            pos<tamanho(a[2])*pagina && inicio(a[0])==base*di && inicio(a[3])==base/ratio*di && inicio(a[1])==0;
    }
    if (op==Opcode::QSA_PONTUAR) {
        if (t.acessos_quantidade!=4 || !hi || hi>128 || !di || di>512 || !ratio || ratio>32 || !pagina || pagina%ratio ||
            !t.quantidade || !faixa_float(c,a[0],1,hi*di) || !faixa_float(c,a[1],1,uint64_t(t.quantidade)*di) ||
            !faixa_float(c,a[3],2,t.quantidade)) return false;
        uint64_t cap=c.vinculos[a[1].buffer].elementos/di*ratio;
        if (!qsa_requisicao(c,t,a[2]) || c.vinculos[a[1].buffer].elementos%di || !qsa_paginas(c,a[2],pagina,cap)) return false;
        uint64_t lote=c.vinculos[a[2].buffer].elementos/tamanho(a[2]),grupos=c.vinculos[a[3].buffer].elementos/lote,
            req=t.requisicao;
        return c.vinculos[a[3].buffer].elementos==lote*grupos && uint64_t(t.inicio)+t.quantidade<=grupos &&
            grupos<=tamanho(a[2])*pagina/ratio && inicio(a[0])==req*hi*di &&
            inicio(a[1])==(req*tamanho(a[2])*pagina/ratio+t.inicio)*di && inicio(a[3])==req*grupos+t.inicio;
    }
    if (op==Opcode::QSA_SELECIONAR) {
        uint64_t total=parametro(c,t,Parametro::TAMANHO),grupos=parametro(c,t,Parametro::GRUPOS),
            budget=parametro(c,t,Parametro::BUDGET),n=parametro(c,t,Parametro::SELECIONADOS);
        if (!ratio || ratio>32 || !total || total>131072 || grupos!=total/ratio || !budget || budget>4096 ||
            !n || n>4096 || n!=(grupos<budget/ratio ? grupos : budget/ratio)*ratio+total%ratio ||
            t.requisicao<0 || t.requisicao>=8 || t.acessos_quantidade!=(grupos>budget/ratio ? 2u : 1u) ||
            !qsa_inteiro(c,a[0],2,n,TipoDado::I64) || inicio(a[0])!=uint64_t(t.requisicao)*n) return false;
        if (t.acessos_quantidade==2) {
            if (!faixa_float(c,a[1],1,grupos) || inicio(a[1])!=uint64_t(t.requisicao)*grupos) return false;
            for (uint64_t i=0;i<grupos;++i) if (!isfinite(ler_float(c,a[1],i))) return false;
        }
        return true;
    }
    if (op==Opcode::QSA_ATENDER) {
        uint64_t n=parametro(c,t,Parametro::SELECIONADOS),kh=parametro(c,t,Parametro::HEAD_KV);
        if (t.acessos_quantidade!=7 || !dim || dim>512 || !hk || hk>128 || !hq || hq>128 || hq%hk ||
            t.cabeca<0 || uint64_t(t.cabeca)>=hq || kh!=uint64_t(t.cabeca)/(hq/hk) || !n || n>4096 ||
            !faixa_float(c,a[0],1,dim) || !faixa_float(c,a[1],1,dim) || !qsa_inteiro(c,a[2],1,n,TipoDado::I64) ||
            !faixa_float(c,a[3],1,pos*hk*dim+dim) || !faixa_float(c,a[4],1,pos*hk*dim+dim) || !faixa_float(c,a[6],2,dim)) return false;
        uint64_t cap=c.vinculos[a[3].buffer].elementos/(hk*dim);
        if (c.vinculos[a[3].buffer].elementos!=cap*hk*dim || c.vinculos[a[4].buffer].elementos!=cap*hk*dim ||
            !qsa_paginas(c,a[5],pagina,cap) || !qsa_requisicao(c,t,a[5]) || pos>=tamanho(a[5])*pagina) return false;
        uint64_t req=t.requisicao,base=(req*tamanho(a[5])*pagina*hk+kh)*dim,head=req*hq+t.cabeca;
        if (inicio(a[0])!=head*dim || inicio(a[1])!=(2*head+1)*dim || inicio(a[2])!=req*n ||
            inicio(a[3])!=base || inicio(a[4])!=base || inicio(a[6])!=head*dim) return false;
        int64_t anterior=-1;
        for (uint64_t i=0;i<n;++i) { int64_t id=qsa_i64(c,a[2],i); if (id<=anterior || id>int64_t(pos)) return false; anterior=id; }
        if (t.flags==0x51434116u && n==2051 && dim==256 && hk==2 && pagina==16 && hq==24 &&
            uint32_t(parametro(c,t,Parametro::EPS_BITS))==0x3d800000u) {
            // R38: o ramo split da configuracao Original guarda no maximo
            // QSA_PARTES_MAX particoes; mesma familia que a bridge op3 admite.
            const uint64_t splits=parametro(c,t,Parametro::QSA_KV_SPLITS),bn=parametro(c,t,Parametro::QSA_BLOCK_N);
            const bool familia=(splits==64 && (bn==32 || bn==64)) || ((splits==16 || splits==32) && bn==32);
            if (!familia) return false;
            // R39: o ramo split grava as parciais no workspace global desta CTA.
            if (blockDim.x==128 && !qsa_parciais_cta_admitida()) return false;
        }
        return true;
    }
    return false;
}
__device__ float qsa_normalizado(const ConfigRuntime& c,const AcessoGPU& x,const AcessoGPU& w,
        uint64_t base,uint32_t j,float inv) {
    return (ler_float(c,x,base+j)*inv)*(1.0f+ler_float(c,w,j));
}
// Mesmo operador RoPE: tabela emprestada e fronteiras BF16 do caller ATOM.
// O caminho false conserva a expressão F32 do operador legado.
__device__ float qsa_rotacionar(float primeiro,float segundo,uint32_t j,uint32_t rotary,
        float co,float si,bool fronteiras_bf16
        ) {
    if(fronteiras_bf16) {
        co=arredondar_bf16(co);si=arredondar_bf16(si);
        float x=j<rotary/2 ? primeiro:segundo;
        float y=j<rotary/2 ? -segundo:primeiro;
        volatile float xc=x*co,ys=y*si;
        return arredondar_bf16(arredondar_bf16(xc)+arredondar_bf16(ys));
    }
    return j<rotary/2 ? primeiro*co-segundo*si : segundo*co+primeiro*si;
}
__device__ float qsa_rotacionar(float primeiro,float segundo,uint32_t j,uint32_t rotary,int64_t pos,float frequencia) {
    uint32_t metade=rotary/2;
    // Uma ULP de powf em frequência é amplificada por posições longas.
    // A frequência canônica já foi calculada pelo proprietário PyTorch em F32.
    volatile float angle=float(pos)*frequencia;
    float co=cosf(angle),si=sinf(angle);
    return qsa_rotacionar(primeiro,segundo,j,rotary,co,si,false);
}
// R31/R38: denominador da classe (reducer 32/16 segmentos): folha k =
// fma(e[proprio],s[proprio],somas[par]); arvore estridada metade/2..1.
template<uint32_t L>
__device__ __forceinline__ float qsa_den_classe(const float* den_part,const float* fator_part,
        const float* somas,uint32_t classe) {
    constexpr uint32_t metade=1u<<L;
    ArvoreFluxo<L> arvore;
    for (uint32_t k0=0;k0<metade;++k0) {
        const uint32_t k=indice_bitreverso<L>(k0);
        const uint32_t proprio=k+classe*metade,par=k+(1-classe)*metade;
        arvore.empurrar(k0,__builtin_fmaf(den_part[proprio],fator_part[proprio],somas[par]));
    }
    return arvore.total;
}
// R39: parciais_privadas!=nullptr = float[2*QSA_PARTES_MAX] da pilha do chamador (nenhum chamador atual: os corpos
// rodam no persistente); nullptr = workspace global da CTA.
// P3-QSA: o ramo QSA_SELECIONAR de executar_qsa com GRUPOS/BUDGET/COMPRESSAO/TAMANHO já conhecidos pelo caller
// (qsa_score_select_corpo os gravou na lista de parâmetros da tarefa `select`): sem as ~12 buscas lineares de
// parâmetro do prólogo de executar_qsa. Mesma seleção radix, mesma expansão pelas 128 lanes; com acessos==1 (grupos
// <= budget/ratio) o laço serial da thread 0 produz ids[k]=k para k < total, aqui escrito pelas 128 lanes (mesmos
// valores finais, lidos pelo caller só depois da barreira). false (nada escrito): o caller segue executar_qsa.
__device__ __attribute__((noinline)) bool qsa_selecionar_p3(const ConfigRuntime& c,const AcessoGPU* a,uint32_t nacessos,
        uint32_t grupos_radix,uint32_t budget_radix,uint32_t ratio,uint32_t total) {
    if (blockDim.x!=128 || !ratio) return false;
    const uint32_t n_radix=grupos_radix<budget_radix/ratio ? grupos_radix : budget_radix/ratio;
    auto* ids_radix=reinterpret_cast<int64_t*>(c.vinculos[a[0].buffer].endereco)+inicio(a[0]);
    if (nacessos==1) {
        if (n_radix!=grupos_radix) return false;
        for (uint32_t k=threadIdx.x;k<total;k+=128) ids_radix[k]=k;
        return true;
    }
    if (nacessos!=2 || n_radix>8*128) return false;
    MK_MARCA_CORPO(2);
    // P5-D: mesma seleção e mesma expansão (native/radix_scan_p2.h) com prefixo comum, parada antecipada e a
    // expansão escrita direto no destino; recusa (NaN) -> false sem escrever ids, como o radix-reg.
    if (grupos_radix<=128*RADIX_REG_R) {
        const VinculoGPU vs=c.vinculos[a[1].buffer];
        if (!gguf_vinculos::tipo(vs.dtype) && vs.dtype==uint32_t(TipoDado::F32)) {
            namespace rs=::megakernel::radix_scan_p2;
            MK_LDS_FOLHA(uint32_t,area_p5,0,rs::P5_LDS_PALAVRAS<RADIX_REG_R>);
            if (!rs::selecionar_expandir_p5<RADIX_REG_R>(reinterpret_cast<const float*>(vs.endereco)+inicio(a[1]),
                    ids_radix,grupos_radix,n_radix,ratio,total,area_p5)) return false;
            MK_MARCA_SELETOR(3);
            return true;
        }
    }
    const bool paralelo=grupos_radix<=128*RADIX_REG_R ? qsa_selecionar_radix_reg(c,a[1],ids_radix,grupos_radix,n_radix)
                                                       : qsa_selecionar_radix(c,a[1],ids_radix,grupos_radix,n_radix);
    if (!paralelo) return false;  // NaN: ids intactos (o radix sai antes de qualquer escrita)
    MK_MARCA_SELETOR(3);
    int64_t grupo[8];
#pragma unroll
    for (uint32_t k=0;k<8;++k) {
        const uint32_t i=threadIdx.x+128*k;
        grupo[k]=i<n_radix ? ids_radix[i] : 0;
    }
    __syncthreads();
#pragma unroll
    for (uint32_t k=0;k<8;++k) {
        const uint32_t i=threadIdx.x+128*k;
        if (i<n_radix) for (uint32_t j=0;j<ratio;++j) ids_radix[uint64_t(i)*ratio+j]=grupo[k]*ratio+j;
    }
    for (uint32_t i=grupos_radix*ratio+threadIdx.x;i<total;i+=128)
        ids_radix[n_radix*ratio+i-grupos_radix*ratio]=i;
    return true;
}
// ALARGA-SEL: uma parte (faixa estática [p0, p1) das posições de ids/out da linha) do QSA_SELECIONAR de
// qsa_selecionar_p3 + executar_qsa + cópia final do caller. Todas as partes refazem a seleção inteira (só depende dos
// scores) e gravam só a sua faixa: ids (int64) e out (int32) com os mesmos valores de antes; o -1 de out em
// [selecionados, largura) também fica com a parte dona da posição. Caminhos:
//  - nacessos==1 (grupos <= budget/ratio): ids[k] = out[k] = k para k < total;
//  - P5 (scores F32, grupos <= 128*RADIX_REG_R, sem NaN): selecionar_expandir_fatia;
//  - senão, a seleção de antes (radix legado; com NaN o laço serial de executar_qsa) com o scratch dos n grupos no
//    INÍCIO DA PRÓPRIA FAIXA (ids+p0; o plano garante faixa >= n: largura 2051, budget 2048, <= 4 partes) e a expansão
//    da faixa a partir dele. O scratch fica em [p0, p0+n) ⊂ [0, n*ratio), sobrescrito pela expansão.
// lds: área FOLHA do P5. Chamado por todas as threads (uniforme).
__device__ __attribute__((noinline)) void qsa_selecionar_fatia(const ConfigRuntime& c,const AcessoGPU* a,
        uint32_t nacessos,uint32_t grupos,uint32_t budget,uint32_t ratio,uint32_t total,uint32_t selecionados,
        int64_t* ids,int32_t* out,uint32_t p0,uint32_t p1) {
    namespace rs=::megakernel::radix_scan_p2;
    const uint32_t n=grupos<budget/ratio ? grupos : budget/ratio;
    if (nacessos==1) {
        for (uint32_t k=p0+threadIdx.x;k<(p1<total ? p1:total);k+=128) { ids[k]=k;out[k]=int32_t(k); }
    } else {
        bool feito=false;
        if (grupos<=128*RADIX_REG_R) {
            const VinculoGPU vs=c.vinculos[a[1].buffer];
            if (!gguf_vinculos::tipo(vs.dtype) && vs.dtype==uint32_t(TipoDado::F32)) {
                MK_LDS_FOLHA(uint32_t,area_p5,0,rs::P5_LDS_PALAVRAS<RADIX_REG_R>);
                feito=rs::selecionar_expandir_fatia<RADIX_REG_R>(reinterpret_cast<const float*>(vs.endereco)+inicio(a[1]),
                    ids,out,grupos,n,ratio,total,p0,p1,area_p5);
            }
        }
        if (!feito) {
            int64_t* scratch=ids+p0;
            const bool paralelo=grupos<=128*RADIX_REG_R ? qsa_selecionar_radix_reg(c,a[1],scratch,grupos,n)
                                                        : qsa_selecionar_radix(c,a[1],scratch,grupos,n);
            if (!paralelo && !threadIdx.x) {  // laço serial de executar_qsa (NaN), no scratch
                uint32_t usados=0;
                for (uint32_t g=0;g<grupos;++g) {
                    float score=ler_float(c,a[1],g); uint32_t lugar=0;
                    while (lugar<usados && ler_float(c,a[1],scratch[lugar])>=score) ++lugar;
                    if (lugar<n) {
                        uint32_t fim=usados<n ? usados : n-1;
                        for (uint32_t j=fim;j>lugar;--j) scratch[j]=scratch[j-1];
                        scratch[lugar]=g; if (usados<n) ++usados;
                    }
                }
                for (uint32_t i=1;i<n;++i) { int64_t v=scratch[i]; uint32_t j=i; while (j && scratch[j-1]>v) { scratch[j]=scratch[j-1]; --j; } scratch[j]=v; }
            }
            __syncthreads();
            rs::alarga_sel_expandir_grupos(scratch,ids,out,grupos,n,ratio,total,p0,p1);
        }
    }
    for (uint32_t i=(selecionados>p0 ? selecionados:p0)+threadIdx.x;i<p1;i+=128) out[i]=-1;
}
__device__ void executar_qsa(const ConfigRuntime& c,const TarefaGPU& t,float* parciais_privadas=nullptr) {
    const auto* a=c.acessos+t.acessos_inicio;
    auto op=static_cast<Opcode>(t.opcode);
    uint32_t dim=parametro(c,t,Parametro::DIM),di=parametro(c,t,Parametro::DIM_INDICE),
        hk=parametro(c,t,Parametro::HEADS_KV),hq=parametro(c,t,Parametro::HEADS_Q),
        hi=parametro(c,t,Parametro::HEADS_INDICE),rot=parametro(c,t,Parametro::ROTARY),
        pagina=parametro(c,t,Parametro::PAGINA),ratio=parametro(c,t,Parametro::COMPRESSAO);
    int64_t pos=parametro(c,t,Parametro::CONTEXTO);
    float eps=__uint_as_float(uint32_t(parametro(c,t,Parametro::EPS_BITS)));
    if (op==Opcode::QSA_PREPARAR) {
        uint32_t lane=threadIdx.x%32,wave=threadIdx.x/32;
        for (uint32_t tipo=0;tipo<3;++tipo) {
            uint32_t heads=tipo==0 ? hq : tipo==1 ? hk : hi,largura=tipo==2 ? di : dim;
            uint32_t stride=tipo==0 ? 2*largura : largura;
            for (uint32_t h=wave;h<heads;h+=blockDim.x/32) {
                float soma=0;
                for (uint32_t j=lane;j<largura;j+=32) { float v=ler_float(c,a[tipo],uint64_t(h)*stride+j); soma+=v*v; }
                for (uint32_t d=16;d;d/=2) soma+=__shfl_down(soma,d,32);
                float inv=rsqrtf(__shfl(soma,0,32)/largura+eps);
                for (uint32_t j=lane;j<largura;j+=32) {
                    float valor=qsa_normalizado(c,a[tipo],a[7+tipo],uint64_t(h)*stride,j,inv);
                    if (j<rot) {
                        uint32_t jj=j%(rot/2);
                        float primeiro=qsa_normalizado(c,a[tipo],a[7+tipo],uint64_t(h)*stride,jj,inv),
                            segundo=qsa_normalizado(c,a[tipo],a[7+tipo],uint64_t(h)*stride,jj+rot/2,inv);
                        valor=qsa_rotacionar(primeiro,segundo,j,rot,pos+parametro(c,t,Parametro::ROPE_DESLOCAMENTO),ler_float(c,a[10],jj));
                    }
                    saida_float(c,a[4+tipo])[uint64_t(h)*largura+j]=valor;
                }
            }
        }
    } else if (op==Opcode::QSA_CACHE) {
        const bool pagina_lds=t.flags==0x51434216u || t.flags==0x51434b16u || t.flags==0x51435064u;
        uint64_t token=qsa_fisico(c,a[3],pos,pagina,pagina_lds);
        // Opt-in exclusivo do adapter ATOM BF16. O default flags=0 segue F32.
        // O adapter validou slots físicos na GPU antes de montar esta tarefa.
        if (t.flags == 0x51434216u) {
            if (hk!=1 || dim!=128 || c.vinculos[a[0].buffer].dtype!=uint32_t(TipoDado::BF16) ||
                c.vinculos[a[5].buffer].dtype!=uint32_t(TipoDado::BF16))return;
            const auto* origem=reinterpret_cast<const uint16_t*>(c.vinculos[a[0].buffer].endereco);
            auto* destino=reinterpret_cast<uint16_t*>(c.vinculos[a[5].buffer].endereco);
            for (uint32_t j=threadIdx.x;j<hk*dim;j+=blockDim.x)
                __builtin_memcpy(destino+token*hk*dim+j,origem+j,sizeof(uint16_t));
            return;
        }
        if(t.flags==0x51434b16u || t.flags==0x51435064u) {
            // Publicação nos pools originais; slots já mascarados pelo adapter.
            uint32_t bytes=t.flags==0x51435064u ? 8:2;
            for(uint32_t tipo=0;tipo<(bytes==8 ? 1u:2u);++tipo) {
                const uint64_t endereco=c.vinculos[a[tipo].buffer].endereco;
                // op6 publica axes[3] da LDS; só essa origem usa flat_load.
                // op5 mantém as cargas globais de K/V como antes.
                const auto* origem=bytes==8 ? (const uint8_t*)endereco
                                            : reinterpret_cast<const uint8_t*>(endereco);
                auto* destino=reinterpret_cast<uint8_t*>(c.vinculos[a[5+tipo].buffer].endereco);
                for(uint32_t j=threadIdx.x;j<hk*dim;j+=blockDim.x)
                    __builtin_memcpy(destino+(token*hk*dim+j)*bytes,origem+j*bytes,bytes);
            }
            return;
        }
        for (uint32_t j=threadIdx.x;j<hk*dim;j+=blockDim.x) {
            reinterpret_cast<float*>(c.vinculos[a[5].buffer].endereco)[token*hk*dim+j]=ler_float(c,a[0],j);
            reinterpret_cast<float*>(c.vinculos[a[6].buffer].endereco)[token*hk*dim+j]=ler_float(c,a[1],j);
        }
        for (uint32_t j=threadIdx.x;j<di;j+=blockDim.x)
            reinterpret_cast<float*>(c.vinculos[a[7].buffer].endereco)[token*di+j]=ler_float(c,a[2],j);
    } else if (op==Opcode::QSA_COMPRIMIR) {
        // Opt-in pooling BF16 separado: norma e RoPE seguem seus callers.
        if(t.flags==0x51435016u) {
            const auto raw=c.vinculos[a[0].buffer];
            auto* destino=reinterpret_cast<uint16_t*>(c.vinculos[a[3].buffer].endereco);
            uint64_t paginas=raw.elementos/(pagina*di);
            // P3-QSA: as páginas físicas dos `ratio` tokens (as mesmas para toda dimensão j) e depois as `ratio`
            // cargas do raw saem juntas; a soma segue em ordem de k só com os tokens válidos (mesmo teste).
            if(ratio<=8) {
                int64_t fisica[8];
#pragma unroll
                for(uint32_t k=0;k<8;++k) {
                    const int64_t token=pos+1-ratio+k;
                    fisica[k]=-1;
                    if(k<ratio && token>=0 && uint64_t(token)/pagina<tamanho(a[2]))
                        fisica[k]=reinterpret_cast<const int32_t*>(c.vinculos[a[2].buffer].endereco)
                            [inicio(a[2])+uint64_t(token)/pagina];
                }
                for(uint32_t j=threadIdx.x;j<di;j+=blockDim.x) {
                    float v[8];
#pragma unroll
                    for(uint32_t k=0;k<8;++k) {
                        const int64_t token=pos+1-ratio+k;
                        v[k]=fisica[k]>=0 && uint64_t(fisica[k])<paginas
                            ? carregar(raw,(uint64_t(fisica[k])*pagina+uint64_t(token)%pagina)*di+j) : 0.0f;
                    }
                    float soma=0;
#pragma unroll
                    for(uint32_t k=0;k<8;++k)
                        if(k<ratio && fisica[k]>=0 && uint64_t(fisica[k])<paginas)soma+=v[k];
                    destino[j]=uint16_t(__float_as_uint(arredondar_bf16(soma/ratio))>>16);
                }
                return;
            }
            for(uint32_t j=threadIdx.x;j<di;j+=blockDim.x) {
                float soma=0;
                for(uint32_t k=0;k<ratio;++k) {
                    int64_t token=pos+1-ratio+k;
                    int64_t fisica=-1;
                    if(token>=0 && uint64_t(token)/pagina<tamanho(a[2]))
                        fisica=reinterpret_cast<const int32_t*>(c.vinculos[a[2].buffer].endereco)
                            [inicio(a[2])+uint64_t(token)/pagina];
                    if(fisica>=0 && uint64_t(fisica)<paginas)
                        soma+=carregar(raw,(uint64_t(fisica)*pagina+uint64_t(token)%pagina)*di+j);
                }
                destino[j]=uint16_t(__float_as_uint(arredondar_bf16(soma/ratio))>>16);
            }
            return;
        }
        MK_LDS_FOLHA(float,pooled,0,512);MK_LDS_FOLHA(float,reducoes,2048,4);
        const auto raw=c.vinculos[a[0].buffer];
        for (uint32_t j=threadIdx.x;j<di;j+=blockDim.x) {
            float soma=0;
            for (uint32_t k=0;k<ratio;++k) soma+=carregar(raw,qsa_fisico(c,a[2],pos+1-ratio+k,pagina)*di+j);
            pooled[j]=soma/ratio;
        }
        __syncthreads();
        float soma=0;
        for (uint32_t j=threadIdx.x;j<di;j+=blockDim.x) soma+=pooled[j]*pooled[j];
        for (uint32_t d=16;d;d/=2) soma+=__shfl_down(soma,d,32);
        if (!(threadIdx.x%32)) reducoes[threadIdx.x/32]=soma;
        __syncthreads();
        if (!threadIdx.x) reducoes[0]=rsqrtf(((reducoes[0]+reducoes[1])+(reducoes[2]+reducoes[3]))/di+eps);
        __syncthreads();
        uint64_t fisico=qsa_fisico(c,a[2],pos+1-ratio,pagina)/ratio;
        for (uint32_t j=threadIdx.x;j<di;j+=blockDim.x) {
            float valor=(pooled[j]*reducoes[0])*(1.0f+ler_float(c,a[1],j));
            if (j<rot) {
                uint32_t jj=j%(rot/2);
                float primeiro=(pooled[jj]*reducoes[0])*(1.0f+ler_float(c,a[1],jj)),
                    segundo=(pooled[jj+rot/2]*reducoes[0])*(1.0f+ler_float(c,a[1],jj+rot/2));
                valor=qsa_rotacionar(primeiro,segundo,j,rot,pos+1-ratio+parametro(c,t,Parametro::ROPE_DESLOCAMENTO),ler_float(c,a[4],jj));
            }
            reinterpret_cast<float*>(c.vinculos[a[3].buffer].endereco)[fisico*di+j]=valor;
        }
    } else if (op==Opcode::QSA_PONTUAR) {
        if (qsa_pontuar_paralelo(c,t,a,hi,di,ratio,pagina)) return;
        const auto keys=c.vinculos[a[1].buffer];
        for (uint32_t i=threadIdx.x;i<t.quantidade;i+=blockDim.x) {
            uint64_t fisico=qsa_fisico(c,a[2],uint64_t(t.inicio+i)*ratio,pagina)/ratio;
            float score=0;
            for (uint32_t h=0;h<hi;++h) {
                float dot=0;
                // R54 (D-R32-1): ordem do _qsa_paged_mqa_logits_kernel Original (ops/qsa.py:723-724,
                // ttgir sizePerThread [1,8] x threadsPerWarp [4,16], BLOCK_D 128): 16 lanes somam em
                // sequencia os 8 produtos das dimensoes c*8..c*8+7; borboleta DPP xor 8,4,2,1.
                // BF16*BF16 e exato em F32, entao a fma contraida do 1o par nao muda bits.
                // Borboleta em fluxo: lanes na ordem bit-reversa (0,8,4,12,...) numa arvore balanceada
                // = (l0+l8)+(l4+l12)... (4 pendentes vivos em vez de 16 parciais).
                if (di==128) {
                    ArvoreFluxo<4> arvore;
                    for (uint32_t k0=0;k0<16;++k0) {
                        const uint32_t l=indice_bitreverso<4>(k0);
                        float s=__fmul_rn(ler_float(c,a[0],h*di+l*8),carregar(keys,fisico*di+l*8));
                        for (uint32_t k=1;k<8;++k)
                            s=__fadd_rn(s,__fmul_rn(ler_float(c,a[0],h*di+l*8+k),carregar(keys,fisico*di+l*8+k)));
                        arvore.empurrar(k0,s);
                    }
                    dot=arvore.total;
                } else
                for (uint32_t j=0;j<di;++j) dot+=ler_float(c,a[0],h*di+j)*carregar(keys,fisico*di+j);
                score+=fmaxf(0.0f,dot);
            }
            // qsa.py:709-726: soma dos max por head, depois score/=score_divisor,
            // divisor=sqrt(head_dim) (qsa.py:849). Seleção radix inalterada.
            score/=sqrtf(float(di));
            saida_float(c,a[3])[i]=score;
        }
    } else if (op==Opcode::QSA_SELECIONAR) {
        const uint32_t grupos_radix=parametro(c,t,Parametro::GRUPOS),
            budget_radix=parametro(c,t,Parametro::BUDGET),
            n_radix=grupos_radix<budget_radix/ratio ? grupos_radix : budget_radix/ratio;
        auto* ids_radix=reinterpret_cast<int64_t*>(c.vinculos[a[0].buffer].endereco)+inicio(a[0]);
        MK_MARCA_CORPO(2);
        // P2-DRAFT: chaves em registradores até 128*RADIX_REG_R grupos (16k de contexto); acima, o radix de antes.
        const bool paralelo=t.acessos_quantidade==2 &&
            (grupos_radix<=128*RADIX_REG_R ? qsa_selecionar_radix_reg(c,a[1],ids_radix,grupos_radix,n_radix)
                                           : qsa_selecionar_radix(c,a[1],ids_radix,grupos_radix,n_radix));
        if (paralelo) MK_MARCA_SELETOR(3);
        // R69: expansao grupo->tokens pelas 128 lanes (antes: thread 0 em serie).
        // Todos os n IDs de grupo sao lidos antes de qualquer escrita (a barreira
        // separa as fases): mesmos valores e posicoes da expansao de tras para frente.
        if (paralelo && n_radix<=8*128) {
            const uint32_t total=parametro(c,t,Parametro::TAMANHO);
            int64_t grupo[8];
#pragma unroll
            for (uint32_t k=0;k<8;++k) {
                const uint32_t i=threadIdx.x+128*k;
                grupo[k]=i<n_radix ? ids_radix[i] : 0;
            }
            __syncthreads();
#pragma unroll
            for (uint32_t k=0;k<8;++k) {
                const uint32_t i=threadIdx.x+128*k;
                if (i<n_radix) for (uint32_t j=0;j<ratio;++j) ids_radix[uint64_t(i)*ratio+j]=grupo[k]*ratio+j;
            }
            for (uint32_t i=grupos_radix*ratio+threadIdx.x;i<total;i+=128)
                ids_radix[n_radix*ratio+i-grupos_radix*ratio]=i;
            return;
        }
        if (!threadIdx.x) {
            uint32_t total=parametro(c,t,Parametro::TAMANHO),grupos=parametro(c,t,Parametro::GRUPOS),
                budget=parametro(c,t,Parametro::BUDGET),n=grupos<budget/ratio ? grupos : budget/ratio;
            int64_t* ids=reinterpret_cast<int64_t*>(c.vinculos[a[0].buffer].endereco)+inicio(a[0]);
            if (t.acessos_quantidade==1) for (uint32_t i=0;i<n;++i) ids[i]=i;
            else if (!paralelo) {
                uint32_t usados=0;
                for (uint32_t g=0;g<grupos;++g) {
                    float score=ler_float(c,a[1],g); uint32_t lugar=0;
                    while (lugar<usados && ler_float(c,a[1],ids[lugar])>=score) ++lugar;
                    if (lugar<n) {
                        uint32_t fim=usados<n ? usados : n-1;
                        for (uint32_t j=fim;j>lugar;--j) ids[j]=ids[j-1];
                        ids[lugar]=g; if (usados<n) ++usados;
                    }
                }
                for (uint32_t i=1;i<n;++i) { int64_t v=ids[i]; uint32_t j=i; while (j && ids[j-1]>v) { ids[j]=ids[j-1]; --j; } ids[j]=v; }
            }
            // Expansão de trás para frente preserva o scratch de grupos.
            for (uint32_t i=n;i>0;--i) { int64_t grupo=ids[i-1]; for (uint32_t j=0;j<ratio;++j) ids[(i-1)*ratio+j]=grupo*ratio+j; }
            for (uint32_t i=grupos*ratio;i<total;++i) ids[n*ratio+i-grupos*ratio]=i;
        }
    } else if (op==Opcode::QSA_ATENDER) {
        // Softmax online por tiles: armazenamento compartilhado independente do contexto.
        // R35: layout FOLHA da atencao (bytes): pesos 0, controle 512, parciais
        // 528..1552, qk_keys 1552 (2 waves x 16 x 64 BF16), qk_query 5648,
        // pv_prob 6160, pv_saida 6288..7312.
        MK_LDS_FOLHA(float,pesos,0,128);MK_LDS_FOLHA(float,controle,512,4);
        uint32_t n=parametro(c,t,Parametro::SELECIONADOS),kh=parametro(c,t,Parametro::HEAD_KV);
        const auto keys=c.vinculos[a[3].buffer],values=c.vinculos[a[4].buffer];
        bool atom=t.flags==0x51434116u;
        float scale=__uint_as_float(uint32_t(parametro(c,t,Parametro::EPS_BITS)));
        // Particao por TOPK, nao pela quantidade de IDs validos. Os opt-ins
        // QK/PV selecionam as contracoes; CONFIG recebe a escolha do Original.
        if (atom && n==2051 && dim==256 && hk==2 && pagina==16 &&
            hq==24 && blockDim.x==128 &&
            __float_as_uint(scale)==0x3d800000u) {
            MK_LDS_FOLHA(float,max_part,528,64);MK_LDS_FOLHA(float,den_part,784,64);
            MK_LDS_FOLHA(float,fator_part,1040,64);MK_LDS_FOLHA(float,somas,1296,64);
            MK_LDS_FOLHA(float,den_classe,7312,2);  // R31: reducer 32/16 segmentos
            // Adapter emite a configuracao Original para M fisico e CU real.
            const uint32_t splits=parametro(c,t,Parametro::QSA_KV_SPLITS);
            const uint32_t bn=parametro(c,t,Parametro::QSA_BLOCK_N);
            const uint32_t part_size=((n+splits*bn-1)/(splits*bn))*bn;
            const uint32_t ativos=(n+part_size-1)/part_size;
#if defined(__HIP_DEVICE_COMPILE__)
            // Reusa o MFMA K16 gfx942 existente, K primeiro e query segundo.
            // Dois tiles16 simultaneos (uma wave cada), sem packing alternativo.
            // R35 (--qsa-atencao-qk-fatia64): staging K em fatias de 64 canais por
            // wave (16 linhas x 64). A cadeia MFMA K16 e a mesma: 16 passos em
            // ordem de k; o acumulador de uma fatia entra como seed (operando C)
            // da primeira MFMA da seguinte, o valor que ela usaria em K256.
            constexpr uint32_t qk_fatia=64;
            MK_LDS_FOLHA(uint16_t,qk_keys,1552,2*16*qk_fatia);MK_LDS_FOLHA(uint16_t,qk_query,5648,256);
            // V/P reutiliza o tile de K: 16 canais x BN<=64 por wave (BN 32/64 pela bridge).
            static_assert(16*64<=16*qk_fatia,"PV tile fits in the K slice");
            MK_LDS_FOLHA(uint16_t,pv_prob,6160,64);
            MK_LDS_FOLHA(float,pv_saida,6288,256);
            for (uint32_t j=threadIdx.x;j<256;j+=blockDim.x) {
                volatile float qs=ler_float(c,a[0],j)*scale;
                qk_query[j]=uint16_t(__float_as_uint(arredondar_bf16(qs*1.4426950408889634f))>>16);
            }
#endif
            // R38 (scratch): n==2051 com part_size>=64 (familias validadas:
            // splits64/BN32|64, splits16|32/BN32) da ativos<=33; as particoes
            // >=33 nunca sao gravadas e valem zero no redutor (mesmas FMA com
            // operandos 0). Antes [2][64]: 512 B/lane de scratch, agora 264 B.
            // R39: as parciais moram no workspace global da CTA (0 B de scratch);
            // particoes p>=ativos continuam +0 na leitura (parcial_qsa), sem
            // zero-init: toda p<ativos e gravada para toda j antes do redutor.
            const ParciaisQSA parciais=parciais_privadas
                ? ParciaisQSA{parciais_privadas,2,7} : qsa_parciais_cta();
            if (threadIdx.x<64) { max_part[threadIdx.x]=-INFINITY; den_part[threadIdx.x]=0; }
#if defined(__HIP_DEVICE_COMPILE__)
            // R69: linha KV (fisico*hk+kh) de cada posicao do bloco BN, resolvida uma vez
            // por bloco (antes: id->pagina->linha por ELEMENTO, em K e em V). Mora em
            // fator_part, livre ate o reducer final (que o reescreve antes de ler).
            MK_LDS_FOLHA(int32_t,linha_kv,1040,64);
            const auto* kb=reinterpret_cast<const uint16_t*>(keys.endereco);
            const auto* vb=reinterpret_cast<const uint16_t*>(values.endereco);
            const bool vet=!((keys.endereco|values.endereco)&15u) && keys.elementos==values.elementos &&
                keys.elementos/dim<=0x7fffffffu;
#endif
            __syncthreads();
            // Perfil privado legado:64/64/33; CONFIG deriva partes e blocosBN.
            for (uint32_t p=0;p<ativos;++p) {
                if (!threadIdx.x) { max_part[p]=-1.0e20f; den_part[p]=0; }
#if defined(__HIP_DEVICE_COMPILE__)
                for (uint32_t j=threadIdx.x;j<256;j+=blockDim.x) pv_saida[j]=0;
#endif
                __syncthreads();
                for (uint32_t base=p*part_size;base<(p+1)*part_size && base<n;base+=bn) {
                uint32_t i=threadIdx.x;
#if defined(__HIP_DEVICE_COMPILE__)
                const uint32_t wave=threadIdx.x/64,lane=threadIdx.x%64;
                if (vet) {
                    if (threadIdx.x<bn) {
                        const uint32_t pos=threadIdx.x;
                        int64_t id=base+pos<n ? reinterpret_cast<const int32_t*>(c.vinculos[a[2].buffer].endereco)[base+pos]:-1;
                        int64_t pg=-1;
                        if (id>=0 && uint64_t(id)/pagina<tamanho(a[5]))
                            pg=reinterpret_cast<const int32_t*>(c.vinculos[a[5].buffer].endereco)[inicio(a[5])+uint64_t(id)/pagina];
                        const bool valido=pg>=0 && uint64_t(pg)<keys.elementos/(pagina*hk*dim);
                        const uint64_t fisico=valido ? uint64_t(pg)*pagina+uint64_t(id)%pagina:0;
                        linha_kv[pos]=valido ? int32_t(fisico*hk+kh):-1;
                        pesos[pos+64]=valido ? 1.0f:0.0f;
                    }
                    __syncthreads();
                }
                for (uint32_t tile=0;tile<bn/16;tile+=2) {
                    (void)tile;
                    __builtin_trap();
                }
#else
                if (i<64) {
                    int64_t id=base+i<n ? reinterpret_cast<const int32_t*>(c.vinculos[a[2].buffer].endereco)[base+i]:-1;
                    int64_t pg=-1;
                    if (id>=0 && uint64_t(id)/pagina<tamanho(a[5]))
                        pg=reinterpret_cast<const int32_t*>(c.vinculos[a[5].buffer].endereco)[inicio(a[5])+uint64_t(id)/pagina];
                    bool valido=pg>=0 && uint64_t(pg)<keys.elementos/(pagina*hk*dim);
                    uint64_t fisico=valido ? uint64_t(pg)*pagina+uint64_t(id)%pagina:0;
                    float dot=0;
                    if (valido) for (uint32_t j=0;j<dim;++j) {
                        float q=ler_float(c,a[0],j);
                        volatile float qs=q*scale;
                        q=arredondar_bf16(qs*1.4426950408889634f);
                        dot+=q*carregar(keys,(fisico*hk+kh)*dim+j);
                    }
                    pesos[i]=valido ? dot:-1.0e20f;
                    pesos[i+64]=valido ? 1.0f:0.0f;
                }
#endif
                __syncthreads();
#if defined(__HIP_DEVICE_COMPILE__)
                // R69: maximo do bloco por borboleta fmaxf na wave 0 (bn<=64). O maximo
                // e o mesmo valor do laco serial (fmaxf e associativo/comutativo; NaN
                // ignorado nos dois); so o sinal de um maximo zero poderia diferir e
                // ele so entra em exp2(x-m) com x=+-0, onde exp2(+-0)=1.
                if (threadIdx.x<64) {
                    float m=threadIdx.x<bn ? pesos[threadIdx.x]:-1.0e20f;
#pragma unroll
                    for (uint32_t d=32;d;d>>=1) m=fmaxf(m,__shfl_xor(m,d,64));
                    m=fmaxf(-1.0e20f,m);
                    if (!threadIdx.x) {
                        m=fmaxf(max_part[p],m);
                        controle[2]=qsa_exp2_original(max_part[p]-m);
                        max_part[p]=m;
                    }
                }
#else
                if (!threadIdx.x) {
                    float m=-1.0e20f;
                    for (uint32_t j=0;j<bn;++j) m=fmaxf(m,pesos[j]);
                    m=fmaxf(max_part[p],m);
                    controle[2]=qsa_exp2_original(max_part[p]-m);
                    max_part[p]=m;
                }
#endif
                __syncthreads();
                if (i<bn) {
                    float v=pesos[i+64]!=0 ? qsa_exp2_original(pesos[i]-max_part[p]):0;
                    somas[i]=v;
                    pesos[i]=arredondar_bf16(v);
                }
                __syncthreads();
                if (!threadIdx.x) {
                    // Soma F32 separada do arredondamento BF16 empregado no PV.
                    // Layout MFMA transposto: quatro valores consecutivos por
                    // grupo de lane, tiles K16 em cadeia; depois XOR32/16.
                    // LLIR BN32 NZ2:1011-1025; BN64 6Z:1736 em diante.
                    float local[4];
                    for (uint32_t g=0;g<4;++g) {
                        local[g]=somas[4*g]+somas[4*g+1];
                        for (uint32_t r=2;r<bn/4;++r)
                            local[g]+=somas[16*(r/4)+4*g+r%4];
                    }
                    const float soma=(local[0]+local[2])+(local[1]+local[3]);
                    den_part[p]=fmaf(den_part[p],controle[2],soma);
                }
#if defined(__HIP_DEVICE_COMPILE__)
                if (i<bn) pv_prob[i]=uint16_t(__float_as_uint(pesos[i])>>16);
                __syncthreads();
                // Original transposto: V primeiro, P BF16 segundo, K=BN.
                // Duas/quatro MFMA K16 na mesma cadeia, conforme BN32/64.
                // R69: 16 canais x bn posicoes por wave = 2*bn cargas de 16 B (<=2 por
                // lane), transpostas no mesmo layout LDS [canal][pos]; o tile seguinte
                // fica em voo durante as MFMA deste.
                QsaU32x4 vreg[2];
                const auto carregar_v=[&](uint32_t tile_v) {
#pragma unroll
                    for (uint32_t r=0;r<2;++r) {
                        const uint32_t ch=lane+64*r;
                        vreg[r]=QsaU32x4{0,0,0,0};
                        if (ch<2*bn) {
                            const int32_t lin=linha_kv[ch/2];
                            if (lin>=0)
                                vreg[r]=*reinterpret_cast<const QsaU32x4*>(vb+uint64_t(lin)*dim+(tile_v+wave)*16+(ch%2)*8);
                        }
                    }
                };
                if (vet) carregar_v(0);
                for (uint32_t tile_v=0;tile_v<16;tile_v+=2) {
                    (void)tile_v;
                    __builtin_trap();
                }
                if (p<QSA_PARTES_MAX)
                    for (uint32_t j=threadIdx.x;j<dim;j+=blockDim.x)
                        *parcial_qsa_ptr(parciais,p,j)=pv_saida[j];
#else
                for (uint32_t j=threadIdx.x;j<dim;j+=blockDim.x) {
                    float v=0;
                    for (uint32_t k=0;k<64 && base+k<n;++k) {
                        int64_t id=reinterpret_cast<const int32_t*>(c.vinculos[a[2].buffer].endereco)[base+k];
                        int64_t pg=-1;
                        if (id>=0 && uint64_t(id)/pagina<tamanho(a[5]))
                            pg=reinterpret_cast<const int32_t*>(c.vinculos[a[5].buffer].endereco)[inicio(a[5])+uint64_t(id)/pagina];
                        if (pg>=0 && uint64_t(pg)<values.elementos/(pagina*hk*dim)) {
                            uint64_t fisico=uint64_t(pg)*pagina+uint64_t(id)%pagina;
                            v+=pesos[k]*carregar(values,(fisico*hk+kh)*dim+j);
                        }
                    }
                    if (p<QSA_PARTES_MAX) *parcial_qsa_ptr(parciais,p,j)=v;
                }
#endif
                __syncthreads();
                } // blocos BN online da mesma particao
            }
            if (!threadIdx.x) {
                float m=-INFINITY;
                for (uint32_t p=0;p<ativos;++p) m=fmaxf(m,max_part[p]);
                for (uint32_t p=0;p<64;++p) {
                    fator_part[p]=p<ativos ? qsa_exp2_original(max_part[p]-m):0;
                    somas[p]=den_part[p]*fator_part[p];
                }
                if (splits==32 || splits==16) {
                    // R31: ASM QP2 (32) / 5Y5 (16): a lane l tem o segmento
                    // proprio l%S; o 1o nivel XOR(S/2) vira v_fmac
                    // fma(e[proprio],s[proprio],round(e[par]*s[par])), e os
                    // niveis XOR seguintes sao ADD simetricos. A classe da lane
                    // (bit S/2) define qual denominador divide suas dimensoes.
                    // R38 (scratch): arvore estridada metade/2..1 em fluxo
                    // (antes y[16] privado indexado em laco).
                    for (uint32_t classe=0;classe<2;++classe)
                        den_classe[classe]=splits==32
                            ? qsa_den_classe<4>(den_part,fator_part,somas,classe)
                            : qsa_den_classe<3>(den_part,fator_part,somas,classe);
                }
                const uint32_t linhas_den=splits==64 ? 64:0;
                // Reducer16 termina em uma linha; perfil64 legado preservado.
                // R31: reducer Original64 (T6CO TILE32 / CZOE TILE64): o
                // primeiro passo DPP row_shr:8 vira v_fmac: a linha k+8 soma
                // fma(e[k+8],s[k+8],round(e[k]*s[k])); demais passos ADD.
                const bool den_fma64=splits==64;
                for (uint32_t r=0;r<linhas_den;r+=16)
                    for (uint32_t d=8;d;d>>=1)
                        for (uint32_t j=0;j<d;++j)
                            somas[r+j]=den_fma64 && d==8
                                ? __builtin_fmaf(den_part[r+j+8],fator_part[r+j+8],somas[r+j])
                                : somas[r+j]+somas[r+j+d];
                controle[1]=splits<=32 ? 0.0f :
                    (somas[0]+somas[16])+(somas[32]+somas[48]);
            }
            __syncthreads();
            for (uint32_t j=threadIdx.x;j<dim;j+=blockDim.x) {
                // Layout do reducer: quatro warps, partições r+4*i em cada um.
                float acc_part[4];
                for (uint32_t r=0;r<4;++r) {
                    if (splits==64 || splits==32 || splits==16) {
                        // R31: ASM reducer Original (64/32/16 segmentos) contrai
                        // mul+add em v_fmac: round(f[r+4]*x[r+4]), fma(f[r],x[r],.),
                        // fma(f[p],x[p],.) para p=r+8..S-4 (mascarados: fma(0,0,acc)).
                        volatile float primeiro=parcial_qsa(parciais,ativos,r+4,j)*fator_part[r+4];
                        float a=__builtin_fmaf(fator_part[r],parcial_qsa(parciais,ativos,r,j),primeiro);
                        for (uint32_t p=r+8;p<splits;p+=4)
                            a=__builtin_fmaf(fator_part[p],parcial_qsa(parciais,ativos,p,j),a);
                        acc_part[r]=a;
                        continue;
                    }
                    acc_part[r]=parcial_qsa(parciais,ativos,r,j)*fator_part[r];
                    for (uint32_t p=r+4;p<splits;p+=4) {
                        volatile float produto=parcial_qsa(parciais,ativos,p,j)*fator_part[p];
                        acc_part[r]+=produto;
                    }
                }
                float total=(acc_part[0]+acc_part[2])+(acc_part[1]+acc_part[3]);
                // Dimensao j pertence a lane j/4 do reducer Original.
                const float den=splits==64 ? controle[1] : den_classe[((j/4)&(splits/2)) ? 1:0];
                float valor=den>0 ? total/den:0;
                reinterpret_cast<uint16_t*>(c.vinculos[a[6].buffer].endereco)[j]=
                    uint16_t(__float_as_uint(arredondar_bf16(valor))>>16);
            }
            return;
        }
        float acc[4]={0,0,0,0};
        if (!threadIdx.x) { controle[0]=atom ? -1.0e20f:-INFINITY; controle[1]=0; }
        __syncthreads();
        for (uint32_t base=0;base<n;base+=128) {
            uint32_t count=n-base<128 ? n-base : 128;
            if (threadIdx.x<count) {
                int64_t id=atom ? reinterpret_cast<const int32_t*>(c.vinculos[a[2].buffer].endereco)[base+threadIdx.x]
                                : qsa_i64(c,a[2],base+threadIdx.x);
                int64_t pg=-1;
                if(id>=0 && uint64_t(id)/pagina<tamanho(a[5]))
                    pg=reinterpret_cast<const int32_t*>(c.vinculos[a[5].buffer].endereco)[inicio(a[5])+uint64_t(id)/pagina];
                bool valido=!atom || (pg>=0 && uint64_t(pg)<keys.elementos/(pagina*hk*dim));
                uint64_t fisico=atom ? (valido ? uint64_t(pg)*pagina+uint64_t(id)%pagina:0)
                                    : qsa_fisico(c,a[5],id,pagina);
                float dot=0;
                if(valido)for (uint32_t j=0;j<dim;++j) {
                    float q=ler_float(c,a[0],j);
                    if(atom) { volatile float qs=q*scale; q=arredondar_bf16(qs*1.4426950408889634f); }
                    dot+=q*carregar(keys,(fisico*hk+kh)*dim+j);
                }
                pesos[threadIdx.x]=valido ? (atom ? dot:dot/sqrtf(float(dim))):-INFINITY;
            }
            __syncthreads();
            if (!threadIdx.x) {
                float maximo=controle[0];
                for (uint32_t i=0;i<count;++i) maximo=fmaxf(maximo,pesos[i]);
                controle[2]=atom ? exp2f(controle[0]-maximo):expf(controle[0]-maximo);
                float soma=0;
                for (uint32_t i=0;i<count;++i) { pesos[i]=atom ? exp2f(pesos[i]-maximo):expf(pesos[i]-maximo); soma+=pesos[i]; }
                controle[1]=controle[1]*controle[2]+soma; controle[0]=maximo;
            }
            __syncthreads();
            for (uint32_t j=threadIdx.x;j<dim;j+=blockDim.x) {
                uint32_t slot=j/blockDim.x; acc[slot]*=controle[2];
                for (uint32_t i=0;i<count;++i) {
                    int64_t id=atom ? reinterpret_cast<const int32_t*>(c.vinculos[a[2].buffer].endereco)[base+i]
                                    : qsa_i64(c,a[2],base+i);
                    int64_t pg=-1;
                    if(id>=0 && uint64_t(id)/pagina<tamanho(a[5]))
                        pg=reinterpret_cast<const int32_t*>(c.vinculos[a[5].buffer].endereco)[inicio(a[5])+uint64_t(id)/pagina];
                    bool valido=!atom || (pg>=0 && uint64_t(pg)<values.elementos/(pagina*hk*dim));
                    if(valido) {
                        uint64_t fisico=atom ? uint64_t(pg)*pagina+uint64_t(id)%pagina:qsa_fisico(c,a[5],id,pagina);
                        acc[slot]+=(atom ? arredondar_bf16(pesos[i]):pesos[i])*carregar(values,(fisico*hk+kh)*dim+j);
                    }
                }
            }
            __syncthreads();
        }
        for (uint32_t j=threadIdx.x;j<dim;j+=blockDim.x) {
            if(atom) {
                float valor=controle[1]>0 ? acc[j/blockDim.x]/fmaxf(controle[1],1.0e-20f):0;
                reinterpret_cast<uint16_t*>(c.vinculos[a[6].buffer].endereco)[j]=
                    uint16_t(__float_as_uint(arredondar_bf16(valor))>>16);
            } else saida_float(c,a[6])[j]=(acc[j/blockDim.x]/controle[1])*sigmoid_triton(ler_float(c,a[1],j));
        }
    }
}
__device__ float qsa_gate_bf16(float x,float gate) {
    // gated.py:171 sigmoid_mul: tl.sigmoid(gate.to(f32)).to(bf16).to(f32), produto -> bf16.
    return arredondar_bf16(x*arredondar_bf16(sigmoid_triton(gate)));
}
} // namespace megakernel::operadores
