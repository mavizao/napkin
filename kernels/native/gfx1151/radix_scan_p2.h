// P2-DRAFT: escolha do byte do prefixo vencedor no radix-select do seletor QSA
// (qsa_selecionar_radix, native/operacoes_qsa.h) por varredura paralela da wave 0, em vez da thread 0 percorrer os
// 256 baldes em série (256 leituras de LDS dependentes por passada, 4 passadas por seleção).
//
// Serial (texto de antes): restante=rank; para b=255..0: se restante>hist[b] restante-=hist[b]; senão escolhe b,
// rank=restante e para. Ou seja, b* é o primeiro balde (de cima) com soma inclusiva dos baldes >= b* maior ou igual a
// rank, e rank' = rank - (soma dos baldes > b*); sem cruzamento (total < rank) nada muda.
// Paralelo: a lane l da wave 0 tem os baldes 255-4l .. 252-4l (ordem decrescente); soma s_l, varredura inclusiva das
// lanes (ordem de l) -> incl_l, excl_l = incl_l - s_l; só a lane com excl_l < rank <= incl_l cruza, e ela repete a
// regra serial nos seus 4 baldes a partir de restante = rank - excl_l. Inteiros sem perda (contagens <= grupos):
// mesma escolha e mesmo rank'. Funções puras host/device: tests/test_p2_draft.py compara com o laço serial.
#pragma once
#include <cstdint>
#include "alvo_gpu.h"  // constantes do alvo (chave/NaN do seletor)
#if defined(__HIPCC__) || defined(__HIP__)
#define MK_RADIX_HD __host__ __device__
#else
#define MK_RADIX_HD
#endif
namespace megakernel::radix_scan_p2 {
constexpr uint32_t BALDES_POR_LANE=4;
// Baldes da lane (ordem decrescente: h[i] = hist[255 - 4*lane - i]).
MK_RADIX_HD inline uint32_t balde(uint32_t lane,uint32_t i) { return 255u-BALDES_POR_LANE*lane-i; }
// Decisão da lane dados excl/incl da varredura: devolve true e (b, rank') se esta lane contém o cruzamento.
MK_RADIX_HD inline bool cruzar(const uint32_t (&h)[BALDES_POR_LANE],uint32_t lane,uint32_t excl,uint32_t incl,
                               uint32_t rank,uint32_t& b,uint32_t& novo_rank) {
    if(!(excl<rank && rank<=incl))return false;
    uint32_t restante=rank-excl;
    for(uint32_t i=0;i<BALDES_POR_LANE;++i) {
        if(restante>h[i])restante-=h[i];
        else { b=balde(lane,i);novo_rank=restante;return true; }
    }
    return false;  // inalcançável com incl >= rank
}

// P5-D: o mesmo radix-select do seletor QSA
// (qsa_selecionar_radix_reg + expansão de qsa_selecionar_p3, native/operacoes_qsa.h) com menos passadas e sem a
// disputa de atômicos no mesmo balde. O resultado é o MESMO conjunto de grupos (os n maiores pela ordem total estrita
// chave desc, g asc) escrito na MESMA ordem (g crescente) e expandido igual (ids[i*ratio+j] = g_i*ratio+j e a cauda
// grupos*ratio..total-1), logo ids finais idênticos byte a byte. Três mudanças, todas exatas:
//  1. Prefixo comum: os bits em que TODAS as chaves válidas coincidem (AND == OR) não são histogramados (no radix de
//     antes cada byte comum dava um balde só com todas as chaves: escolhia esse byte e o rank não mudava). Os
//     dígitos de 8 bits começam no primeiro bit que difere (o último pode ser mais curto). Qualquer partição MSD dos
//     bits dá o mesmo corte (n-ésima maior chave) e o mesmo rank entre os empates: é a ordem lexicográfica dos bits.
//     Nos scores reais (positivos, poucas oitavas) o 1o dígito cai em expoente+mantissa: os ~5000 atômicos se
//     espalham por ~100 baldes (antes: 2–3 baldes no byte alto, atômicos em série no mesmo endereço LDS).
//  2. Parada antecipada: se o balde escolhido tem exatamente rank' chaves (todas admitidas), o conjunto final é
//     {chave & máscara >= prefixo}: refinando, o radix de antes escolheria sempre o menor sub-balde com todas as
//     chaves (rank' = h[b_min]), terminando com corte = menor chave do balde e todos os empates admitidos.
//  3. Compactação: mantidas = (chave&msk) > pre, ou (chave&msk) == pre e empate < rank (empate = iguais antes de g na
//     ordem g, como antes; com cont == rank todos os iguais entram e a contagem de empates não roda). Destino = soma
//     prefixada das contagens por (bloco, wave) feita por wave (lane l = bloco l; readlane no laço) em vez da soma
//     sequencial lida da LDS; e a expansão grupo -> tokens é escrita direto no destino (o scratch ids[0..n) do radix
//     de antes é sobrescrito pela expansão de qualquer jeito: mesmos valores finais em todas as posições).
// Funções de decisão host/device: tests/test_p5_radix.py emula o algoritmo e compara com o radix de antes.
inline constexpr uint32_t P5_LDS_HIST=0,P5_LDS_RED=512,P5_LDS_DEC=520,P5_LDS_CNT=528;
// Palavras de LDS usadas (R <= 64 blocos: cnt[2R] + igual[2R]).
template<uint32_t R> inline constexpr uint32_t P5_LDS_PALAVRAS=P5_LDS_CNT+4*R;
// Dígito seguinte a partir de `pos` bits restantes (pos > 0): até 8 bits, [shift, pos).
MK_RADIX_HD inline void p5_digito(uint32_t pos,uint32_t& shift,uint32_t& largura) {
    shift=pos>8u ? pos-8u : 0u;largura=pos-shift;
}
// Bits ainda não decididos depois do prefixo comum (AND/OR de todas as chaves válidas); 0 = todas iguais.
MK_RADIX_HD inline uint32_t p5_posicao(uint32_t e,uint32_t ou) {
    const uint32_t d=e^ou;
    if(!d)return 0;
    uint32_t pos=32;
    while(!(d>>(pos-1)&1u))--pos;
    return pos;
}
MK_RADIX_HD inline uint32_t p5_mascara_acima(uint32_t pos) { return pos>=32u ? 0u : ~((1u<<pos)-1u); }
#if defined(__HIPCC__) || defined(__HIP__)
#if !defined(MK_P5_MARCA)
#define MK_P5_MARCA(i) do {} while (0)
#endif
#if !defined(MK_QSA_NAN_RECUSA)
// Seletor QSA: NaN recusa o radix (caminho legado) no gfx942; no gfx950 a chave do FlyDSL `_f32_to_ord` põe todo NaN
// em 0xFFFFFFFF (acima de +inf, empate pelo menor índice), então o radix o seleciona como o Original (D-R32-1).
#define MK_QSA_NAN_RECUSA(v) ((__float_as_uint(v)&0x7fffffffu)>0x7f800000u)
#endif
// Chave ordenável do score (texto de qsa_chave_escore, native/operacoes_qsa.h; o teste confere o texto).
__device__ inline uint32_t p5_chave(float valor) {
    uint32_t bits=__float_as_uint(valor);
    if ((bits&0x7fffffffu)==0) bits=0;
    return (bits&0x80000000u) ? ~bits : (bits^0x80000000u);
}
// Seleção + expansão. pf: scores F32 da linha (grupos válidos); ids: saída int64 (n*ratio + total - grupos*ratio
// posições, como a expansão de qsa_selecionar_p3); lds: >= P5_LDS_PALAVRAS<R> palavras. Mesmas recusas do radix-reg
// (false sem escrever ids: forma fora do CTA128/R, n fora de [1, grupos]; NaN em algum score).
template<uint32_t R>
__device__ __attribute__((noinline)) bool selecionar_expandir_p5(const float* pf,int64_t* ids,uint32_t grupos,
        uint32_t n,uint32_t ratio,uint32_t total,uint32_t* lds) {
#if defined(__HIP_DEVICE_COMPILE__)
    static_assert(R<=64,"one block per lane in the prefix sum");
    if (blockDim.x!=128 || blockDim.y!=1 || blockDim.z!=1 || !n || n>grupos || grupos>128*R || !ratio) return false;
    uint32_t* hist=lds+P5_LDS_HIST;   // [2][256], alternados por passada
    uint32_t* red=lds+P5_LDS_RED;     // [wave][and, or, nan]
    uint32_t* dec=lds+P5_LDS_DEC;     // balde, rank', contagem do balde
    uint32_t* cnt=lds+P5_LDS_CNT;     // [2R] mantidas por (bloco, wave)
    uint32_t* igual=lds+P5_LDS_CNT+2*R;  // [2R] empates por (bloco, wave)
    const uint32_t tid=threadIdx.x,lane=tid%64,wave=tid/64,blocos=(grupos+127)/128;
    for (uint32_t i=tid;i<512;i+=128) hist[i]=0;
    float valor[R];
#pragma unroll
    for (uint32_t r=0;r<R;++r) {
        const uint32_t g=tid+128*r;
        valor[r]=0.0f;
        if (g<grupos) valor[r]=pf[g];
    }
    uint32_t chave[R],e=~0u,ou=0,nan=0;
#pragma unroll
    for (uint32_t r=0;r<R;++r) {
        const uint32_t g=tid+128*r;
        chave[r]=0;
        if (g<grupos) {
            nan|=MK_QSA_NAN_RECUSA(valor[r]);
            chave[r]=p5_chave(valor[r]);
            e&=chave[r];ou|=chave[r];
        }
    }
#pragma unroll
    for (uint32_t d=32;d;d>>=1) { e&=__shfl_xor(e,d,64);ou|=__shfl_xor(ou,d,64);nan|=__shfl_xor(nan,d,64); }
    if (!lane) { red[4*wave]=e;red[4*wave+1]=ou;red[4*wave+2]=nan; }
    __syncthreads();
    e=red[0]&red[4];ou=red[1]|red[5];
    if (red[2]|red[6]) { __syncthreads();return false; }  // uniforme, ids intactos
    MK_P5_MARCA(0);
    uint32_t pos=p5_posicao(e,ou),msk=p5_mascara_acima(pos),pre=e&msk,rank=n,cont=grupos;
    for (uint32_t passada=0;pos && cont!=rank;++passada) {
        uint32_t shift,largura;
        p5_digito(pos,shift,largura);
        uint32_t* h=hist+256*(passada&1u);
        const uint32_t dmask=(1u<<largura)-1u;
#pragma unroll
        for (uint32_t r=0;r<R;++r) {
            const uint32_t g=tid+128*r;
            if (g<grupos && (chave[r]&msk)==pre) atomicAdd(&h[(chave[r]>>shift)&dmask],1u);
        }
        __syncthreads();
        if (wave==0) {
            uint32_t hh[BALDES_POR_LANE],soma=0;
#pragma unroll
            for (uint32_t i=0;i<BALDES_POR_LANE;++i) { hh[i]=h[balde(lane,i)];soma+=hh[i]; }
            uint32_t incl=soma;
#pragma unroll
            for (uint32_t d=1;d<64;d*=2) { const uint32_t v=__shfl_up(incl,d,64);if (lane>=d) incl+=v; }
            uint32_t b=0,novo=0;
            if (cruzar(hh,lane,incl-soma,incl,rank,b,novo)) {
                dec[0]=b;dec[1]=novo;
                uint32_t hb=0;
#pragma unroll
                for (uint32_t i=0;i<BALDES_POR_LANE;++i) if (balde(lane,i)==b) hb=hh[i];
                dec[2]=hb;
            }
        } else {
            // o outro histograma (da passada anterior, já lido) fica zerado para a próxima
            uint32_t* o=hist+256*((passada+1)&1u);
            for (uint32_t i=lane;i<256;i+=64) o[i]=0;
        }
        __syncthreads();
        pre|=dec[0]<<shift;msk|=dmask<<shift;rank=dec[1];cont=dec[2];pos=shift;
    }
    MK_P5_MARCA(1);
    // Mantidas: acima do prefixo; no prefixo, todas (cont == rank) ou as `rank` primeiras na ordem de g.
    const uint64_t anteriores=lane ? ((uint64_t(1)<<lane)-1):0;
    uint64_t manter_bits=0;
    if (cont==rank) {
#pragma unroll
        for (uint32_t r=0;r<R;++r) {
            const uint32_t g=tid+128*r;
            manter_bits|=uint64_t(g<grupos && (chave[r]&msk)>=pre)<<r;
        }
    } else {
        // msk == ~0 aqui (pos chegou a 0): empates = chave == corte, admitidos os `rank` primeiros por g.
#pragma unroll
        for (uint32_t r=0;r<R;++r) {
            const uint32_t g=tid+128*r;
            const uint64_t v=__ballot(g<grupos && chave[r]==pre);
            if (!lane && r<blocos) igual[2*r+wave]=uint32_t(__builtin_popcountll(v));
        }
        __syncthreads();
        uint32_t empates=0;
#pragma unroll
        for (uint32_t r=0;r<R;++r) {
            const uint32_t g=tid+128*r;
            const bool eq=g<grupos && chave[r]==pre;
            const uint64_t v=__ballot(eq);
            const uint32_t i0=r<blocos ? igual[2*r]:0u,i1=r<blocos ? igual[2*r+1]:0u;
            const uint32_t empate=empates+(wave ? i0:0u)+uint32_t(__builtin_popcountll(v&anteriores));
            manter_bits|=uint64_t(g<grupos && (chave[r]>pre || (eq && empate<rank)))<<r;
            empates+=i0+i1;
        }
    }
#pragma unroll
    for (uint32_t r=0;r<R;++r) {
        const uint64_t vm=__ballot((manter_bits>>r)&1u);
        if (!lane && r<blocos) cnt[2*r+wave]=uint32_t(__builtin_popcountll(vm));
    }
    __syncthreads();
    MK_P5_MARCA(2);
    // Soma prefixada exclusiva na ordem (bloco, wave), por wave (as duas calculam igual): lane l = bloco l.
    const uint32_t c0=lane<blocos ? cnt[2*lane]:0u,c1=lane<blocos ? cnt[2*lane+1]:0u,s=c0+c1;
    uint32_t incl=s;
#pragma unroll
    for (uint32_t d=1;d<64;d*=2) { const uint32_t v=__shfl_up(incl,d,64);if (lane>=d) incl+=v; }
    const uint32_t meu=incl-s+(wave ? c0:0u);
#pragma unroll
    for (uint32_t r=0;r<R;++r) {
        const bool manter=(manter_bits>>r)&1u;  // g >= grupos nunca é mantido
        const uint64_t vm=__ballot(manter);
        const uint32_t destino=uint32_t(__builtin_amdgcn_readlane(int(meu),int(r)))+
            uint32_t(__builtin_popcountll(vm&anteriores));
        if (manter) {
            const int64_t base=int64_t(tid+128*r)*ratio;
            int64_t* o=ids+uint64_t(destino)*ratio;
            for (uint32_t j=0;j<ratio;++j) o[j]=base+j;
        }
    }
    for (uint32_t i=grupos*ratio+tid;i<total;i+=128) ids[uint64_t(n)*ratio+i-grupos*ratio]=i;
    MK_P5_MARCA(3);
    return true;
#else
    (void)pf;(void)ids;(void)grupos;(void)n;(void)ratio;(void)total;(void)lds;
    return false;
#endif
}
#endif
#include "seletor_largo.h"  // ALARGA-SEL: a mesma seleção P5 repartida em faixas estáticas de saída
}  // namespace megakernel::radix_scan_p2
