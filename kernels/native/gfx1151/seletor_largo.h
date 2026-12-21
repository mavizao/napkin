// ALARGA-SEL: o seletor QSA de uma linha repartido em P partes (tarefas
// CORPO 27 irmãs, uma CTA cada). Cada parte refaz a mesma seleção radix P5 da linha inteira (mesmas chaves, mesmo
// prefixo, mesmas passadas, mesmas decisões: tudo é função só dos scores, então as P partes chegam às mesmas
// mantidas e aos mesmos destinos) e grava SÓ a sua faixa estática de posições [p0, p1) de ids (int64) e de out
// (int32): expansão grupo -> tokens, cauda grupos*ratio..total-1 e o -1 de [selecionados, largura) (este no caller).
// A faixa é estática (declarada no plano, writer único por faixa), em múltiplos de ratio: um grupo mantido nunca
// fica dividido entre partes. Os valores de cada posição são os do texto P5 + cópia final do caller (out[i] =
// int32(ids[i]) para i < selecionados; -1 depois), logo bits idênticos. O ganho é repartir a emissão (o laço por
// bloco com ballot/readlane e os stores) e a cópia para o int32, sem nenhuma sincronização entre CTAs.
// Incluído por radix_scan_p2.h dentro de megakernel::radix_scan_p2 (usa p5_* e BALDES_POR_LANE).
#pragma once
#if defined(__HIPCC__) || defined(__HIP__)
// Faixa estática da parte `parte` de `partes`: unidades de ratio posições, [u0, u1) de ceil(largura/ratio).
MK_RADIX_HD inline void alarga_sel_faixa(uint32_t largura,uint32_t ratio,uint32_t parte,uint32_t partes,
                                          uint32_t& p0,uint32_t& p1) {
    const uint32_t u=(largura+ratio-1)/ratio;
    const uint32_t u0=uint32_t(uint64_t(u)*parte/partes),u1=uint32_t(uint64_t(u)*(parte+1)/partes);
    p0=u0*ratio;p1=u1*ratio<largura ? u1*ratio : largura;
}
// Cauda da faixa: a posição n*ratio + (i - grupos*ratio) recebe i, para i em [grupos*ratio, total) (texto de
// selecionar_expandir_p5 e da expansão de executar_qsa), só nas posições de [p0, p1).
__device__ inline void alarga_sel_cauda(int64_t* ids,int32_t* out,uint32_t grupos,uint32_t n,uint32_t ratio,
                                        uint32_t total,uint32_t p0,uint32_t p1) {
    const uint32_t c_ini=n*ratio,c_fim=n*ratio+(total-grupos*ratio);
    for (uint32_t q=(p0>c_ini ? p0:c_ini)+threadIdx.x;q<(p1<c_fim ? p1:c_fim);q+=blockDim.x) {
        const uint32_t i=q-n*ratio+grupos*ratio;
        ids[q]=i;
        if (out) out[q]=int32_t(i);
    }
}
// Expansão grupo -> tokens a partir dos n grupos já escolhidos, na ordem final, em scratch[0..n) (o ids[0..n) das
// seleções de antes: radix legado ou laço serial de executar_qsa), só nas posições de [p0, p1): ids[i*ratio+j] =
// scratch[i]*ratio+j, mais a cauda. Todos os grupos são lidos antes da barreira; scratch pode ficar dentro da faixa
// (é sobrescrito depois). n <= 8*128 (o mesmo limite da expansão paralela de executar_qsa).
__device__ inline void alarga_sel_expandir_grupos(const int64_t* scratch,int64_t* ids,int32_t* out,uint32_t grupos,
        uint32_t n,uint32_t ratio,uint32_t total,uint32_t p0,uint32_t p1) {
    int64_t grupo[8];
#pragma unroll
    for (uint32_t k=0;k<8;++k) {
        const uint32_t i=threadIdx.x+128*k;
        grupo[k]=i<n ? scratch[i] : 0;
    }
    __syncthreads();
    const uint32_t u0=p0/ratio,u1=(p1+ratio-1)/ratio;
#pragma unroll
    for (uint32_t k=0;k<8;++k) {
        const uint32_t i=threadIdx.x+128*k;
        if (i<n && i>=u0 && i<u1) for (uint32_t j=0;j<ratio;++j) {
            ids[uint64_t(i)*ratio+j]=grupo[k]*ratio+j;
            if (out) out[uint64_t(i)*ratio+j]=int32_t(grupo[k]*ratio+j);
        }
    }
    alarga_sel_cauda(ids,out,grupos,n,ratio,total,p0,p1);
}
// Mesma seleção de selecionar_expandir_p5 (texto repetido até a contagem por (bloco, wave)); a emissão só toca
// [p0, p1). Mesmas recusas (false sem escrever nada). out pode ser nullptr (só ids).
// ESP-QSA2 bit 32 (MK_QSA_SPLIT_DIRETO&32, gfx950 e gfx942 desde o L7): emissão grupo -> ids/out com ratio 4 em stores
// de 16 B (mesmos valores e endereços; bases desalinhadas ou outro ratio seguem o laço de antes).
#define SEL_EMISSAO_VET 1
// SEL-ENXUTO (gfx942, E2-SELETOR): a mesma seleção e a mesma emissão com menos instruções por bloco. Medido no ATT da
// ocupação (t2c0p): cada acesso à área FOLHA por ponteiro genérico refazia a busca do endereço da área (s_load da tabela
// de LDS do módulo, a área chega como constante propagada) e o teste de nulo da conversão genérico -> LDS, dentro dos
// laços de 40 blocos (zerar o histograma, passadas, contagens), e cada carga/chave de bloco tinha desvio próprio. Três
// mudanças, só de texto de máquina:
//  1. as palavras da área por ponteiro do espaço 3 (LDS) a partir de uma base opaca convertida uma vez na entrada;
//  2. as contagens por (bloco, wave) de `igual` e `cnt` ficam em registrador (a lane r guarda a do bloco r, R <= 64) e
//     cada lane grava a sua uma vez, no lugar do store condicional da lane 0 por bloco;
//  3. cargas dos scores e chaves sem desvio por bloco (ver no corpo).
// Mesmos endereços e valores em hist/red/dec/cnt/igual, mesmas decisões, mesma emissão: bits iguais (D-R32-1).
#define SEL_ENXUTO 1
typedef __attribute__((address_space(3))) uint32_t SelPalavra;
// Base da área FOLHA do seletor como ponteiro de palavras da LDS (gfx942: conversão única, base opaca em SGPR).
__device__ __forceinline__ SelPalavra* sel_area(uint32_t* lds) {
    // A área é a mesma em todas as lanes: readfirstlane leva a base a SGPR (o ponteiro chega em VGPR pela ABI).
    uint32_t base=uint32_t(__builtin_amdgcn_readfirstlane(int(uint32_t(uintptr_t((SelPalavra*)lds)))));
    asm volatile("" : "+s"(base));
    return (SelPalavra*)uintptr_t(base);
}
template<uint32_t R>
__device__ __attribute__((noinline)) bool selecionar_expandir_fatia(const float* pf,int64_t* ids,int32_t* out,
        uint32_t grupos,uint32_t n,uint32_t ratio,uint32_t total,uint32_t p0,uint32_t p1,uint32_t* lds) {
#if defined(__HIP_DEVICE_COMPILE__)
    static_assert(R<=64,"one block per lane in the prefix sum");
    if (blockDim.x!=128 || blockDim.y!=1 || blockDim.z!=1 || !n || n>grupos || grupos>128*R || !ratio) return false;
    SelPalavra* const area=sel_area(lds);
    SelPalavra* hist=area+P5_LDS_HIST;
    SelPalavra* red=area+P5_LDS_RED;
    SelPalavra* dec=area+P5_LDS_DEC;
    SelPalavra* cnt=area+P5_LDS_CNT;
    SelPalavra* igual=area+P5_LDS_CNT+2*R;
    const uint32_t tid=threadIdx.x,lane=tid%64,wave=tid/64,blocos=(grupos+127)/128;
    for (uint32_t i=tid;i<512;i+=128) hist[i]=0;
    float valor[R];
    uint32_t chave[R],e=~0u,ou=0,nan=0;
    // 3. cargas e chaves sem desvio por bloco: o índice do grupo fora da linha é limitado a grupos-1 (carga dentro da
    //    linha, grupos >= n >= 1) e o valor/chave dele anulados por seleção; nos grupos válidos, mesmos valor[r],
    //    chave[r], E/OU e NaN.
#pragma unroll
    for (uint32_t r=0;r<R;++r) {
        const uint32_t g=tid+128*r;
        const float v=pf[g<grupos ? g:grupos-1];
        valor[r]=g<grupos ? v:0.0f;
    }
#pragma unroll
    for (uint32_t r=0;r<R;++r) {
        const bool ok=tid+128*r<grupos;
        const uint32_t k=p5_chave(valor[r]);
        chave[r]=ok ? k:0u;
        nan|=uint32_t(ok && MK_QSA_NAN_RECUSA(valor[r]));
        e&=ok ? k:~0u;ou|=ok ? k:0u;
    }
#pragma unroll
    for (uint32_t d=32;d;d>>=1) { e&=__shfl_xor(e,d,64);ou|=__shfl_xor(ou,d,64);nan|=__shfl_xor(nan,d,64); }
    if (!lane) { red[4*wave]=e;red[4*wave+1]=ou;red[4*wave+2]=nan; }
    __syncthreads();
    e=red[0]&red[4];ou=red[1]|red[5];
    if (red[2]|red[6]) { __syncthreads();return false; }
    MK_P5_MARCA(0);
    uint32_t pos=p5_posicao(e,ou),msk=p5_mascara_acima(pos),pre=e&msk,rank=n,cont=grupos;
    for (uint32_t passada=0;pos && cont!=rank;++passada) {
        uint32_t shift,largura;
        p5_digito(pos,shift,largura);
        SelPalavra* h=hist+256*(passada&1u);
        const uint32_t dmask=(1u<<largura)-1u;
#pragma unroll
        for (uint32_t r=0;r<R;++r) {
            const uint32_t g=tid+128*r;
            if (g<grupos && (chave[r]&msk)==pre)
                __hip_atomic_fetch_add(&h[(chave[r]>>shift)&dmask],1u,__ATOMIC_RELAXED,__HIP_MEMORY_SCOPE_AGENT);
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
            SelPalavra* o=hist+256*((passada+1)&1u);
            for (uint32_t i=lane;i<256;i+=64) o[i]=0;
        }
        __syncthreads();
        pre|=dec[0]<<shift;msk|=dmask<<shift;rank=dec[1];cont=dec[2];pos=shift;
    }
    MK_P5_MARCA(1);
    const uint64_t anteriores=lane ? ((uint64_t(1)<<lane)-1):0;
    uint64_t manter_bits=0;
    if (cont==rank) {
#pragma unroll
        for (uint32_t r=0;r<R;++r) {
            const uint32_t g=tid+128*r;
            manter_bits|=uint64_t(g<grupos && (chave[r]&msk)>=pre)<<r;
        }
    } else {
        uint32_t meu_igual=0;  // lane r: empates do bloco r nesta wave
#pragma unroll
        for (uint32_t r=0;r<R;++r) {
            const uint32_t g=tid+128*r;
            const uint64_t v=__ballot(g<grupos && chave[r]==pre);
            if (lane==r) meu_igual=uint32_t(__builtin_popcountll(v));
        }
        if (lane<blocos) igual[2*lane+wave]=meu_igual;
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
    uint32_t meu_cnt=0;  // lane r: mantidas do bloco r nesta wave
#pragma unroll
    for (uint32_t r=0;r<R;++r) {
        const uint64_t vm=__ballot((manter_bits>>r)&1u);
        if (lane==r) meu_cnt=uint32_t(__builtin_popcountll(vm));
    }
    if (lane<blocos) cnt[2*lane+wave]=meu_cnt;
    __syncthreads();
    MK_P5_MARCA(2);
    const uint32_t c0=lane<blocos ? cnt[2*lane]:0u,c1=lane<blocos ? cnt[2*lane+1]:0u,s=c0+c1;
    uint32_t incl=s;
#pragma unroll
    for (uint32_t d=1;d<64;d*=2) { const uint32_t v=__shfl_up(incl,d,64);if (lane>=d) incl+=v; }
    const uint32_t meu=incl-s+(wave ? c0:0u);
    // Faixa da parte em destinos (grupos mantidos): [u0, u1). Blocos cujos destinos [incl-s, incl) a tocam; as
    // duas waves calculam a mesma máscara (mesmos cnt). Laço só nesses blocos (r uniforme: readlane em SGPR).
    const uint32_t u0=p0/ratio,u1=(p1+ratio-1)/ratio;
    const uint64_t tocam=__ballot(lane<blocos && s && incl>u0 && incl-s<u1);
    const bool vet=ratio==4 && !(reinterpret_cast<uintptr_t>(ids)&15u) && !(reinterpret_cast<uintptr_t>(out)&15u);
    if (tocam) {
        const uint32_t r0=uint32_t(__builtin_ctzll(tocam)),r1=63u-uint32_t(__builtin_clzll(tocam));
        for (uint32_t r=r0;r<=r1;++r) {
            const bool manter=(manter_bits>>r)&1u;
            const uint64_t vm=__ballot(manter);
            const uint32_t destino=uint32_t(__builtin_amdgcn_readlane(int(meu),int(r)))+
                uint32_t(__builtin_popcountll(vm&anteriores));
            if (manter && destino>=u0 && destino<u1) {
                const int64_t base=int64_t(tid+128*r)*ratio;
                int64_t* o=ids+uint64_t(destino)*ratio;
                if (vet) {  // ESP-QSA2 bit 32: ratio 4 e bases alinhadas a 16 B: os mesmos 4+4 valores em stores de 16 B
                    typedef int64_t SelI64x2 __attribute__((ext_vector_type(2)));
                    typedef int32_t SelI32x4 __attribute__((ext_vector_type(4)));
                    reinterpret_cast<SelI64x2*>(o)[0]=SelI64x2{base,base+1};
                    reinterpret_cast<SelI64x2*>(o)[1]=SelI64x2{base+2,base+3};
                    if (out) *reinterpret_cast<SelI32x4*>(out+uint64_t(destino)*4)=
                        SelI32x4{int32_t(base),int32_t(base+1),int32_t(base+2),int32_t(base+3)};
                } else {
                for (uint32_t j=0;j<ratio;++j) o[j]=base+j;
                if (out) {
                    int32_t* o32=out+uint64_t(destino)*ratio;
                    for (uint32_t j=0;j<ratio;++j) o32[j]=int32_t(base+j);
                }
                }
            }
        }
    }
    alarga_sel_cauda(ids,out,grupos,n,ratio,total,p0,p1);
    MK_P5_MARCA(3);
    return true;
#else
    (void)pf;(void)ids;(void)out;(void)grupos;(void)n;(void)ratio;(void)total;(void)p0;(void)p1;(void)lds;
    return false;
#endif
}
#endif
