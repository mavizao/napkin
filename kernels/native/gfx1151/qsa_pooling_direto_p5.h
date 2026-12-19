// TAREFAS-LARGAS / POOLING-DIRETO: o pooling ratio4 de uma linha
// (CORPO 26, QSA_POOLING_PREPARADO) sem a ConfigRuntime local nem o despacho genérico de executar().
//
// Medição (R201, B1): o pooling custa 41 µs × 12 no CP (p50 24, p90 55 µs por tarefa) para 4 tokens × 128 dimensões.
// O caminho de referência é fusao_operacao(e,linha) = qsa_operacao_corpo<true> (thread 0 monta vínculos/acessos/
// parâmetros em LDS com as cargas requests/positions/slots/tabela em série, barreira) + executar(QSA_COMPRIMIR flag
// 0x51435016: páginas físicas e raws dependentes). Aqui as mesmas leituras saem juntas em todas as lanes.
//
// Mesmo resultado observável (D-R32-1), expressão por expressão do caminho de referência:
//  - linha >= rows: nada (nem status);
//  - req = requests[linha] (I32/I64 por request_dtype); pos/slot = positions/slots[linha] (I64), lidos sempre;
//    ativo = req em [0,table_rows) e pos >= 3 e slot >= 0;
//  - aux[linha*3+j], j<3: com e.y, y[fisica(pos-3)*pos_page_stride + (pos-3)%page*pos_token_stride +
//    j*pos_axis_stride] se ativo e a física válida (< pages), senão 0; sem e.y, ativo ? pos-3+pos_offset : 0;
//  - status[linha] = ativo ? 0 : 1;
//  - inativa: out[linha*dim + j] = 0 (BF16) e nenhum outro store;
//  - ativa: para cada j < dim, os tokens pos-3..pos (ratio 4, na ordem k), física = tabela[req][token/page] se
//    token >= 0 e token/page < table_cols, valor = raw[(fisica*page + token%page)*dim + j] se 0 <= fisica < pages;
//    o gfx950 soma também o +0 das cargas mascaradas e usa v_cvt_pk_bf16_f32 para BF16 RNE(soma*0,25).
//    gfx942 mantém a expressão original deste corpo (só tokens válidos, arredondar_bf16(soma/4)).
// @package megakernel.native.gfx1151
// @llmdoc PORTE-395: cabeçalho do alvo gfx1151; a descrição e as responsabilidades estão no comentário de abertura acima.
#pragma once
namespace megakernel::qsa_composto {
__device__ __attribute__((noinline)) void pooling_direto_p5(const atom::EntradaQSAOperacao& e,uint32_t bloco) {
    const uint64_t row=bloco;
    if(row>=e.rows)return;
    constexpr uint32_t RATIO=4;
    // Cargas independentes (mesmos endereços em todas as lanes): requests, positions, slots.
    const int64_t req=e.request_dtype ? reinterpret_cast<const int64_t*>(e.requests)[row]
                                      : int64_t(reinterpret_cast<const int32_t*>(e.requests)[row]);
    const int64_t pos=reinterpret_cast<const int64_t*>(e.positions)[row];
    const int64_t slot=reinterpret_cast<const int64_t*>(e.slots)[row];
    const bool ativo=req>=0 && uint64_t(req)<e.table_rows && pos>=3 && slot>=0;
    const uint64_t paginas=e.pages,pagina=e.page,dim=e.dim;
    // Páginas físicas dos RATIO tokens (k=0 é também o "first" dos eixos), todas em voo.
    int64_t fisica[RATIO];
    const int32_t* tabela=reinterpret_cast<const int32_t*>(e.table)+(ativo ? uint64_t(req)*e.table_stride : 0);
#pragma unroll
    for(uint32_t k=0;k<RATIO;++k) {
        const int64_t token=pos+1-int64_t(RATIO)+int64_t(k);
        fisica[k]=-1;
        if(ativo && token>=0 && uint64_t(token)/pagina<e.table_cols)fisica[k]=int64_t(tabela[uint64_t(token)/pagina]);
    }
    if(threadIdx.x<3) {
        const uint32_t j=threadIdx.x;const int64_t first=pos-3;
        int64_t value=0;
        if(e.y) {
            if(ativo && fisica[0]>=0 && uint64_t(fisica[0])<paginas)
                value=reinterpret_cast<const int64_t*>(e.y)[uint64_t(fisica[0])*e.pos_page_stride+
                    uint64_t(first)%pagina*e.pos_token_stride+j*e.pos_axis_stride];
        } else if(ativo)value=first+int64_t(e.pos_offset);
        reinterpret_cast<int64_t*>(e.aux)[row*3+j]=value;
    }
    if(!threadIdx.x)reinterpret_cast<int32_t*>(e.status)[row]=ativo ? 0:1;
    auto* destino=reinterpret_cast<uint16_t*>(e.out)+row*dim;
    if(!ativo) {
        for(uint64_t j=threadIdx.x;j<dim;j+=blockDim.x)destino[j]=0;
        return;
    }
    const auto* raw=reinterpret_cast<const uint16_t*>(e.x);
    for(uint64_t j=threadIdx.x;j<dim;j+=blockDim.x) {
        float v[RATIO];
#pragma unroll
        for(uint32_t k=0;k<RATIO;++k) {
            const int64_t token=pos+1-int64_t(RATIO)+int64_t(k);
            v[k]=fisica[k]>=0 && uint64_t(fisica[k])<paginas
                ? __uint_as_float(uint32_t(raw[(uint64_t(fisica[k])*pagina+uint64_t(token)%pagina)*dim+j])<<16) : 0.0f;
        }
        float soma=0;
#pragma unroll
        for(uint32_t k=0;k<RATIO;++k)
            if(fisica[k]>=0 && uint64_t(fisica[k])<paginas)soma+=v[k];
        destino[j]=uint16_t(__float_as_uint(operadores::arredondar_bf16(soma/RATIO))>>16);
    }
}
}  // namespace megakernel::qsa_composto
