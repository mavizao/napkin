// Ponte de metadata ATOM; nenhuma matemática do modelo ou política MTP.
// @package megakernel.native.gfx1151
// @llmdoc PORTE-395: cabeçalho do alvo gfx1151; a descrição e as responsabilidades estão no comentário de abertura acima.
#pragma once
#include <cstdint>
#include <cstddef>
#if defined(__HIPCC__)
#include <hip/hip_runtime.h>
#define ATOM_HD __host__ __device__
#else
#define ATOM_HD
#endif
namespace megakernel::atom {
// BF16 e PTPC são contratos distintos. Escalas blockscale não são admitidas.
struct EntradaQSAProjecao {
    uint64_t x,w,scale_a,scale_w,out,status,rows,n,k,x_stride,shuffled,policy;
};
static_assert(sizeof(EntradaQSAProjecao)==96);
ATOM_HD inline bool qsa_projecao_configuracao_valida(const EntradaQSAProjecao& e) {
    return e.x && e.w && e.out && e.status && e.rows>0 && e.rows<=131072 &&
        ((e.n==640 && e.k==2560) || (e.n==13312 && e.k==2560) ||
         (e.n==2560 && e.k==6144)) && e.x_stride==e.k && e.shuffled<=1 &&
        ((e.policy==0 && !e.shuffled && !e.scale_a && !e.scale_w) ||
         (e.policy==2 && e.scale_a && e.scale_w));
}
// Composição r5: somente metadata. Operações reutilizam o dispatcher nativo.
struct EntradaQSAOperacao {
    uint64_t operacao,x,y,w,out,aux,table,requests,positions,slots,status;
    uint64_t rows,pages,page,heads,kv_heads,dim,width,table_rows,table_cols;
    uint64_t x_stride,x_head_stride,y_stride,y_head_stride,indices_stride,table_stride;
    uint64_t pos_page_stride,pos_token_stride,pos_axis_stride;
    union { uint64_t pos_offset; uint64_t qsa_block_n; }; // op3 somente

    uint64_t weight_dtype,request_dtype,epsilon_bits,scale_bits;
    union { uint64_t gate_width; uint64_t qsa_kv_splits; }; // op3 somente
    uint64_t gemma;
};
static_assert(sizeof(EntradaQSAOperacao)==288);
static_assert(offsetof(EntradaQSAOperacao,qsa_block_n)==232);
static_assert(offsetof(EntradaQSAOperacao,qsa_kv_splits)==272);
// BINDER-ROCM101: teto de paginas dos pools QSA (k/v/raw/comprimido) dos validadores. O pool do campeao rocm101 na
// util 0.95 tem 170 758 paginas (> 131 072, o teto anterior). Com P < 2^18: P*16*2*256 < 2^31 (o maior deslocamento
// em elementos de k/v cabe ate em int32) e o maior indice de linha convertido para int32 nos corpos de atencao
// (pagina_fisica*16*2+cabeca, qsa_atencao_split/operacoes_qsa) fica < 2^23. Enderecos seguem em uint64 com as mesmas
// conferencias de estouro abaixo; linhas e colunas mantem os limites de antes.
constexpr uint64_t QSA_PAGINAS_MAXIMO=(uint64_t(1)<<18)-1;
ATOM_HD inline bool qsa_operacao_configuracao_valida(const EntradaQSAOperacao& e) {
    if(e.operacao<1 || e.operacao>7 || !e.x || !e.out || !e.status ||
       !e.rows || e.rows>131072 || !e.heads || e.heads>128 || !e.dim || e.dim>6144 ||
       (e.operacao!=6 && e.x_stride<e.heads*e.dim) || !e.x_stride || e.x_stride>UINT32_MAX || (e.operacao!=6 && e.x_head_stride<e.dim) ||
       e.x_head_stride>UINT32_MAX || e.request_dtype>1 || e.gemma>1)return false;
    // Opcode nominal separado: somente Indexer HIP Gemma BF16 com cast OPUS rm2.
    // O caller deve admitir o módulo Original carregado; a macro apenas fecha o Core.
    if(e.operacao==7) {
        return e.w && e.heads==1 && e.dim==128 && e.weight_dtype==0 &&
            e.gemma==1 && e.epsilon_bits==0x358637bdu;
    }
    if(e.operacao==2)return e.w && (e.dim==128 || e.dim==256) && e.weight_dtype<=1;
    if(e.operacao==4)return e.y && e.heads==1 && (e.gate_width==1 || e.gate_width==e.dim)
        && e.y_stride>=e.gate_width && e.y_stride<=UINT32_MAX;
    if(!e.pages || e.pages>QSA_PAGINAS_MAXIMO || !e.page || e.page>4096)return false;
    if(e.operacao==5 || e.operacao==6)return e.slots &&
        (e.operacao==6 ? e.heads==1 && e.dim==3 :
          // A publicação copia heads*dim contíguos em cada linha de K/V.
          e.y && e.w && e.heads==2 && e.dim==256 &&
          e.x_head_stride==e.dim && e.y_head_stride==e.dim &&
          e.y_stride>=512 && e.y_stride<=UINT32_MAX);
    if(!e.table || !e.requests || !e.table_rows || e.table_rows>8 || !e.table_cols || e.table_cols>131072 ||
       e.table_stride<e.table_cols || e.table_stride>UINT32_MAX)return false;
    if(e.operacao==1)return e.positions && e.slots && e.aux && e.heads==1 && e.dim==128;
    if(e.operacao==3) {
        const bool presentes=e.qsa_kv_splits || e.qsa_block_n;
        if(e.width==2051 && e.page==16 && e.scale_bits==0x3d800000u) {
            const bool familia=(e.qsa_kv_splits==64 && (e.qsa_block_n==32 || e.qsa_block_n==64)) ||
                ((e.qsa_kv_splits==16 || e.qsa_kv_splits==32) && e.qsa_block_n==32);
            if(!familia)return false;
        } else if(presentes)return false; // n diferente conserva o ramo anterior sem configuração.
    }
    return e.operacao==3 && e.y && e.w && e.aux && e.kv_heads==2 && e.heads==24 &&
        e.dim==256 && e.width<=2051 && e.indices_stride>=e.width && e.indices_stride<=UINT32_MAX;
}
// ABI200 opt-in. Posições e tabelas permanecem GPU; strides em elementos.
struct EntradaQSARoPE {
    uint64_t q,k,out_q,out_k,cos,sin,pos,status;
    uint64_t tokens,q_heads,k_heads,dim,rotary,posicoes_capacidade;
    uint64_t q_stride,q_head_stride,k_stride,k_head_stride,pos_axis_stride,pos_stride;
    uint64_t section_t,section_h,section_w,interleaved,tabela_dtype;
};
static_assert(sizeof(EntradaQSARoPE)==200);
ATOM_HD inline bool qsa_rope_configuracao_valida(const EntradaQSARoPE& e) {
    return e.q && e.k && e.out_q && e.out_k && e.cos && e.sin && e.pos && e.status &&
        e.tokens>0 && e.tokens<=131072 && e.q_heads>0 && e.q_heads<=128 && e.k_heads<=2 &&
        (e.dim==128 || e.dim==256) && e.rotary==64 && e.posicoes_capacidade>0 &&
        e.posicoes_capacidade<=1048576 && e.section_t+e.section_h+e.section_w==32 &&
        e.section_t<=32 && e.section_h<=32 && e.section_w<=32 && e.interleaved<=1 &&
        (e.tabela_dtype==1 || e.tabela_dtype==2) &&
        e.q_stride>=e.q_heads*e.dim && e.q_stride<=UINT32_MAX &&
        e.q_head_stride>=e.dim && e.q_head_stride<=UINT32_MAX &&
        (!e.k_heads || (e.k_stride>=e.k_heads*e.dim && e.k_stride<=UINT32_MAX &&
                        e.k_head_stride>=e.dim && e.k_head_stride<=UINT32_MAX)) &&
        e.pos_axis_stride<=UINT32_MAX && e.pos_stride>0 && e.pos_stride<=UINT32_MAX;
}
// Novo export opt-in. Slots físicos são I64 e permanecem no dispositivo.
struct EntradaQSACache {
    uint64_t values,cache,slots,status,linhas,paginas,pagina,heads,dim;
    uint64_t stride_row,stride_head,stride_dim;
};
static_assert(sizeof(EntradaQSACache)==96);
ATOM_HD inline bool qsa_cache_configuracao_valida(const EntradaQSACache& e) {
    return e.values && e.cache && e.slots && e.status &&
        e.values%2==0 && e.cache%2==0 && e.slots%8==0 && e.status%4==0 &&
        e.linhas>0 && e.linhas<=131072 && e.paginas>0 && e.paginas<=QSA_PAGINAS_MAXIMO &&
        e.pagina>0 && e.pagina<=4096 && e.heads==1 && e.dim==128 &&
        e.stride_row>=128 && e.stride_row<=UINT32_MAX &&
        e.stride_head>=128 && e.stride_head<=UINT32_MAX && e.stride_dim==1 &&
        e.values<=UINT64_MAX-2*((e.linhas-1)*e.stride_row+128) &&
        e.cache<=UINT64_MAX-2*e.paginas*e.pagina*128 &&
        e.slots<=UINT64_MAX-e.linhas*8 && e.status<=UINT64_MAX-e.linhas*4;
}
// Extensão opt-in score/select; Entrada96 e o grafo legado não mudam.
// Todos os strides são em elementos. Metadata permanece no dispositivo.
struct EntradaQSA {
    uint64_t query, cache, tabela, requests, posicoes, comprimentos;
    uint64_t scores, ids, saida, erros;
    uint64_t linhas, paginas, pagina, heads, dim, requisicoes, colunas;
    uint64_t largura, grupos_capacidade, query_stride, tabela_stride, saida_stride;
    uint64_t budget, ratio;
};
static_assert(sizeof(EntradaQSA) == 192);
ATOM_HD inline bool qsa_configuracao_valida(const EntradaQSA& e) {
    return e.query && e.cache && e.tabela && e.requests && e.posicoes &&
        e.comprimentos && e.scores && e.ids && e.saida && e.erros &&
        e.linhas > 0 && e.linhas <= 131072 && e.paginas > 0 && e.paginas <= QSA_PAGINAS_MAXIMO &&
        e.pagina > 0 && e.pagina * e.ratio <= 4096 && e.heads == 4 && e.dim == 128 &&
        e.requisicoes >= 1 && e.requisicoes <= 8 && e.colunas > 0 && e.colunas <= 131072 &&
        e.ratio == 4 && e.budget == 2048 && e.largura >= 7 && e.largura <= 2051 &&
        (e.largura - 3) % 4 == 0 && e.grupos_capacidade > 0 && e.grupos_capacidade <= 32768 &&
        e.query_stride >= e.heads * e.dim && e.tabela_stride >= e.colunas &&
        e.saida_stride >= e.largura;
}
#undef ATOM_HD
} // namespace megakernel::atom
