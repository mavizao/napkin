// PORTE-395 F4: stubs de conta para a F3 substituir (lista com arquivo:linha em docs/PORTE-GFX1151-STUBS.md).
// O gfx1151 não tem MFMA nem FP8 em hardware, e o DPP row_bcast não existe no gfx10+. Os corpos que usam essas
// instruções são da F3 (primitivas WMMA/VALU em arquivos próprios); a F4 só precisa que o módulo compile e monte para
// chegar aos estágios de registradores, LDS e residência e para a fumaça do persistente (que não executa nenhum
// desses corpos). Cada stub compila, mas, se for chamado, a wave para em s_trap (__builtin_trap): nunca devolve um
// número inventado.
// Duas formas:
//   - intrínseco sem equivalente no gfx1151: macro com o MESMO nome do builtin, definida aqui antes de qualquer
//     corpo, que troca a chamada por trap + o acumulador/valor antigo (os arquivos dos corpos não mudam);
//   - asm inline que o montador do gfx11 recusa: o corpo da função fica atrás de MK_STUB_F3_CORPO (trap) no
//     próprio arquivo, com o original intacto no #else.
// Ao portar um corpo, a F3 apaga a macro correspondente daqui (ou o #if do sítio) e a linha do docs.
// @package megakernel.native.gfx1151
// @llmdoc Incluído na primeira linha do persistente.hip (o diretório native/gfx1151 só compila para o gfx1151).
//   Sem efeito no host: só define macros e funções __device__.
#pragma once
#include <hip/hip_runtime.h>

// Marca de compilação: o fonte deste módulo usa stubs da F3 (os sítios com asm testam esta macro).
#define MK_STUB_F3 1
// Para a wave: corpo ainda não portado para o gfx1151.
#define MK_STUB_F3_TRAP() __builtin_trap()

namespace megakernel::stub_f3 {
/**
 * Stub de MFMA: para a wave e devolve o acumulador intacto (só para tipar a expressão).
 *
 * @param c acumulador da chamada original
 * @return T o próprio acumulador (nunca alcançado: o trap vem antes)
 * @llmdoc Substitui __builtin_amdgcn_mfma_* (sem MFMA no RDNA 3.5; a F3 porta para WMMA 16x16x16 ou VALU).
 */
template<class T> __device__ __forceinline__ T mfma(T c) {
    MK_STUB_F3_TRAP();
    return c;
}
/**
 * Stub da conversão empacotada F32 -> FP8: para a wave e devolve a palavra antiga.
 *
 * @param antigo palavra de 32 bits que a instrução completaria
 * @return int a palavra antiga (nunca alcançado: o trap vem antes)
 * @llmdoc Substitui __builtin_amdgcn_cvt_pk_fp8_f32 (sem FP8 no gfx1151; a F3 faz a conversão em VALU).
 */
__device__ __forceinline__ int cvt_pk_fp8(int antigo) {
    MK_STUB_F3_TRAP();
    return antigo;
}
// DPP row_bcast:15 (0x142) e row_bcast:31 (0x143): só existem até o gfx9 (combinação entre linhas de uma wave64).
inline constexpr int DPP_ROW_BCAST15=0x142,DPP_ROW_BCAST31=0x143;
/**
 * Stub do __hip_move_dpp: com row_bcast para a wave; com outro controle é o __hip_move_dpp do HIP.
 *
 * @param fonte valor da lane
 * @return int valor movido pelo DPP (ou a fonte, nunca alcançada, no row_bcast)
 * @llmdoc As reduções de wave64 por row_shr + row_bcast15/31 são da F3 (no wave32: DPP dentro da linha de 16 e
 *   v_permlanex16 entre as duas linhas). Os outros controles DPP passam intactos.
 */
template<int CONTROLE,int LINHAS,int BANCOS,bool LIMITE> __device__ __forceinline__ int mover_dpp(int fonte) {
    if constexpr (CONTROLE==DPP_ROW_BCAST15 || CONTROLE==DPP_ROW_BCAST31) {
        MK_STUB_F3_TRAP();
        return fonte;
    } else {
        return __hip_move_dpp_N<CONTROLE,LINHAS,BANCOS,LIMITE>(fonte);
    }
}
/**
 * Stub do __builtin_amdgcn_update_dpp: com row_bcast para a wave; com outro controle é o próprio builtin.
 *
 * @param antigo valor das lanes desligadas pela máscara
 * @param fonte valor da lane
 * @return int valor do DPP (ou a fonte, nunca alcançada, no row_bcast)
 * @llmdoc Definido antes da macro de mesmo nome do builtin, então o corpo chama o builtin verdadeiro.
 */
template<int CONTROLE,int LINHAS,int BANCOS,bool LIMITE> __device__ __forceinline__ int atualizar_dpp(int antigo,
                                                                                                       int fonte) {
    if constexpr (CONTROLE==DPP_ROW_BCAST15 || CONTROLE==DPP_ROW_BCAST31) {
        (void)antigo;
        MK_STUB_F3_TRAP();
        return fonte;
    } else {
        return __builtin_amdgcn_update_dpp(antigo,fonte,CONTROLE,LINHAS,BANCOS,LIMITE);
    }
}
}  // namespace megakernel::stub_f3

#undef __hip_move_dpp
#define __hip_move_dpp(fonte,controle,linhas,bancos,limite) \
    ::megakernel::stub_f3::mover_dpp<(controle),(linhas),(bancos),(limite)>((fonte))
#define __builtin_amdgcn_update_dpp(antigo,fonte,controle,linhas,bancos,limite) \
    ::megakernel::stub_f3::atualizar_dpp<(controle),(linhas),(bancos),(limite)>((antigo),(fonte))
#define __builtin_amdgcn_mfma_f32_32x32x8bf16_1k(a,b,c,cbsz,abid,blgp) ::megakernel::stub_f3::mfma(c)
#define __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(a,b,c,cbsz,abid,blgp) ::megakernel::stub_f3::mfma(c)
#define __builtin_amdgcn_mfma_f32_16x16x32_fp8_fp8(a,b,c,cbsz,abid,blgp) ::megakernel::stub_f3::mfma(c)
#define __builtin_amdgcn_cvt_pk_fp8_f32(a,b,antigo,palavra) ::megakernel::stub_f3::cvt_pk_fp8(int(antigo))
