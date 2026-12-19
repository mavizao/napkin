// LACO-DIRETO: corpo de executar_saida_composta (CORPOS 60..69), texto único do despachante de executar() e do laço do
// programa estático. Quem inclui define MK_SAI_NI: vazia no despachante (tokens de antes),
// [[clang::noinline]] no laço (corpos fora de linha). Precisa de c, t e corpo.
//
// @package megakernel.native.gfx1151
// @llmdoc A forma da tarefa (quantidade) separa, no CORPO 61, as faixas W8A16 do P4 (832/768) e da cabeça podada
//   do draft (448/384) das faixas BF16 de 256; validar_saida_composta (saida_composta.h) faz a mesma escolha.
    switch(corpo) {
    case 60: MK_SAI_NI executar_embedding_u6(c,t);return true;
    case 61:
             if(t.opcode==uint32_t(Opcode::GEMM_PARCIAL)){MK_SAI_NI executar_poda2_faixa_u6(c,t);return true;}
             if(t.opcode==uint32_t(Opcode::ARGMAX_PARCIAL)){MK_SAI_NI executar_poda2_refazer_u6(c,t);return true;}
             if(t.quantidade==U6_P4_LARGA || t.quantidade==U6_P4_ESTREITA ||
                t.quantidade==U6_PODADA_LARGA || t.quantidade==U6_PODADA_ESTREITA)
                 MK_SAI_NI executar_head_faixa_w8a16(c,t);  // PORTE-395 INTEG: faixa P4 W8A16 (F3-saída) e cabeça podada
             else if(t.quantidade==U6_FAIXA_HEAD || U6_VR_FORMA(t.quantidade))
                 MK_SAI_NI executar_head_faixa_u6(c,t);  // P4-CABECA-DRAFT
             else MK_SAI_NI executar_head_u6(c,t);return true;
    case 62: MK_SAI_NI executar_argmax_parcial_u6(c,t);return true;
    case 63:
             if(t.opcode==uint32_t(Opcode::SOMAR_PARCIAIS)){MK_SAI_NI executar_poda2_lista_u6(c,t);return true;}
             MK_SAI_NI executar_argmax_u6_p4(c,t);return true;  // P4-CABECA-DRAFT
    case 64: MK_SAI_NI executar_verificar_u6(c,t);return true;
    case 65:
             if(selecionar_draft_a16_forma(c,t)){MK_SAI_NI executar_selecionar_draft_a16(c,t);return true;}  // DRAFT-M4 a16
             MK_SAI_NI executar_selecionar_u6(c,t);return true;
    case 66:
             if(soma_draft_a16_forma(c,t)){MK_SAI_NI executar_soma_draft_a16(c,t);return true;}  // DRAFT-MTP a16
             MK_SAI_NI executar_fundir_r81(c,t);return true;
    case 67: MK_SAI_NI executar_ids_draft_u6(c,t);return true;
    case 68: MK_SAI_NI executar_fc_draft_w8a16(c,t);return true;  // PORTE-395 INTEG: FC do MTP W8A16 (F3-saída)
    case 69:
             if(norma_draft_a16_forma(c,t)){MK_SAI_NI executar_norma_draft_a16(c,t);return true;}  // DRAFT-MTP a16
             MK_SAI_NI executar_norma_draft_r81(c,t);return true;
    default: return false;
    }
