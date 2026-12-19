// LACO-DIRETO: seleção e chamada dos corpos do MoE, texto único de executar_moe_composto_direto (despachante de
// executar) e de mk_ld_moe (laço do programa estático). Incluído duas vezes; quem inclui define:
//   MK_MOE_CORPO_DADO  o CORPO da tarefa;     c, t, e (latch EstadoU5).
// No gfx1151 só existem os corpos das formas W8A16 e W4A16; qualquer outra forma já foi recusada por
// validar_moe_composto e não chega aqui.
// @package megakernel.native.gfx1151
// @llmdoc Trecho de corpo de função (sem #pragma once): incluído por moe_composto_device.h e despacho_r57.h.
    const uint64_t corpo=MK_MOE_CORPO_DADO;
    // PORTE-395 INTEG: as formas W4A16 da F3-MoE (moe_w4a16.h) dos CORPOS 40/43/45/46; o despacho dela é em linha e os
    // corpos dela, fora de linha (sem quadro de chamada aninhado). A forma W8A16 (moe_w8a16.h, experts do MTP) dos
    // CORPOS 43/45 vem antes dela.
    if(moe_w8a16_forma(c,t)) executar_moe_w8a16(c,t);
    else if(moe_w4a16_forma(c,t)) executar_moe_w4a16(c,t);
    else { (void)corpo; (void)e; }
