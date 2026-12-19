// DPP-RED (P2 §184; achado da ISA-CATALOGO §181): borboletas xor de wave por DPP (+ v_readlane) no lugar de
// __shfl_xor, que no HIP vira ds_bpermute (uma ida pelo pipe da LDS por nível). Só no módulo core_b2alt
// (MK_CORE_B2ALT, abaixo); nos demais módulos nada aqui é compilado.
//
// Mesma árvore de combinação, mesmos bits (D-R32-1): em `v=op(v,__shfl_xor(v,d,W))` cada nível combina o grupo de
// lanes já uniforme (todos os lanes do grupo têm o mesmo valor, porque op é comutativa: a+b == b+a, fmaxf(a,b) ==
// fmaxf(b,a), |, &) com o grupo parceiro. Qualquer lane do grupo parceiro entrega o mesmo valor, então basta que o DPP
// leia um lane dele:
//   - ordem crescente (xor 1, 2, 4, 8): quad_perm [1,0,3,2] = lane^1 e [2,3,0,1] = lane^2 exatos; row_half_mirror
//     (7-i no grupo de 8) = i^7, do mesmo grupo de i^4 depois dos níveis 1 e 2; row_mirror (15-i) = i^15, do mesmo
//     grupo de i^8 depois dos níveis 1, 2 e 4. Os níveis 16 e 32 (W = 32/64) pelos 4 v_readlane dos lanes 0/16/32/48
//     (um por linha uniforme): W = 64 dá op(op(R0,R1),op(R2,R3)); W = 32 dá op(R0,R1) nos lanes 0..31 e op(R2,R3)
//     nos 32..63, exatamente o que cada lane da borboleta calcula (a menos da ordem dos operandos, comutativa).
//   - ordem decrescente dentro de 16 lanes (xor 8, 4, 2, 1): row_ror:8 = i^8 exato; row_ror:4 lê (i+4)%16, do mesmo
//     grupo {i^4, i^12} depois do nível 8; row_ror:2 e row_ror:1 idem (o vai-um só toca bits já reduzidos).
//   - ordem decrescente em 64/32 lanes (xor 32, 16, 8..1): os níveis 32 e 16 cruzam linhas com lanes ainda distintos
//     e continuam por __shfl_xor; 8..1 por row_ror.
//   - |, & (bits): associativas e exatas, qualquer árvore dá o mesmo resultado; usam a ordem crescente.
// Ressalva única (a mesma da borboleta original, em que o compilador já escolhe a ordem dos operandos de cada lane):
// duas NaN de payloads diferentes no mesmo nível podem trocar qual payload sobrevive.
// Requisito: todos os lanes do grupo de redução ativos (EXEC), como já exigem as borboletas trocadas.
#pragma once
#include "alvo_gpu.h"  // constantes do alvo (tabela runtime/alvo_gpu.py)
// RESGATE-CLASSE (D-P5-17, D-MI350-9): no gfx950 o DPP-RED é do kernel base (t1c0, d1f, d1m) e do kernel da classe 8
// (t2c0, d2f, d2m), por classe e sem flag (o --dpp-red é recusado pelo compilador). Fica fora do kernel da classe 16
// (t4c0), que piorou com ele (REVISITAR-NEGATIVOS P5). gfx942: inalterado.
#include <hip/hip_runtime.h>
#include <cstdint>
