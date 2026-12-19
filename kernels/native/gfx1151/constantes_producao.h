// Constantes de produção do gfx1151 (D-MI300-29, herdadas do gfx942): o valor que o -D de produção dava às macros
// que o código ainda cita (máscaras e profundidades). Fonte: scripts/separacao/defines_producao.json; o seletor do
// core (MK_CORE_B2ALT) escolhe o valor quando os cores diferem.
// @package megakernel.native.gfx1151
// @llmdoc MK_RESET_ESTATICO = 2: o grafo do programa estático não restaura tarefas, acessos, parâmetros e vínculos do
//   frame a cada replay (sessao_runtime.cpp, anexar_cadeia; FORA-2).
#pragma once
#define MI300_MOE_SILU_TRUNC_KSPLIT_LOTE_MAX 6
#define MK_GDN_DENSA_COALESCE 3
#define MK_P1_QSA_ANEL_D 8
#define MK_PROF_GEMM_OUT_ANEL 6
#define MK_QSA_ALGO 1
#define MK_QSA_CORPO_SPLIT 16
#define MK_QSA_SPLIT_DIRETO 53
#define MK_RESET_ESTATICO 2
