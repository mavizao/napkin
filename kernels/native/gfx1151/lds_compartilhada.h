// LDS-UNICA (P8, docs/P2-CANDIDATOS.md): arena de LDS reaproveitada por corpos que nunca rodam juntos na mesma CTA.
// A LDS do kernel persistente é a SOMA dos __shared__ estáticos de todos os corpos; a cabeça com layout
// (CABECA-LAYOUT, 2x2x16x17x16 B = 17 408 B) somada à B-ATIV (18 432 B) levaria o kernel a 46,9 KB
// e a 1 CTA/CU. As duas são corpos de tarefas distintas: cada tarefa começa depois da barreira de CTA do fim da
// espera (calib_cadeia_esperar / laço do despacho), então a arena nunca é usada por duas tarefas ao mesmo tempo.
// O módulo core_b2alt (MK_CORE_B2ALT) não declara a região.
#pragma once
#include "alvo_gpu.h"  // constantes do alvo (tabela runtime/alvo_gpu.py)
inline constexpr unsigned MK_LDS_COMPART_BYTES=18432;  // max(B-ATIV 18 432, cabeça layout 17 408)
__shared__ __attribute__((aligned(16))) unsigned char mk_lds_compart[MK_LDS_COMPART_BYTES];
