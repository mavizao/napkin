// Fronteira estreita de plataforma; nenhum segundo runtime matemático.
#pragma once
// POSIX: a biblioteca libamdhip64 é vinculada/resolvida pelo loader do SO.
// Recipe deve fixar ROCm/LD_LIBRARY_PATH; este ramo não foi executado/testado.
inline bool carregar_hip_plataforma(){return true;}
