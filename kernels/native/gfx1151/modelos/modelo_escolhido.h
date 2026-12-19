// Escolha, pela macro de compilação, do arquivo de bases do modelo que o MK395 compila.
//
// Responsabilidades:
//   - incluir o arquivo de bases do modelo pedido por `-DMK395_MODELO_<NOME DO ARQUIVO EM MAIÚSCULAS>`;
//   - sem macro nenhuma, incluir o do Qwen3.8-Flash-Next, para a receita de hoje do HSACO, da DLL e do residente
//     continuar compilando o mesmo modelo, byte a byte.
//
// O leitor Python (`modelo/dimensoes_modelo.py`) não lê este arquivo nem avalia diretiva condicional: ele recebe o
// modelo como parâmetro (ou pela variável MK395_MODELO) e lê direto `modelos/<modelo>.h` no lugar da inclusão deste
// arquivo em `dimensoes_modelo.h`. O padrão do leitor (MODELO_PADRAO) é o modelo do `#else` daqui; a prova
// `prova_dimensoes_cpu.py` (g++ sem macro contra o leitor sem modelo) e `modelos_suportados.conferir_lista` (cada
// modelo não padrão tem a sua macro e a sua inclusão aqui) conferem a coerência.
//
// @package megakernel.native.gfx1151.modelos
// @llmdoc Só pré-processador. Acrescentar um modelo: um ramo `#elif defined(MK395_MODELO_X)` com a inclusão do arquivo
//     de bases dele, antes do `#else`.
#pragma once

#if defined(MK395_MODELO_QWEN4_35B_A3B)
#include "qwen4_35b_a3b.h"
#else
#include "qwen3_8_flash_next.h"
#endif
