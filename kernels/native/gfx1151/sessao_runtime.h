// ABI C da sessão HIP nativa (NAPKIN / gfx1151): faixas de memória, cópias e janelas de lote.
// Responsabilidades: declarar os exports mk_* da sessão usados pelos executores nativos da biblioteca compartilhada
// (criação/destruição, alocação, leitura/escrita H2D/D2H, abertura/fechamento/conclusão de lotes no stream HIP e
// diagnóstico de erro) e os pacotes de entradas que os kernels de preparação dos lotes recebem.
// @package megakernel.native.gfx1151
// @llmdoc Implementação em sessao_runtime.cpp. Toda a execução de kernels reside diretamente nos executores nativos
//   compilados na biblioteca compartilhada (`napkin-engine.dll` / `libnapkin-engine.so`).
#pragma once
#include <cstdint>

/** Pacotes de entradas por valor dos kernels de preparação dos lotes. Endereços de GPU em uint64_t; 0 = parte ausente. */
namespace megakernel::lote {
/** Escrita imediata de até 8 palavras vindas nos próprios argumentos. */
struct EscritaLoteGPU {
    uint64_t destino;        // endereço device alinhado a 4; 0 = escrita ausente
    uint32_t palavras;       // 1..8
    uint32_t reservado;
    uint32_t dados[8];
};
static_assert(sizeof(EscritaLoteGPU)==48,"EscritaLoteGPU ABI48");
/** Cópia device→device. */
struct CopiaLoteGPU {
    uint64_t destino, origem;  // endereços device alinhados a 4 (a 16 com vetores); destino 0 = cópia ausente
    uint64_t palavras;         // palavras de 4 bytes
    uint32_t vetores;          // 1 = destino, origem e palavras alinhados a 16 bytes: cópia em vetores de 16 bytes
    uint32_t reservado;
};
static_assert(sizeof(CopiaLoteGPU)==32,"CopiaLoteGPU ABI32");
inline constexpr uint32_t MAX_ESCRITAS_LOTE = 8u;
inline constexpr uint32_t MAX_COPIAS_LOTE = 4u;

/** Até MAX_ESCRITAS_LOTE escritas imediatas e MAX_COPIAS_LOTE cópias de um lançamento. */
struct EntradasLoteGPU {
    EscritaLoteGPU escritas[MAX_ESCRITAS_LOTE];
    CopiaLoteGPU copias[MAX_COPIAS_LOTE];
};
static_assert(sizeof(EntradasLoteGPU) == MAX_ESCRITAS_LOTE * 48u + MAX_COPIAS_LOTE * 32u, "EntradasLoteGPU ABI");
static_assert(sizeof(EntradasLoteGPU) <= 1024u, "EntradasLoteGPU fits within the kernarg limit without spill");

/**
 * Entrada de dispersão para consolidar escritas pequenas do verify num único kernel.
 * @llmdoc Cada entrada grava `palavras` u32 lidos de `pacote + offset_palavras` em `destino`.
 */
struct EntradaDispersaoVerifyGPU {
    uint64_t destino;         ///< endereço device alinhado a 4 B
    uint32_t offset_palavras; ///< deslocamento em u32 no pacote contíguo
    uint32_t palavras;        ///< quantidade de u32 a copiar
};
static_assert(sizeof(EntradaDispersaoVerifyGPU) == 16u, "EntradaDispersaoVerifyGPU ABI16");
}

#define MK_API __attribute__((visibility("default")))
extern "C" {
MK_API void* mk_criar();
MK_API int mk_destruir_verificado(void* sessao);
MK_API uint64_t mk_alocar(void* sessao, uint64_t nbytes);
MK_API uint64_t mk_reservar(void* sessao, uint64_t nbytes);
MK_API int mk_comprometer(void* sessao, uint64_t endereco, uint64_t nbytes);
MK_API int mk_escrever(void* sessao, uint64_t endereco, const void* dados, uint64_t nbytes);
MK_API int mk_lote_iniciar(void* sessao, uint64_t stream);
MK_API int mk_lote_fechar(void* sessao, uint64_t stream);
MK_API int mk_lote_concluir(void* sessao, uint64_t stream);
MK_API int mk_lote_encerrar(void* sessao, uint64_t stream);
MK_API const char* mk_erro(void* sessao);
}
