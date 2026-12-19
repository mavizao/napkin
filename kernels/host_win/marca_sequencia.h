/**
 * PORTE-395 LOTE JUSTAPOSTO: marca da vaga nas linhas de métrica do stderr.
 *
 * Responsabilidades:
 * - guardar, por thread, a vaga (sequência) que a thread atende no lote justaposto;
 * - devolver o sufixo ` seq=<s>` para as linhas `mtp verificado`, `mtp tempos` e `engram_leitura_linhas`.
 *
 * @package megakernel.host_win
 * @llmdoc Cada sequência do lote roda numa thread própria do CoordenadorLote (lote_justaposto.h), que grava a vaga
 *   aqui ao subir. Fora do lote (B1, thread principal) a marca é -1 e o sufixo é vazio: as linhas do B1 ficam
 *   byte a byte as mesmas. Só instrumentação, sem efeito sobre bytes de saída do modelo ou ordem de execução.
 */
#pragma once
#include <string>

namespace megakernel::host_win {

/** @llmdoc Vaga atendida pela thread; -1 fora do lote justaposto. Gravada só pela própria thread. */
inline thread_local int sequencia_lote_stderr=-1;

/**
 * Sufixo da vaga para as linhas de métrica do stderr.
 *
 * @return const char* ` seq=<s>` na thread de uma vaga do lote, vazio fora dele
 * @llmdoc O texto vive num buffer da thread até a chamada seguinte da mesma thread: use direto no fprintf.
 */
inline const char* marca_sequencia_stderr() {
    thread_local std::string texto;
    texto=sequencia_lote_stderr<0 ? std::string() : " seq="+std::to_string(sequencia_lote_stderr);
    return texto.c_str();
}

}  // namespace megakernel::host_win
