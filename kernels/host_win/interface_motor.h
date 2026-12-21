// MOTOR-RESIDENTE: ABI C da troca do motor entre o residente dos pesos (residente_pesos.exe) e o motor
// (mk395_motor.dll), sem dependência de HIP nem do plano.
// Responsabilidades:
//   1. nome do símbolo exportado pelo motor e as estruturas da troca, só com tipos simples
//      (o residente e o motor têm cada um a sua CRT estática: nada de std:: atravessa a fronteira);
//   2. do lado do motor (Windows): conferir que os descritores 0, 1 e 2 da CRT da DLL são os HANDLE da troca e, no
//      fim, descarregar e fechar os fluxos e os descritores dessa CRT (as cópias que o residente lhe deu).
// @package megakernel.host_win
// @llmdoc Incluído pelo pesos_residentes.h (motor e residente) e pelo troca_win32.h (residente e lancador_motor).
//   Nenhum teste desta árvore o exercita (não há pasta testes/troca_crt).
#pragma once
#include <cstdint>
#include <cstdio>
#include <string>
#if defined(_WIN32)
#include <io.h>
#endif

namespace megakernel::host_win {

/** Símbolo exportado pelo motor: int (const InterfaceMotor*), o serve inteiro sobre os bancos do residente. */
constexpr const char* SIMBOLO_EXECUTAR_MOTOR="mk395_motor_executar";

/** Código de retorno indicando falha puramente de host com GPU íntegra (residente não deve se contaminar). */
constexpr int CODIGO_ERRO_HOST_LIMPO=3;

/** Banco de peso do residente: endereço device (hipMalloc do residente) e tamanho alocado. */
struct BancoResidente {
    uint64_t endereco;
    uint64_t bytes;
};
static_assert(sizeof(BancoResidente)==16);

/** Pedido de uma troca: o que o residente entrega ao motor. Só tipos simples (ABI C entre duas CRT). Residente e motor
 *  saem da mesma receita e do mesmo commit, então esta estrutura é a mesma nos dois lados. */
struct InterfaceMotor {
    uint32_t quantidade_bancos;    ///< bancos de peso, na ordem do plano
    const BancoResidente* bancos;  ///< endereços e tamanhos; o motor não os libera nem os escreve
    int32_t argc;                  ///< argumentos do mk395_host (argv[0] = caminho da DLL)
    char** argv;
    uint64_t entrada,saida,erros;  ///< HANDLE Win32 que a CRT do motor tem de ter nos descritores 0, 1 e 2
};

#if defined(_WIN32)
/**
 * Confere, dentro da DLL do motor, que os descritores 0, 1 e 2 da CRT dela são os HANDLE da troca.
 *
 * @param i interface da troca
 * @param relato recebe os valores encontrados e os esperados quando diferem
 * @return bool descritores iguais aos da troca
 * @llmdoc A CRT estática da DLL adota os descritores padrão a partir de GetStdHandle na iniciação do LoadLibrary; o
 *   residente põe os HANDLE da troca com SetStdHandle antes de carregar. Se isso não valer, o protocolo iria a outro
 *   lugar: quem chama recusa a troca.
 */
inline bool descritores_da_troca(const InterfaceMotor& i,std::string& relato) {
    const intptr_t d0=_get_osfhandle(0),d1=_get_osfhandle(1),d2=_get_osfhandle(2);
    if(d0==intptr_t(i.entrada) && d1==intptr_t(i.saida) && d2==intptr_t(i.erros)) return true;
    char b[256];
    std::snprintf(b,sizeof b,"0=%lld/%llu 1=%lld/%llu 2=%lld/%llu",(long long)d0,(unsigned long long)i.entrada,(long long)d1,
                  (unsigned long long)i.saida,(long long)d2,(unsigned long long)i.erros);
    relato=b;
    return false;
}

/**
 * Fecha, dentro da DLL do motor, os fluxos e os descritores 0, 1 e 2 da CRT dela.
 *
 * @return void
 * @llmdoc Descarrega todos os fluxos, fecha os que não são padrão (o protocolo separado, por exemplo) e fecha os
 *   descritores 0, 1 e 2: são as cópias dos HANDLE da troca, que pertencem ao motor. Os originais são do residente.
 *   Depois disto a CRT da DLL não escreve mais em lugar nenhum; o FreeLibrary vem em seguida.
 */
inline void fechar_CRT_da_troca() {
    std::fflush(nullptr);
    _fcloseall();
    _close(2);_close(1);_close(0);
}
#else
/**
 * Confere, no motor `.so` POSIX, que os descritores padrão 0, 1 e 2 batem com os campos da interface.
 *
 * @param i interface da troca (0, 1, 2 preenchidos por `rodar_motor_dll` em `troca_posix.h`)
 * @param relato recebe diagnóstico quando divergem
 * @return bool verdadeiro quando 0, 1 e 2 estão configurados
 * @llmdoc No POSIX, `PadraoSalvoPosix` já redirecionou os fds 0, 1 e 2 antes de invocar `mk395_motor_executar`.
 */
inline bool descritores_da_troca(const InterfaceMotor& i,std::string& relato) {
    if(i.entrada==0 && i.saida==1 && i.erros==2) return true;
    char b[160];
    std::snprintf(b,sizeof b,"0/%llu 1/%llu 2/%llu",(unsigned long long)i.entrada,(unsigned long long)i.saida,
                  (unsigned long long)i.erros);
    relato=b;
    return false;
}

/**
 * Descarrega os fluxos padrão do motor `.so` POSIX sem fechar os descritores (restaurados por `PadraoSalvoPosix`).
 *
 * @return void
 * @llmdoc Ao contrário do Windows (CRT estática), a libc no Linux é compartilhada com o residente; fechar 0/1/2 ou
 *   todos os FILE* aqui interferiria nos descritores do processo hospedeiro.
 */
inline void fechar_CRT_da_troca() {
    std::fflush(stdout);
    std::fflush(stderr);
}
#endif

}  // namespace megakernel::host_win
