/**
 * Unidade HIP Windows do motor trocável (MOTOR-RESIDENTE): o host real compilado como DLL.
 *
 * Responsabilidades:
 * - compilar o mk395_host.cpp inteiro (sessão, serve e kernels de prefill integrados) com MK395_MOTOR_DLL, que expõe
 *   o mk395_motor_executar exportado e recebe os bancos de peso do residente_pesos.exe;
 * - não acrescentar nenhum kernel, opção ou rota: os kernels saem do próprio mk395_host.cpp e dos cabeçalhos que ele
 *   inclui.
 *
 * @package megakernel.host_win
 * @llmdoc Compilada pela receita versionada (scripts/receita_build_395.sh) com a receita HOST de produção mais -shared,
 *   do mesmo commit e com o mesmo SDK do residente_pesos.exe. A CRT estática da DLL nasce e morre a cada LoadLibrary/FreeLibrary,
 *   então todo estado estático do motor recomeça a cada troca, como num processo novo.
 */
#define MK395_MOTOR_DLL 1
#ifndef MK395_MODELO_MISTRAL5_NANO
#define MK395_SO_DECLARAR_LANCADOR_DENSO 1
#endif
#include "mk395_host.cpp"
