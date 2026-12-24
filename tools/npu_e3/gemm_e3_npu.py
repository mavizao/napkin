"""E3 da NPU: GEMM com DMA que alimenta o microkernel v2 da NPU-PORTOES (variante C BF16 por fatia de K).

Responsabilidades:
- `montar`: desenho IRON de 32 unidades (4 linhas × 8 colunas) com o C parado na L1 durante todo o K e buffer
  assimétrico (ATB): o C da L1 tem mc × n; o A chega em sub-ladrilhos de ma × k (rho = mc / ma chamadas por B), em
  difusão para as 8 unidades da linha; o B chega em ladrilhos k × n, em difusão para as 4 unidades da coluna; A e B
  passam pela memtile; o C das 4 unidades da coluna é juntado na memtile e sai para a DDR em ladrilhos 8 × 8 em
  linha maior (a matriz [M][N] em blocos de 8 × 8, cada bloco com 64 valores em linha maior);
- `nome_artefato`: nome do xclbin e das instruções de uma forma.

@package megakernel.npu.e3
@llmdoc Quem chama é `gerar_densa_e3.py`, que compila e empacota; este arquivo não tem linha de comando. O leiaute de
    A e B no host é o de `indice_A` e `indice_B` em `kernels/native/gfx1151/npu_e3/cadeia_e3.hip.h`. A aritmética de
    cada chamada é a do E1 (mesmo microkernel, mesmo k): no modo x1bf16 o C BF16 é relido e regravado uma vez por fatia
    de k colunas de K (k = 128 é o contrato aprovado na D-MI300-41). Restrições: M múltiplo de 4·mc, N de 8·n, K de
    k·passos_l2. A rotação de grupos de tarefas segura no máximo 4 grupos pendentes e fecha de 2 em 2 (o esquema do ATB
    do mlir-aie, generalizado para qualquer número de grupos). Derivado de
    programming_examples/ml/block_datatypes/gemm_asymmetric_tile_buffering (Apache-2.0 WITH LLVM-exception).
"""
import os
from pathlib import Path

import numpy as np

LINHAS, COLUNAS = 4, 8
"""Arranjo de unidades usado (32)."""

MODOS = {"x1bf16": ("MODO_X1_BF16", "matmul_x1_bf16_e3", 1, 2)}
"""Modo → (macro, símbolo do microkernel, termos de A, bytes do C)."""

L1_TOTAL = 64 * 1024
"""Bytes de memória de dados de uma unidade."""

PILHA = 0xD00
"""Pilha das unidades (a mesma do teto e da conferência da NPU-PORTOES)."""


def ocupacao_l1(modo, mc, ma, k, n):
    """Bytes de L1 do desenho: A e B com buffer duplo, C simples, mais a pilha.

    @param modo: chave de MODOS
    @param mc: linhas do C da L1
    @param ma: linhas do sub-ladrilho de A
    @param k: k por chamada
    @param n: colunas
    @return: int bytes
    @llmdoc bfp16ebs8 = 9 bytes por 8 valores.
    """
    termos, bytes_c = MODOS[modo][2], MODOS[modo][3]
    return 2 * (ma * k * termos * 9 // 8) + 2 * (k * n * 9 // 8) + mc * n * bytes_c + PILHA


def montar(modo, m_tok, k_tot, n_tot, mc, ma, k, n, passos_l2=1):
    """Desenho especializado.

    @param modo: chave de MODOS
    @param m_tok: M
    @param k_tot: K
    @param n_tot: N
    @param mc: linhas do C da L1 por unidade
    @param ma: linhas do A por chamada (mc múltiplo de ma)
    @param k: k por chamada (= fatia de K do modo C BF16)
    @param n: colunas do C por unidade
    @param passos_l2: passos de k por objeto da memtile (A e B), ou "r" = B residente: a faixa inteira de B
        (K × n) fica na memtile da coluna e é reenviada às unidades uma vez por grupo de linhas (repeat_count da
        memtile), lida da DDR uma vez só; os grupos andam coluna por coluna, o C da memtile fica simples e o A
        vai da DDR direto às unidades (sem memtile)
    @return: CallableDesign especializado
    @throws ValueError: forma fora das restrições ou L1 estourada
    @llmdoc O import de aie.* fica aqui dentro (só o Windows tem o ironenv).
    """
    import aie.iron as iron
    import aie.iron.kernels as kernels
    from aie.dialects.aiex import v8bfp16ebs8
    from aie.helpers.taplib import TensorAccessPattern as Padrao
    from aie.iron import ExternalFunction, In, ObjectFifo, Out, Program, Runtime, TaskGroup, Worker
    from aie.iron.controlflow import range_
    from ml_dtypes import bfloat16

    macro, simbolo, termos, _ = MODOS[modo]
    rho = mc // ma
    b_residente = passos_l2 == "r"
    passos_l2 = 1 if b_residente else int(passos_l2)
    if (mc % ma or ma % 16 or n % 16 or k % 16 or m_tok % (LINHAS * mc) or n_tot % (COLUNAS * n)
            or k_tot % (k * passos_l2)):
        raise ValueError(f"forma {m_tok}x{k_tot}x{n_tot} ou ladrilho {mc}/{ma}x{k}x{n} fora das restrições")
    if ocupacao_l1(modo, mc, ma, k, n) > L1_TOTAL:
        raise ValueError(f"L1 estourada: {ocupacao_l1(modo, mc, ma, k, n)} bytes")
    dout = bfloat16
    mlir_aie_env = os.environ.get("MLIR_AIE_REPO", "").strip()
    if not mlir_aie_env:
        raise FileNotFoundError(
            "MLIR_AIE_REPO is not set: point MLIR_AIE_REPO to your local AMD mlir-aie checkout "
            "(containing aie_kernels/)."
        )
    raiz_aie = Path(mlir_aie_env)
    if not (raiz_aie / "aie_kernels").is_dir():
        raise FileNotFoundError(f"mlir-aie aie_kernels directory not found under MLIR_AIE_REPO: {raiz_aie}")
    aqui = Path(__file__).resolve().parent
    flags = [f"-DDIM_M={ma}", f"-DDIM_K={k}", f"-DDIM_N={n}", f"-D{macro}", "-DLACO_PLANO",
             f"-I{raiz_aie / 'aie_kernels'}", f"-I{aqui}", "-mllvm", "-aie-postpipeliner-maxii=200", "-mllvm",
             "-aie-postpipeliner-maxtry-ii=80"]
    # O IRON reaproveita o objeto do ExternalFunction quando só o -D muda (achado da NPU-PERSISTENTE): cada
    # variante ganha um fonte próprio, que só inclui o mm_e3.cc, e um símbolo próprio.
    marca = f"{modo}_{ma}x{k}x{n}"
    fonte = aqui / f"mm_e3_{marca}.cc"
    fonte.write_text(f"// variante {marca} do E3 (gerado por gemm_e3_npu.montar)\n"
                     f"#define NOME_SIMBOLO_E3 {simbolo}_{marca}\n#include \"mm_e3.cc\"\n", encoding="utf-8")
    simbolo = f"{simbolo}_{marca}"
    blocos_a_l1 = ma * k * termos // 8
    blocos_b_l1 = k * n // 8
    passos_k = k_tot // k
    grupos_linha = m_tok // (LINHAS * mc)
    grupos_coluna = n_tot // (COLUNAS * n)
    ladrilhos_por_unidade = grupos_linha * grupos_coluna

    @iron.jit(aiecc_flags=["--dynamic-objFifos"])
    def gemm_e3(A: In, B: In, C: Out):
        """Programa do GEMM.

        @param A: X em bfp16ebs8 na ordem de `indice_A` (cadeia_e3.hip.h)
        @param B: W em bfp16ebs8 na ordem de `indice_B` (cadeia_e3.hip.h)
        @param C: Y BF16 em ladrilhos 8 × 8
        @return: Program resolvido
        @llmdoc Fifos: A_L3L2_<linha> → A_L2L1_<linha> (difusão para 8), B_L3L2_<coluna> → B_L2L1_<coluna>
            (difusão para 4), C_L1L2 juntado em C_L2L3_<coluna>.
        """
        a_l1 = np.ndarray[(blocos_a_l1,), np.dtype[v8bfp16ebs8]]
        b_l1 = np.ndarray[(blocos_b_l1,), np.dtype[v8bfp16ebs8]]
        a_l2 = np.ndarray[(blocos_a_l1 * rho * passos_l2,), np.dtype[v8bfp16ebs8]]
        b_l2 = np.ndarray[(blocos_b_l1 * (passos_k if b_residente else passos_l2),), np.dtype[v8bfp16ebs8]]
        c_l1 = np.ndarray[(mc * n,), np.dtype[dout]]
        c_l2 = np.ndarray[(LINHAS * mc * n,), np.dtype[dout]]
        matmul = ExternalFunction(simbolo, source_file=str(fonte),
                                  arg_types=[a_l1, b_l1, c_l1, np.int32], compile_flags=flags)
        zerar = kernels.zero(mc * n, dout)
        fifos_a, fifos_a1, fifos_b, fifos_b1, fifos_c = [], [], [], [], []
        fifos_c1 = [[] for _ in range(LINHAS)]
        for linha in range(LINHAS):
            if b_residente:
                # Com a faixa de B ocupando a memtile, o A vai da DDR direto às 8 unidades da linha (sem memtile).
                f = ObjectFifo(a_l1, name=f"A_L3L1_{linha}", depth=2)
                fifos_a.append(f)
                fifos_a1.append(f)
                continue
            f = ObjectFifo(a_l2, name=f"A_L3L2_{linha}", depth=2)
            fifos_a.append(f)
            fifos_a1.append(f.cons().forward(obj_type=a_l1, name=f"A_L2L1_{linha}", depth=2))
        for coluna in range(COLUNAS):
            f = ObjectFifo(b_l2, name=f"B_L3L2_{coluna}", depth=1 if b_residente else 2)
            fifos_b.append(f)
            fifos_b1.append(f.cons().forward(obj_type=b_l1, name=f"B_L2L1_{coluna}", depth=2,
                                             repeat_count=grupos_linha if b_residente else None))
        # Saída da memtile em ladrilhos 8×8: o padrão anda sobre o C de cada unidade (a junção aplica-o a cada parte,
        # na ordem das linhas de unidades); por oitava de linha (bloco 16 × meia), as n/8 oitavas de coluna em
        # sequência, cada uma com 64 valores em linha maior.
        c_padrao = Padrao((mc * n,), 0, [mc // 16, 2, n // 16, 128], [16 * n, 128, 256, 1])
        for coluna in range(COLUNAS):
            f = ObjectFifo(c_l2, name=f"C_L2L3_{coluna}", depth=1 if b_residente else 2, to_stream=c_padrao)
            fifos_c.append(f)
            partes = f.prod().join([mc * n * i for i in range(LINHAS)], obj_types=[c_l1] * LINHAS,
                                   names=[f"C_L1L2_{coluna}_{i}" for i in range(LINHAS)], depths=[1] * LINHAS)
            for i in range(LINHAS):
                fifos_c1[i].append(partes[i])

        def nucleo(in_a, in_b, out_c, f_zerar, f_mm):
            for _ in range_(ladrilhos_por_unidade) if ladrilhos_por_unidade > 1 else range(1):
                elem_c = out_c.acquire(1)
                f_zerar(elem_c)
                for _ in range_(passos_k):
                    elem_b = in_b.acquire(1)
                    for sub in range(rho):
                        elem_a = in_a.acquire(1)
                        f_mm(elem_a, elem_b, elem_c, sub)
                        in_a.release(1)
                    in_b.release(1)
                out_c.release(1)

        workers = [Worker(nucleo, [fifos_a1[i].cons(), fifos_b1[j].cons(), fifos_c1[i][j].prod(), zerar, matmul],
                          stack_size=PILHA) for i in range(LINHAS) for j in range(COLUNAS)]
        blocos_a_faixa = mc * k_tot * termos // 8
        blocos_b_faixa = n * k_tot // 8
        total_a = m_tok * k_tot * termos // 8
        total_b = n_tot * k_tot // 8
        total_c = m_tok * n_tot

        def sequencia(a, b, c, prods_a, prods_b, cons_c):
            pendentes = []
            for g in range(grupos_linha * grupos_coluna):
                if b_residente:
                    gc, gl = g // grupos_linha, g % grupos_linha
                else:
                    gl, gc = g // grupos_coluna, g % grupos_coluna
                tg = TaskGroup()
                for linha in range(LINHAS):
                    faixa = gl * LINHAS + linha
                    prods_a[linha].fill(a, tap=Padrao((total_a,), faixa * blocos_a_faixa, [blocos_a_faixa], [1]),
                                        group=tg, wait=False)
                for coluna in range(COLUNAS) if (gl == 0 or not b_residente) else ():
                    faixa = gc * COLUNAS + coluna
                    prods_b[coluna].fill(b, tap=Padrao((total_b,), faixa * blocos_b_faixa, [blocos_b_faixa], [1]),
                                         group=tg, wait=False)
                for coluna in range(COLUNAS):
                    inicio = gl * LINHAS * mc * n_tot + (gc * COLUNAS + coluna) * 8 * n
                    cons_c[coluna].drain(c, tap=Padrao((total_c,), inicio, [LINHAS * mc // 8, 8, n],
                                                       [8 * n_tot, n, 1]), group=tg, wait=True)
                pendentes.append(tg)
                if len(pendentes) == 4:
                    pendentes[0].finish()
                    pendentes[1].finish()
                    pendentes = pendentes[2:]
            for tg in pendentes:
                tg.finish()

        rt = Runtime(sequencia, [np.ndarray[(total_a,), np.dtype[v8bfp16ebs8]],
                                 np.ndarray[(total_b,), np.dtype[v8bfp16ebs8]],
                                 np.ndarray[(total_c,), np.dtype[dout]],
                                 [f.prod() for f in fifos_a], [f.prod() for f in fifos_b],
                                 [f.cons() for f in fifos_c]])
        return Program(iron.get_current_device(), rt, workers=workers).resolve_program()

    return gemm_e3.specialize()


def nome_artefato(modo, m_tok, k_tot, n_tot, mc, ma, k, n, passos_l2):
    """Nome do xclbin.

    @param modo: chave de MODOS
    @param m_tok: M
    @param k_tot: K
    @param n_tot: N
    @param mc: linhas do C
    @param ma: linhas do A
    @param k: k
    @param n: n
    @param passos_l2: passos por objeto da memtile, ou "r" (B residente)
    @return: str
    @llmdoc Inclui tudo o que muda o binário.
    """
    return f"e3_{modo}_M{m_tok}_K{k_tot}_N{n_tot}_c{mc}a{ma}k{k}n{n}_l{passos_l2}"
