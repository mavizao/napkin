"""E3 da NPU: GEMM com DMA que alimenta o microkernel v2 da NPU-PORTOES (pares A16 e variante C BF16 por fatia de K).

Responsabilidades:
- `montar`: desenho IRON de 32 unidades (4 linhas × 8 colunas) com o C parado na L1 durante todo o K e buffer
  assimétrico (ATB): o C da L1 tem mc × n; o A chega em sub-ladrilhos de ma × k (rho = mc / ma chamadas por B), em
  difusão para as 8 unidades da linha; o B chega em ladrilhos k × n, em difusão para as 4 unidades da coluna; A e B
  passam pela memtile; o C das 4 unidades da coluna é juntado na memtile e sai para a DDR em ladrilhos 8 × 8 em
  linha maior (a matriz [M][N] em blocos de 8 × 8, cada bloco com 64 valores em linha maior);
- leiautes do host: A já em bfp16ebs8 (pares alto/resto ou um termo) na ordem exata em que as unidades consomem, B
  (W INT8 exato em bfp16ebs8) idem, e a leitura do C em ladrilhos 8 × 8 de volta para [M][N];
- CLI: `compilar` (só gera xclbin e instruções), `tempo` (dados sintéticos: mediana de chamadas start→wait, despacho
  vazio, TOPS úteis) e `conferir` (pesos e ativações reais, grava o acumulador para `comparar_conferencia.py`).

@package megakernel.npu.e3
@llmdoc A aritmética de cada chamada é a do E1 (mesmo microkernel, mesmo k): no modo par o C é FP32 do começo ao fim;
    no modo x1bf16 o C BF16 é relido e regravado uma vez por fatia de k colunas de K (k = 128 é o contrato aprovado na
    D-MI300-41). Restrições: M múltiplo de 4·mc, N de 8·n, K de k·passos_l2. A rotação de grupos de tarefas segura
    no máximo 4 grupos pendentes e fecha de 2 em 2 (o esquema do ATB do mlir-aie, generalizado para qualquer número de
    grupos). Derivado de programming_examples/ml/block_datatypes/gemm_asymmetric_tile_buffering (Apache-2.0 WITH
    LLVM-exception).
"""
import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

PASTA_E3 = Path(__file__).resolve().parent
"""Pasta local dos fontes E3 (`tools/npu_e3/`)."""

LINHAS, COLUNAS = 4, 8
"""Arranjo de unidades usado (32)."""

MODOS = {"par": ("MODO_PAR", "matmul_par_f32_e3", 2, 4),
         "x1bf16": ("MODO_X1_BF16", "matmul_x1_bf16_e3", 1, 2),
         "x1f32": ("MODO_X1_F32", "matmul_x1_f32_e3", 1, 4)}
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


def tipo_c(modo):
    """Tipo numpy do C do modo.

    @param modo: chave de MODOS
    @return: dtype (float32 ou bfloat16)
    @llmdoc bfloat16 do ml_dtypes do ironenv.
    """
    if MODOS[modo][3] == 4:
        return np.float32
    from ml_dtypes import bfloat16
    return bfloat16


def montar(modo, m_tok, k_tot, n_tot, mc, ma, k, n, passos_l2=1):
    """Desenho especializado.

    @param modo: "par" | "x1bf16" | "x1f32"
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

    macro, simbolo, termos, _ = MODOS[modo]
    rho = mc // ma
    b_residente = passos_l2 == "r"
    passos_l2 = 1 if b_residente else int(passos_l2)
    if (mc % ma or ma % 16 or n % 16 or k % 16 or m_tok % (LINHAS * mc) or n_tot % (COLUNAS * n)
            or k_tot % (k * passos_l2)):
        raise ValueError(f"forma {m_tok}x{k_tot}x{n_tot} ou ladrilho {mc}/{ma}x{k}x{n} fora das restrições")
    if ocupacao_l1(modo, mc, ma, k, n) > L1_TOTAL:
        raise ValueError(f"L1 estourada: {ocupacao_l1(modo, mc, ma, k, n)} bytes")
    dout = tipo_c(modo)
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

        @param A: X em bfp16ebs8 no leiaute de `leiaute_a`
        @param B: W em bfp16ebs8 no leiaute de `leiaute_b`
        @param C: Y em ladrilhos 8 × 8 (FP32 ou BF16)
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


def leiaute_a(termos_bytes, mc, ma, k):
    """A em faixas de mc linhas, na ordem de consumo: [faixa mc][passo de K][sub-ladrilho][leiaute do laço plano].

    @param termos_bytes: uint8 [termos, M, K/8, 9]
    @param mc: linhas do C da L1
    @param ma: linhas por chamada
    @param k: k por chamada
    @return: uint8 contíguo [M · K · termos · 9 / 8]
    @llmdoc O leiaute do laço plano de cada (sub-ladrilho, passo) é o do `conferir_par_npu.leiaute_a`:
        [faixa 16][passo de 8][meia faixa][termo][linha 8][9 B].
    """
    termos, m_tok, k8, _ = termos_bytes.shape
    passos = k8 * 8 // k
    t = termos_bytes.reshape(termos, m_tok // mc, mc // ma, ma // 16, 2, 8, passos, k // 8, 9)
    # eixos: termo, faixa, sub, f16, meia, linha, passo, p8, byte → faixa, passo, sub, f16, p8, meia, termo, linha, byte
    return np.ascontiguousarray(t.transpose(1, 6, 2, 3, 7, 4, 0, 5, 8)).reshape(-1)


def leiaute_b(w_bytes, n, k):
    """B^T em faixas de n colunas: [faixa n][passo de K][faixa 16][passo de 8][meia][coluna 8][9 B].

    @param w_bytes: uint8 [N, K/8, 9] (W INT8 codificado por linha de saída)
    @param n: colunas por unidade
    @param k: k por chamada
    @return: uint8 contíguo
    @llmdoc Igual ao `conferir_par_npu.leiaute_b` por faixa de n colunas, faixas em sequência.
    """
    n_tot, k8, _ = w_bytes.shape
    passos = k8 * 8 // k
    t = w_bytes.reshape(n_tot // n, n // 16, 2, 8, passos, k // 8, 9)
    # eixos: faixa, f16, meia, col, passo, p8, byte → faixa, passo, f16, p8, meia, col, byte
    return np.ascontiguousarray(t.transpose(0, 4, 1, 5, 2, 3, 6)).reshape(-1)


def ler_c(bruto, m_tok, n_tot):
    """C em ladrilhos 8 × 8 ([M/8][N/8][8][8]) → [M][N].

    @param bruto: np.ndarray [M · N]
    @param m_tok: M
    @param n_tot: N
    @return: np.ndarray [M, N]
    @llmdoc O mesmo leiaute que o consumidor leria direto do bo.
    """
    return np.ascontiguousarray(bruto.reshape(m_tok // 8, n_tot // 8, 8, 8).transpose(0, 2, 1, 3)).reshape(m_tok,
                                                                                                         n_tot)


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


def _identidade_fontes_locais():
    """SHA-256 combinado deste gerador e dos microkernels C++ irmãos (para invalidar cache de build).

    @return: str hex SHA-256 de 64 caracteres
    @llmdoc Garante que edições em `gemm_e3_npu.py`, `mm_e3.cc` ou `mm_bfp_par_f32.cc` sempre recompilam o xclbin.
    """
    h = hashlib.sha256()
    for nome in ("gemm_e3_npu.py", "mm_e3.cc", "mm_bfp_par_f32.cc"):
        arq = PASTA_E3 / nome
        h.update(nome.encode("utf-8"))
        h.update(b"\0")
        if arq.is_file():
            h.update(arq.read_bytes())
        h.update(b"\0")
    return h.hexdigest()


def compilar(args, build):
    """Compila o xclbin/bin caso não exista ou os fontes locais tenham mudado desde o último build.

    @param args: (modo, M, K, N, mc, ma, k, n, passos_l2)
    @param build: Path
    @return: (Path xclbin, Path instruções, segundos de compilação ou 0)
    @llmdoc Reaproveita o cache apenas quando o SHA-256 dos fontes locais (`.src_sha256`) bate exatamente.
    """
    nome = nome_artefato(*args)
    xclbin, insts = build / f"{nome}.xclbin", build / f"{nome}.bin"
    selo = build / f"{nome}.src_sha256"
    sha_atual = _identidade_fontes_locais()
    if xclbin.is_file() and insts.is_file() and selo.is_file() and selo.read_text(encoding="utf-8").strip() == sha_atual:
        return xclbin, insts, 0.0
    selo.unlink(missing_ok=True)
    inicio = time.time()
    montar(*args).compile(xclbin_path=xclbin, inst_path=insts)
    selo.write_text(sha_atual + "\n", encoding="utf-8")
    return xclbin, insts, time.time() - inicio


def bytes_buffers(modo, m_tok, k_tot, n_tot):
    """Tamanhos dos buffers A, B e C.

    @param modo: chave de MODOS
    @param m_tok: M
    @param k_tot: K
    @param n_tot: N
    @return: (bytes_a, bytes_b, bytes_c)
    @llmdoc A em bfp16ebs8 com os termos do modo; C no tipo do modo.
    """
    termos, bytes_c = MODOS[modo][2], MODOS[modo][3]
    return m_tok * k_tot * termos * 9 // 8, k_tot * n_tot * 9 // 8, m_tok * n_tot * bytes_c


def sintetico(nbytes, semente):
    """Bytes bfp16ebs8 válidos e aleatórios (expoente 120..127, mantissas quaisquer).

    @param nbytes: múltiplo de 9
    @param semente: semente do gerador
    @return: uint8 [nbytes]
    @llmdoc Só para tempo: o MAC bfp16 não depende dos valores, mas evita blocos todos nulos.
    """
    rng = np.random.default_rng(semente)
    b = rng.integers(0, 256, size=nbytes, dtype=np.uint8).reshape(-1, 9)
    b[:, 0] = rng.integers(120, 128, size=b.shape[0], dtype=np.uint8)
    return b.reshape(-1)


def medir_tempo(args, n_real, xclbin, insts, repeticoes):
    """Cronometra o GEMM com dados sintéticos.

    @param args: (modo, M, K, N, mc, ma, k, n, passos_l2)
    @param n_real: N útil (sem preenchimento)
    @param xclbin: Path
    @param insts: Path
    @param repeticoes: chamadas medidas (depois de 3 de aquecimento)
    @return: dict
    @throws RuntimeError: saída não finita (sentinela intacta: o C não foi escrito)
    @llmdoc Chamada = start + wait do pyxrt no relógio do host (inclui o despacho do XRT); buffers host_only.
    """
    try:
        import bancada_denso_npu as bd
    except ImportError as exc:
        raise RuntimeError(
            "Action 'tempo' requires the standalone XRT NPU host harness module 'bancada_denso_npu' "
            "(not bundled in tools/npu_e3). Use 'compilar' or 'gerar_densa_e3.py' to build artifacts "
            "and validate end-to-end via 'napkin serve'."
        ) from exc
    modo, m_tok, k_tot, n_tot = args[:4]
    ba, bb, bc = bytes_buffers(modo, m_tok, k_tot, n_tot)
    ctx = bd.Contexto(xclbin, insts, ba, bb, bc)
    ctx.escrever("A", sintetico(ba, 1))
    ctx.escrever("B", sintetico(bb, 2))
    ctx.escrever("C", np.full(bc, 0xFF, dtype=np.uint8))
    ctx.rodar()
    saida = np.empty(bc, dtype=np.uint8)
    ctx.ler("C", saida)
    vista = saida.view(np.float32) if MODOS[modo][3] == 4 else saida.view(np.uint16)
    sentinela = int(np.sum(vista.view(np.uint32 if MODOS[modo][3] == 4 else np.uint16) ==
                           (0xFFFFFFFF if MODOS[modo][3] == 4 else 0xFFFF)))
    if sentinela:
        raise RuntimeError(f"{sentinela} palavras do C ficaram com a sentinela (não escritas)")
    for _ in range(3):
        ctx.rodar()
    tempos = sorted(ctx.rodar() for _ in range(repeticoes))
    vazio = sorted(ctx.rodar_vazio() for _ in range(repeticoes))
    seg = float(np.median(tempos))
    del ctx
    return {"ms_mediana": seg * 1e3, "ms_min": tempos[0] * 1e3, "ms_max": tempos[-1] * 1e3,
            "ms_vazio": float(np.median(vazio)) * 1e3,
            "tops_uteis": 2.0 * m_tok * k_tot * n_real / seg / 1e12,
            "tops_com_preenchimento": 2.0 * m_tok * k_tot * n_tot / seg / 1e12,
            "mb_a": ba / 1e6, "mb_b": bb / 1e6, "mb_c": bc / 1e6}


def conferir(args, xclbin, insts, dados, saida_npz):
    """Roda o GEMM sobre X e W reais e grava o acumulador (antes da escala) para a comparação com a emulação.

    @param args: (modo, M, K, N, mc, ma, k, n, passos_l2)
    @param xclbin: Path
    @param insts: Path
    @param dados: .npz com x float32 [T, K] (BF16), q int8 [N', K]
    @param saida_npz: destino
    @return: dict com o nº de ladrilhos e o tempo
    @throws RuntimeError: acumulador não finito
    @llmdoc As linhas de x são repetidas até M (np.resize) e as colunas de q cortadas em N. O npz traz `caso` no
        formato modo:ma:k:n que o `comparar_conferencia.py` da NPU-PORTOES lê (o k decide a fatia emulada).
    """
    try:
        import bancada_denso_npu as bd
        import conferir_par_npu as cp
    except ImportError as exc:
        raise RuntimeError(
            "Action 'conferir' requires the standalone XRT NPU host harness modules 'bancada_denso_npu' and "
            "'conferir_par_npu' (not bundled in tools/npu_e3). Use 'compilar' or 'gerar_densa_e3.py' to build "
            "artifacts and validate end-to-end via 'napkin serve'."
        ) from exc
    modo, m_tok, k_tot, n_tot, mc, ma, k, n, _ = args
    d = np.load(dados)
    x = np.resize(d["x"].astype(np.float32), (m_tok, d["x"].shape[1]))
    q = d["q"][:n_tot]
    if x.shape[1] != k_tot or q.shape[0] != n_tot:
        raise ValueError(f"dados com K={x.shape[1]}, N={q.shape[0]}; pedido K={k_tot}, N={n_tot}")
    tx = cp.termos_x(x, modo)
    w_bytes, _ = cp.quantizar_codificar(q.astype(np.float32))
    a = leiaute_a(tx, mc, ma, k)
    b = leiaute_b(w_bytes, n, k)
    ba, bb, bc = bytes_buffers(modo, m_tok, k_tot, n_tot)
    if a.nbytes != ba or b.nbytes != bb:
        raise RuntimeError(f"leiaute com {a.nbytes}/{b.nbytes} bytes, buffers de {ba}/{bb}")
    ctx = bd.Contexto(xclbin, insts, ba, bb, bc)
    ctx.escrever("A", a)
    ctx.escrever("B", b)
    ctx.escrever("C", np.full(bc, 0xFF, dtype=np.uint8))
    inicio = time.time()
    seg = ctx.rodar()
    saida = np.empty(bc, dtype=np.uint8)
    ctx.ler("C", saida)
    bruto = saida.view(np.float32) if MODOS[modo][3] == 4 else bd.de_bf16(saida.view(np.uint16)).astype(np.float32)
    acc = ler_c(bruto, m_tok, n_tot)
    if not np.isfinite(acc).all():
        raise RuntimeError("acumulador da NPU com valor não finito (sentinela intacta?)")
    np.savez(saida_npz, acc=acc, modo=modo, caso=f"{modo}:{ma}:{k}:{n}", linhas=m_tok, colunas=n_tot)
    del ctx
    return {"ms_chamada": seg * 1e3, "s_total": time.time() - inicio, "saida": str(saida_npz)}


def main():
    """CLI.

    @return: None
    @llmdoc Uma linha JSON por caso no stdout e anexada a --saida.
    """
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("acao", choices=["compilar", "tempo", "conferir"])
    p.add_argument("--casos", nargs="+", required=True,
                   help="modo:M:K:N:Nreal:mc:ma:k:n[:passos_l2|r], ex.: par:4096:2560:16384:16384:64:32:64:128:r")
    p.add_argument("--build", default=str(PASTA_E3 / "build"))
    p.add_argument("--saida", default=str(PASTA_E3 / "e3.jsonl"))
    p.add_argument("--repeticoes", type=int, default=15)
    p.add_argument("--dados", help=".npz com x e q (conferir)")
    p.add_argument("--saida-npz", help="acumulador da conferência")
    a = p.parse_args()
    if a.acao in ("tempo", "conferir"):
        faltando = []
        for mod in ("bancada_denso_npu",) + (("conferir_par_npu",) if a.acao == "conferir" else ()):
            try:
                __import__(mod)
            except ImportError:
                faltando.append(mod)
        if faltando:
            raise SystemExit(
                f"Action '{a.acao}' requires standalone XRT NPU host harness module(s) {', '.join(faltando)} "
                "(not bundled in tools/npu_e3). Use 'compilar' or 'gerar_densa_e3.py' to build artifacts "
                "and validate end-to-end via 'napkin serve'."
            )
    build = Path(a.build)
    build.mkdir(parents=True, exist_ok=True)
    teve_falha = False
    for caso in a.casos:
        partes = caso.split(":")
        modo = partes[0]
        m_tok, k_tot, n_tot, n_real, mc, ma, k, n = (int(v) for v in partes[1:9])
        passos_l2 = (partes[9] if partes[9] == "r" else int(partes[9])) if len(partes) > 9 else 1
        args = (modo, m_tok, k_tot, n_tot, mc, ma, k, n, passos_l2)
        r = {"caso": caso, "acao": a.acao, "modo": modo, "M": m_tok, "K": k_tot, "N": n_tot, "N_real": n_real,
             "mc": mc, "ma": ma, "k": k, "n": n, "passos_l2": passos_l2, "l1_bytes": ocupacao_l1(modo, mc, ma, k, n)}
        try:
            xclbin, insts, seg = compilar(args, build)
            r["compilacao_s"] = round(seg, 1)
            if a.acao == "tempo":
                r.update(medir_tempo(args, n_real, xclbin, insts, a.repeticoes))
            elif a.acao == "conferir":
                r.update(conferir(args, xclbin, insts, a.dados, a.saida_npz))
        except Exception as erro:  # noqa: BLE001 - registra a falha do caso e sinaliza saída não-zero no final
            teve_falha = True
            r["falha"] = f"{type(erro).__name__}: {erro}"[:2000]
        linha = json.dumps(r, ensure_ascii=False)
        print(linha, flush=True)
        with open(a.saida, "a", encoding="utf-8") as arquivo:
            arquivo.write(linha + "\n")
    if teve_falha:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
