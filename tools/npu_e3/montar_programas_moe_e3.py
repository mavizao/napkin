"""Regra de ladrilho e contrato `.e3` das formas E3, reusados por gerar_densa_e3.py.

Responsabilidades: ler as dimensões do modelo do cabeçalho único (dimensoes_modelo.py);
derivar o ladrilho E3 de qualquer K pela regra das restrições do desenho (ladrilho_por_K);
carregar o gerador gemm_e3_npu.py e vincular forma, fontes e binários no texto do contrato.
@package megakernel.gfx1151.NPU.E3
@llmdoc Biblioteca sem linha de comando. Não importa IRON, não compila e não executa
    NPU/GPU. As dimensões vêm de kernels/native/gfx1151/dimensoes_modelo.h pela posição
    deste arquivo na árvore; fora dela o import falha com erro explícito.
"""
import hashlib
import importlib.util
import sys
from pathlib import Path


def carregar_dimensoes():
    """Carrega o leitor único das dimensões do modelo pela posição deste arquivo na árvore.

    @return: módulo dimensoes_modelo.py, já com o cabeçalho lido
    @throws RuntimeError: leitor ausente ao lado deste arquivo
    @throws ValueError: cabeçalho fora da forma (erro do próprio leitor)
    @throws OSError: cabeçalho kernels/native/gfx1151/dimensoes_modelo.h ausente ou ilegível
    @llmdoc Sem cópia de valor nem caminho alternativo: quem roda o gerador fora da
        árvore leva junto dimensoes_modelo.py e kernels/native/gfx1151/dimensoes_modelo.h
        na mesma posição relativa (o leitor acha o cabeçalho pela posição dele).
    """
    leitor = Path(__file__).resolve().with_name("dimensoes_modelo.py")
    if not leitor.is_file():
        raise RuntimeError(f"leitor das dimensões do modelo ausente: {leitor}; rodar o gerador de dentro da árvore "
                           "ou levar dimensoes_modelo.py e kernels/native/gfx1151/dimensoes_modelo.h")
    especificacao = importlib.util.spec_from_file_location("dimensoes_modelo_E3", leitor)
    if especificacao is None or especificacao.loader is None:
        raise RuntimeError(f"não carregou o leitor das dimensões do modelo: {leitor}")
    modulo = importlib.util.module_from_spec(especificacao)
    especificacao.loader.exec_module(modulo)
    return modulo


DIMENSOES = carregar_dimensoes()
"""Leitor do cabeçalho único; os valores saem só de DIMENSOES.dimensao(nome)."""

UNIDADES_LINHAS, UNIDADES_COLUNAS = 4, 8
"""Arranjo 4 × 8 de unidades do desenho E3 (gemm_e3_npu.LINHAS e COLUNAS; npu2 de 8 colunas)."""

FATIA_K = 128
"""k por chamada do microkernel x1bf16 (contrato aprovado, D-MI300-41): K é múltiplo de k·passos_L2."""

BYTES_MEMTILE = 0x80000
"""Memória de uma memtile do AIE2P (mlir-aie AIETargetModel.h, getMemTileSize, 8 bancos de 64 KiB)."""

LADRILHO_B_RESIDENTE = {"linhas_C": 64, "linhas_A": 16, "colunas_unidade": 128, "passos_L2": "r"}
"""64/16x128x128 com a faixa de B residente na memtile (NPU-E3/RELATORIO.md:49,69-72): L1 de 61.184 B."""

LADRILHO_SEM_RESIDENCIA = {"linhas_C": 256, "linhas_A": 32, "colunas_unidade": 64, "passos_L2": 1}
"""256/32x128x64 sem residência (RELATORIO.md:52,73): L1 de 63.744 B; memtile independe de K."""


def bytes_memtile_B_residente(reducao):
    """Bytes da memtile de uma coluna no ladrilho de B residente.

    @param reducao: K da projeção
    @return: faixa de B (K × n em bfp16ebs8, 9 bytes por 8 valores) mais o C juntado das 4 unidades em BF16
    @llmdoc Os dois objetos que o desenho "r" põe na memtile, com profundidade 1
        (gemm_e3_npu.montar: b_l2 com passos_k, c_l2 com LINHAS·mc·n); o A vai da DDR
        direto às unidades. Na produção K2560: 368.640 + 65.536 B (input_with_addresses.mlir).
    """
    colunas = LADRILHO_B_RESIDENTE["colunas_unidade"]
    return reducao * colunas * 9 // 8 + UNIDADES_LINHAS * LADRILHO_B_RESIDENTE["linhas_C"] * colunas * 2


def ladrilho_por_K(reducao):
    """Ladrilho E3 de um K pela regra das restrições do desenho.

    @param reducao: K da projeção
    @return: um de LADRILHO_B_RESIDENTE e LADRILHO_SEM_RESIDENCIA
    @throws ValueError: K não inteiro positivo ou não múltiplo da fatia k do microkernel
    @llmdoc B residente quando a faixa de B e o C cabem na memtile (K <= 3072); senão
        o ladrilho sem residência, cuja ocupação da memtile não depende de K. Com passos_L2
        igual a 1 nos dois, a única restrição de K é ser múltiplo de FATIA_K; outro K
        pede microkernel ou preparo novos. Reproduz a tabela medida: 2560 e 640 residentes,
        6144 sem residência.
    """
    if type(reducao) is not int or reducao <= 0 or reducao % FATIA_K:
        raise ValueError(f"K={reducao} fora do desenho E3: precisa ser múltiplo positivo da fatia k={FATIA_K} "
                         "do microkernel x1bf16")
    if bytes_memtile_B_residente(reducao) <= BYTES_MEMTILE:
        return LADRILHO_B_RESIDENTE
    return LADRILHO_SEM_RESIDENCIA


def forma_E3(linhas, reducao, canais):
    """Forma física x1bf16 mínima que comporta linhas × canais com o ladrilho do K.

    @param linhas: linhas úteis (M), já validadas pelo chamador
    @param reducao: K da projeção
    @param canais: colunas úteis (N), já validadas pelo chamador
    @return: dicionário de parâmetros E3 na ordem de argumentos_gerador
    @throws ValueError: K fora do desenho (ladrilho_por_K)
    @llmdoc Linhas arredondadas a 4·linhas_C e colunas a 8·colunas_unidade, as
        restrições M % (LINHAS·mc) e N % (COLUNAS·n) de gemm_e3_npu.montar.
    """
    ladrilho = ladrilho_por_K(reducao)
    multiplo_linhas = UNIDADES_LINHAS * ladrilho["linhas_C"]
    multiplo_colunas = UNIDADES_COLUNAS * ladrilho["colunas_unidade"]
    return {"modo": "x1bf16", "linhas": (linhas + multiplo_linhas - 1) // multiplo_linhas * multiplo_linhas,
            "reducao": reducao, "colunas": (canais + multiplo_colunas - 1) // multiplo_colunas * multiplo_colunas,
            "linhas_C": ladrilho["linhas_C"], "linhas_A": ladrilho["linhas_A"], "fatia_K": FATIA_K,
            "colunas_unidade": ladrilho["colunas_unidade"], "passos_L2": ladrilho["passos_L2"]}


def SHA256_arquivo(caminho):
    """Calcula identidade do conteúdo de um arquivo existente.

    @param caminho: Path do arquivo
    @return: hexadecimal SHA256
    @throws OSError: falha de leitura
    @llmdoc Identidade de artefato, não prova numérica nem métrica de desempenho.
    """
    resumo = hashlib.sha256()
    with caminho.open("rb") as arquivo:
        for bloco in iter(lambda: arquivo.read(1024 * 1024), b""):
            resumo.update(bloco)
    return resumo.hexdigest()


def argumentos_gerador(forma):
    """Traduz a forma para a API posicional do gerador canônico.

    @param forma: parâmetros E3
    @return: tupla para gemm_e3_npu.montar e nome_artefato
    @llmdoc A API é modo,M,K,N,mc,ma,k,n,passos_L2, sem alteração do gerador.
    """
    return (forma["modo"], forma["linhas"], forma["reducao"], forma["colunas"],
            forma["linhas_C"], forma["linhas_A"], forma["fatia_K"],
            forma["colunas_unidade"], forma["passos_L2"])


def identidade_fontes(gerador):
    """Vincula o gerador e os dois microkernels realmente incluídos por ele.

    @param gerador: caminho explícito de gemm_e3_npu.py
    @return: SHA256 agregado de nomes e conteúdos
    @throws OSError: dependência ausente
    @llmdoc O modo de compilação é guardado na forma; não aceita fonte ausente
        ou presume identidade apenas pelo nome de um binário já existente.
    """
    resumo = hashlib.sha256()
    for fonte in (gerador, gerador.with_name("mm_e3.cc"), gerador.with_name("mm_bfp_par_f32.cc")):
        resumo.update(fonte.name.encode("utf-8"))
        resumo.update(bytes.fromhex(SHA256_arquivo(fonte)))
    return resumo.hexdigest()


def gravar_sem_sobrescrever(caminho, texto):
    """Grava um artefato textual novo ou aceita o mesmo conteúdo já presente.

    @param caminho: destino
    @param texto: conteúdo completo
    @return: None
    @throws ValueError: destino existente com conteúdo diferente
    @llmdoc Não apaga nem substitui material de outra rodada.
    """
    if caminho.exists():
        if caminho.read_text(encoding="utf-8") != texto:
            raise ValueError(f"destino existente difere; escolher nova saída: {caminho}")
        return
    with caminho.open("x", encoding="utf-8", newline="\n") as arquivo:
        arquivo.write(texto)


def entre_aspas(caminho):
    """Codifica caminho para std::quoted do leitor C++.

    @param caminho: Path absoluto
    @return: string com aspas e escapes de barra/aspas
    @llmdoc Não usa escapes Unicode ou transformação de separadores.
    """
    texto = str(caminho.resolve())
    return '"' + texto.replace("\\", "\\\\").replace('"', '\\"') + '"'


def texto_metadados(forma, fontes, xclbin, instrucoes):
    """Produz contrato textual de forma e conteúdo dos dois binários.

    @param forma: especialização E3
    @param fontes: identidade agregada do gerador/microkernels
    @param xclbin: xclbin compilado
    @param instrucoes: instruções compiladas
    @return: texto do protocolo E3PROGRAMA1
    @throws ValueError: instruções vazias ou não alinhadas, ou passos_L2 inválido
    @llmdoc O leitor C++ verifica os mesmos bytes antes de criar o dispositivo.
        passos_L2 vem da forma: "r" (B residente, densas K2560) ou inteiro
        (B sem residência, densa K6144); o leitor confere contra a forma esperada.
    """
    if instrucoes.stat().st_size == 0 or instrucoes.stat().st_size % 4:
        raise ValueError("instruções E3 vazias ou não alinhadas a4bytes")
    if xclbin.stat().st_size == 0:
        raise ValueError("xclbin vazio")
    valores = " ".join(str(forma[chave]) for chave in
                       ("linhas", "reducao", "colunas", "linhas_C", "linhas_A", "fatia_K", "colunas_unidade"))
    passos = forma["passos_L2"]
    if passos != "r" and (type(passos) is not int or passos < 1):
        raise ValueError("passos_L2 deve ser \"r\" (B residente) ou inteiro >= 1")
    return (f'E3PROGRAMA 1\nmodo "x1bf16"\nforma {valores} "{passos}"\nfontes {fontes}\n'
            f'xclbin {entre_aspas(xclbin)} {xclbin.stat().st_size} {SHA256_arquivo(xclbin)}\n'
            f'instrucoes {entre_aspas(instrucoes)} {instrucoes.stat().st_size} {SHA256_arquivo(instrucoes)}\nfim\n')


def carregar_gerador(caminho):
    """Importa o gerador canônico pelo caminho dado.

    @param caminho: gemm_e3_npu.py explícito
    @return: módulo carregado
    @throws RuntimeError: plataforma, carregamento ou API incompatível
    @llmdoc O gerador só importa IRON quando montar é chamado.
    """
    if sys.platform != "win32":
        raise RuntimeError("compilar E3 exige Windows nativo com ironenv")
    especificacao = importlib.util.spec_from_file_location("gerador_E3_existente", caminho)
    if especificacao is None or especificacao.loader is None:
        raise RuntimeError("não carregou especificação do gerador E3")
    modulo = importlib.util.module_from_spec(especificacao)
    especificacao.loader.exec_module(modulo)
    if not callable(getattr(modulo, "montar", None)) or not callable(getattr(modulo, "nome_artefato", None)):
        raise RuntimeError("gerador não expõe montar e nome_artefato")
    return modulo
