"""Planeja e monta especializações MoE E3 reutilizando o gerador existente.

Responsabilidades: selecionar M físico por contagem CSR, compilar só formas
necessárias pelo gemm_e3_npu.compilar e vincular forma/fontes/binários em metadados;
ler as dimensões do modelo do cabeçalho único (modelo/dimensoes_modelo.py) e derivar
o ladrilho E3 de qualquer K pela regra das restrições do desenho (ladrilho_por_K),
regra que o gerador denso reusa.
@package megakernel.gfx1151.NPU.E3
@llmdoc Planejar não importa IRON nem compila. Compilar exige Windows/ironenv;
    não executa NPU/GPU nem define aceite numérico ou política de lifetime.
    As dimensões vêm de native/gfx1151/dimensoes_modelo.h pela posição deste
    arquivo na árvore; fora dela o import falha com erro explícito.
"""
import argparse
import hashlib
import importlib.util
import json
import sys
from pathlib import Path


def carregar_dimensoes():
    """Carrega o leitor único das dimensões do modelo pela posição deste arquivo na árvore.

    @return: módulo modelo/dimensoes_modelo.py, já com o cabeçalho lido
    @throws RuntimeError: este arquivo fora de native/gfx1151/npu_e3 de uma árvore com modelo/
    @throws ValueError: cabeçalho fora da forma (erro do próprio leitor)
    @throws OSError: cabeçalho native/gfx1151/dimensoes_modelo.h ausente ou ilegível
    @llmdoc Sem cópia de valor nem caminho alternativo: quem roda o gerador fora da
        árvore leva junto modelo/dimensoes_modelo.py e native/gfx1151/dimensoes_modelo.h
        na mesma posição relativa (o leitor acha o cabeçalho pela posição dele).
    """
    aqui = Path(__file__).resolve()
    leitor = aqui.with_name("dimensoes_modelo.py")
    if not leitor.is_file():
        if len(aqui.parents) < 4:
            raise RuntimeError(f"gerador E3 fora de <árvore>/tools/npu_e3 ou native/gfx1151/npu_e3: {aqui}")
        leitor = aqui.parents[3] / "modelo" / "dimensoes_modelo.py"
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

    @param linhas: linhas úteis (M ou tokens do especialista), já validadas pelo chamador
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


def selecionar_forma(quantidade, reducao):
    """Escolhe a forma física mínima de uma projeção do especialista.

    @param quantidade: tokens úteis do expert, de1 a32768
    @param reducao: OCULTO para porta/expansão ou MOE_INTERMEDIARIO para redução
    @return: dicionário de parâmetros E3
    @throws ValueError: quantidade, projeção ou K fora do contrato
    @llmdoc Forma de forma_E3 com N = MOE_INTERMEDIARIO na porta/expansão e OCULTO
        na redução; não é seleção por tempo ou estimativa. Hoje: M ao múltiplo 256
        (4·mc64), N640 preenche 1024 e N2560, 3072.
    """
    oculto, intermediario = DIMENSOES.dimensao("OCULTO"), DIMENSOES.dimensao("MOE_INTERMEDIARIO")
    if type(quantidade) is not int or not 1 <= quantidade <= 32768:
        raise ValueError("quantidade do especialista fora de1..32768")
    if type(reducao) is not int or reducao not in (oculto, intermediario):
        raise ValueError(f"redução MoE E3 deve ser{oculto} ou{intermediario}")
    return forma_E3(quantidade, reducao, intermediario if reducao == oculto else oculto)


def argumentos_gerador(forma):
    """Traduz a forma para a API posicional do gerador canônico.

    @param forma: parâmetros E3
    @return: tupla para gemm_e3_npu.compilar
    @llmdoc A API é modo,M,K,N,mc,ma,k,n,passos_L2, sem alteração do gerador.
    """
    return (forma["modo"], forma["linhas"], forma["reducao"], forma["colunas"],
            forma["linhas_C"], forma["linhas_A"], forma["fatia_K"],
            forma["colunas_unidade"], forma["passos_L2"])


def nome_metadados(forma):
    """Nomeia o contrato consumido pelo montador C++.

    @param forma: parâmetros E3
    @return: nome de arquivo sem diretório
    @llmdoc Inclui M,K,N; demais parâmetros são fixos e validados no leitor.
    """
    return f"moe_M{forma['linhas']}_K{forma['reducao']}_N{forma['colunas']}.e3"


def ler_contagens(caminho):
    """Lê as contagens da CSR canônica, sem inferir roteamento.

    @param caminho: JSON com tokens e contagens[513]
    @return: tokens, contagens
    @throws ValueError: estrutura ou invariantes da CSR inválidas
    @llmdoc Exige sum(contagens)=11M e compartilhado512 com M linhas (hoje; os
        números saem de MOE_LINHAS_ROTEADOR, MOE_PARCELAS e MOE_INDICE_COMPARTILHADO).
    """
    especialistas = DIMENSOES.dimensao("MOE_LINHAS_ROTEADOR")
    parcelas = DIMENSOES.dimensao("MOE_PARCELAS")
    compartilhado = DIMENSOES.dimensao("MOE_INDICE_COMPARTILHADO")
    dados = json.loads(caminho.read_text(encoding="utf-8"))
    M, contagens = dados["tokens"], dados["contagens"]
    if type(M) is not int or not 1 <= M <= 32768:
        raise ValueError("tokens fora de1..32768")
    if not isinstance(contagens, list) or len(contagens) != especialistas:
        raise ValueError(f"contagens deve ter{especialistas} especialistas")
    if any(type(valor) is not int or not 0 <= valor <= M for valor in contagens):
        raise ValueError("contagem inválida na CSR")
    if contagens[compartilhado] != M or sum(contagens) != parcelas * M:
        raise ValueError(f"CSR deve conter{parcelas}M linhas e M no compartilhado{compartilhado}")
    return M, contagens


def planejar(M, contagens):
    """Relaciona experts ativos às formas especializadas necessárias.

    @param M: tokens globais
    @param contagens: lista canônica de513 contagens
    @return: plano JSON sem alegação de binários prontos
    @llmdoc Mantém expertasc e início CSR. Não cria programa para expert vazio.
    """
    oculto, intermediario = DIMENSOES.dimensao("OCULTO"), DIMENSOES.dimensao("MOE_INTERMEDIARIO")
    programas, especialistas, inicio = {}, [], 0
    for especialista, quantidade in enumerate(contagens):
        if quantidade:
            porta, reducao = selecionar_forma(quantidade, oculto), selecionar_forma(quantidade, intermediario)
            for forma in (porta, reducao):
                programas[nome_metadados(forma)] = forma
            especialistas.append({"especialista": especialista, "inicio": inicio,
                                  "quantidade": quantidade, "porta_expansao": nome_metadados(porta),
                                  "reducao": nome_metadados(reducao)})
        inicio += quantidade
    return {"versao": 1, "estado": "planejado", "tokens": M,
            "linhas_CSR": inicio, "programas": programas, "especialistas": especialistas}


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
        passos_L2 vem da forma: "r" (B residente, MoE e densas K2560) ou inteiro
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
    """Importa o módulo existente sem executar sua CLI.

    @param caminho: gemm_e3_npu.py explícito
    @return: módulo carregado
    @throws RuntimeError: plataforma, carregamento ou API incompatível
    @llmdoc Somente a ação compilar importa IRON por meio da API existente.
    """
    if sys.platform != "win32":
        raise RuntimeError("compilar E3 exige Windows nativo com ironenv")
    especificacao = importlib.util.spec_from_file_location("gerador_E3_existente", caminho)
    if especificacao is None or especificacao.loader is None:
        raise RuntimeError("não carregou especificação do gerador E3")
    modulo = importlib.util.module_from_spec(especificacao)
    especificacao.loader.exec_module(modulo)
    if not callable(getattr(modulo, "compilar", None)) or not callable(getattr(modulo, "nome_artefato", None)):
        raise RuntimeError("gerador não expõe compilar e nome_artefato")
    return modulo


def montar(plano, gerador, saida, fontes, compilar):
    """Compila ou verifica as formas únicas e seus metadados.

    @param plano: seleção de formas por especialista
    @param gerador: caminho do gerador existente
    @param saida: diretório de artefatos desta rodada
    @param fontes: identidade agregada esperada
    @param compilar: True permite compilar formas ainda ausentes
    @return: None
    @throws ValueError: binário/contrato ausente, parcial ou divergente
    @llmdoc Reuso só aceita contrato completo com hashes atuais. Diretório
        parcial sem metadados é recusado, nunca apagado ou tomado como prova.
    """
    modulo = carregar_gerador(gerador)
    for nome, forma in plano["programas"].items():
        contrato = saida / nome
        build = saida / nome.removesuffix(".e3")
        if contrato.exists():
            # O manifesto já vincula os caminhos; os nomes do gerador são determinísticos.
            argumentos = argumentos_gerador(forma)
            nome_binario = modulo.nome_artefato(*argumentos)
            esperado = texto_metadados(forma, fontes, build / f"{nome_binario}.xclbin", build / f"{nome_binario}.bin")
            if contrato.read_text(encoding="utf-8") != esperado:
                raise ValueError(f"forma/fontes/binários divergentes: {contrato}")
            continue
        if not compilar:
            raise ValueError(f"programa ainda não montado: {contrato}")
        if build.exists() and any(build.iterdir()):
            raise ValueError(f"build parcial sem contrato; preservar e usar nova saída: {build}")
        build.mkdir(parents=True, exist_ok=True)
        xclbin, instrucoes, _ = modulo.compilar(argumentos_gerador(forma), build)
        gravar_sem_sobrescrever(contrato, texto_metadados(forma, fontes, xclbin, instrucoes))


def validar_destino(saida):
    """Recusa artefatos dentro do worktree que contém este módulo.

    @param saida: diretório explicitamente escolhido
    @return: caminho absoluto
    @throws ValueError: destino está sob o repositório
    @llmdoc Consulta somente os ancestrais do próprio arquivo; não varre disco.
    """
    destino = saida.resolve()
    for ancestral in Path(__file__).resolve().parents:
        if (ancestral / ".git").exists() and destino.is_relative_to(ancestral):
            raise ValueError("artefatos E3 devem ficar fora do repositório")
    return destino


def principal():
    """CLI explícita de planejar, compilar ou verificar; nunca roda o programa.

    @return: None
    @throws Exception: falha de contrato, I/O ou compilação, sem retry
    @llmdoc Saída deve estar fora do repositório. Metadados não concedem aceite.
    """
    analisador = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    analisador.add_argument("acao", choices=("planejar", "compilar", "verificar"))
    analisador.add_argument("--contagens", type=Path, required=True)
    analisador.add_argument("--gerador", type=Path, required=True)
    analisador.add_argument("--saida", type=Path, required=True)
    argumentos = analisador.parse_args()
    M, contagens = ler_contagens(argumentos.contagens)
    plano = planejar(M, contagens)
    fontes = identidade_fontes(argumentos.gerador.resolve())
    plano["fontes"] = fontes
    saida = validar_destino(argumentos.saida)
    texto_plano = json.dumps(plano, ensure_ascii=False, indent=2) + "\n"
    if argumentos.acao == "verificar":
        if (saida / "plano_programas.json").read_text(encoding="utf-8") != texto_plano:
            raise ValueError("plano existente diverge de contagens/formas/fontes atuais")
    else:
        saida.mkdir(parents=True, exist_ok=True)
        gravar_sem_sobrescrever(saida / "plano_programas.json", texto_plano)
    if argumentos.acao != "planejar":
        montar(plano, argumentos.gerador.resolve(), saida, fontes,
               argumentos.acao == "compilar")
    print(json.dumps({"acao": argumentos.acao, "programas": len(plano["programas"]),
                      "especialistas": len(plano["especialistas"]), "fontes": fontes}, ensure_ascii=False))


if __name__ == "__main__":
    principal()
