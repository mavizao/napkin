"""Receita paramétrica e montagem explícita das formas densas E3 do prefill.

Responsabilidades:
- declarar as três projeções densas do modelo (K, N do config real) e a divisão
  GPU/NPU padrão de cada uma, com a evidência medida que a sustenta;
- selecionar a forma física densa por M com a mesma regra do owner F3
  (selecionar_forma_densa_E3) e o mesmo nome de contrato (nome_metadados_densa_E3);
- listar as formas sem importar SDK nem escrever nada (ação "listar");
- gerar o MLIR de cada forma pelo gerador canônico gemm_e3_npu.montar,
  em destino C:\\ novo, com recibo e sha256 (ação "gerar", sem compilar);
- compilar e empacotar os contratos densa_*.e3 em destino novo, ou conferir os
  contratos existentes, reusando o montador MoE (ações "compilar"/"verificar");
- emitir contrato v2 de usos HOST após conferir o lowering real, inclusive em
  ação "atestar" somente de metadados, sem SDK ou recompilação de binários.
@package megakernel.gfx1151.NPU.E3
@llmdoc Só a ação explícita compilar chama o compilador. Nenhuma ação executa
    o modelo ou abre runtime de medição; metadados não habilitam a guarda E3.
    Importar este arquivo e listar não importam numpy/IRON. Reusa por import
    montar_programas_moe_e3 sem editá-lo. O gerador canônico grava wrappers ao
    próprio lado: usar cópia isolada dos três fontes, nunca os providers originais.
    K e N das projeções saem do cabeçalho único (kernels/native/gfx1151/dimensoes_modelo.h)
    pelo leitor `dimensoes_modelo.py`. O ladrilho é função de K pela regra
    `ladrilho_por_K` do gerador MoE: B residente `"r"` quando a faixa de B cabe na
    memtile (`K <= 3072`, ex.: `K2560` no Flash-Next e `K2048` no Qwen4), senão sem
    residência com `passos_L2=1` (ex.: `K6144` / `K4096`); K que não é múltiplo de
    128 é recusado. O consumidor C++ (`selecionar_forma_densa_E3` em
    `montador_moe_e3.hip.h`) é paramétrico sobre `dimensoes_modelo::OCULTO` e
    `SAIDA_MISTURADOR`, aceitando tanto Flash-Next quanto Qwen4.
"""
import argparse
import hashlib
import importlib.util
import json
import logging
import os
import re
import shlex
import sys
from pathlib import Path, PureWindowsPath


def carregar_montador_MoE():
    """Importa o gerador MoE vizinho para reusar suas funções puras.

    @return: módulo montar_programas_moe_e3
    @throws RuntimeError: arquivo vizinho ausente ou sem as funções reusadas
    @llmdoc O módulo MoE só importa a biblioteca padrão no topo; não toca SDK.
    """
    caminho = Path(__file__).resolve().with_name("montar_programas_moe_e3.py")
    especificacao = importlib.util.spec_from_file_location("montar_programas_moe_e3", caminho)
    if especificacao is None or especificacao.loader is None:
        raise RuntimeError(f"não carregou o gerador MoE vizinho: {caminho}")
    modulo = importlib.util.module_from_spec(especificacao)
    especificacao.loader.exec_module(modulo)
    for nome in ("argumentos_gerador", "identidade_fontes", "carregar_gerador", "SHA256_arquivo", "montar",
                 "forma_E3"):
        if not callable(getattr(modulo, nome, None)):
            raise RuntimeError(f"gerador MoE não expõe {nome}")
    return modulo


MOE = carregar_montador_MoE()
"""Gerador MoE E3 reusado (DRY)."""

LINHAS_MAXIMAS = 32768
"""M máximo do bloco de prefill (soma_densa_e3.hip.h, selecionar_forma_densa_E3)."""

FRACAO_NPU_MEDIDA = (6144, 16480)
"""N_npu/N do melhor ponto medido da soma GPU+NPU C BF16 (NPU-E3/RELATORIO.md:119,129).
É medição (6144 de 16480 canais do gdn_in), não dimensão: outro modelo herda a fração até medir a dele."""


def montar_projecoes():
    """As três projeções densas com K e N do cabeçalho único.

    @return: dict nome → {"reducao", "canais", "origem"}
    @llmdoc entrada_GDN K=OCULTO, N=GDN_LINHAS_ENTRADA; entrada_QSA K=OCULTO,
        N=ATENCAO_LINHAS_ENTRADA; saida K=SAIDA_MISTURADOR, N=OCULTO. A projeção "saida"
        serve a GDN e a atenção; o cabeçalho exige GDN_DIM_V == ATENCAO_DIM num static_assert,
        que o leitor Python também confere ao carregar. O texto de origem refaz a conta com as
        bases (citações de linha são do checkpoint atual).
    """
    d = MOE.DIMENSOES.dimensao
    oculto, qk, cabeca, v = d("OCULTO"), d("GDN_CABECAS_QK"), d("GDN_DIM_CABECA"), d("GDN_CABECAS_V")
    q, kv, cabeca_QSA = d("ATENCAO_CABECAS_Q"), d("ATENCAO_CABECAS_KV"), d("ATENCAO_DIM_CABECA")
    indexador, cabeca_indexador = d("INDEXADOR_CABECAS"), d("INDEXADOR_DIM_CABECA")
    return {
        "entrada_GDN": {"reducao": oculto, "canais": d("GDN_LINHAS_ENTRADA"),
                        "origem": f"linear_attn.in_proj_qkvzba: 2*{qk}*{cabeca} + 2*{v}*{cabeca} + 2*{v} "
                                  "(config.json:79-82); gdn_densa_w8a16.h:1, gdn_recorrencia_w8a16.h:56"},
        "entrada_QSA": {"reducao": oculto, "canais": d("ATENCAO_LINHAS_ENTRADA"),
                        "origem": f"q+porta 2*{q}*{cabeca_QSA}, k e v {kv}*{cabeca_QSA} cada, indexer "
                                  f"{indexador}*{cabeca_indexador}+1*{cabeca_indexador} "
                                  "(config.json:18,24-26,102,106); contratos_w8a16_host.h:56 QH_LINHAS_ENTRADA"},
        "saida": {"reducao": d("SAIDA_MISTURADOR"), "canais": oculto,
                  "origem": f"out_proj GDN {v}*{cabeca} e o_proj QSA {q}*{cabeca_QSA} → hidden {oculto} "
                            "(config.json:18,21,81-82,102); contratos_w8a16_host.h:56 QH_DIM_ATENCAO, "
                            "gdn_densa_w8a16.h:1"},
    }


PROJECOES = montar_projecoes()
"""As três projeções densas cedíveis à NPU (PROJECOES_DENSAS_E3, montador_moe_e3.hip.h:181-184)."""

M_PADRAO = (256, 2048)
"""Decisão da MAIN: M=256 candidato de prova e 2048 primeiro caso real."""


def canais_NPU_padrao(canais):
    """Divisão padrão: fração medida arredondada ao múltiplo de 1024 mais próximo.

    @param canais: N total da projeção
    @return: canais do complemento NPU, múltiplo de 1024, em [1024, N-1]
    @throws ValueError: projeção estreita demais para ceder 1024 canais
    @llmdoc Convenção declarada: 6144/16480 medido no gdn_in (T=4096) aplicado a todas
        as projeções; só a entrada GDN tem o ponto medido. Múltiplo de 1024 evita
        coluna física ociosa (colunas = ceil(canais_NPU/1024)*1024).
    """
    numerador, denominador = FRACAO_NPU_MEDIDA
    blocos = max(1, (canais * numerador * 2 + denominador * 1024) // (denominador * 2048))
    escolhido = blocos * 1024
    if escolhido >= canais:
        raise ValueError(f"N={canais} não comporta complemento NPU de {escolhido} canais")
    return escolhido


def selecionar_forma_densa(M, reducao, canais_NPU):
    """Espelha selecionar_forma_densa_E3 do owner F3 na forma do gerador.

    @param M: linhas do bloco, 1..32768
    @param reducao: K da projeção (hoje 2560 nas entradas e 6144 na saída)
    @param canais_NPU: canais do complemento NPU, > 0
    @return: dicionário de forma E3 aceito por argumentos_gerador
    @throws ValueError: dimensão fora do contrato ou K fora do desenho E3 (múltiplo de 128)
    @llmdoc Regra MOE.forma_E3 com o ladrilho de MOE.ladrilho_por_K: linhas e colunas
        arredondadas a 4·linhas_C e 8·colunas_unidade; fatia_K 128 fixa. Para K2560 e
        K6144 dá o mesmo de montador_moe_e3.hip.h:145-157.
    """
    if type(M) is not int or not 1 <= M <= LINHAS_MAXIMAS:
        raise ValueError(f"M fora de 1..{LINHAS_MAXIMAS}: {M}")
    if type(canais_NPU) is not int or canais_NPU <= 0:
        raise ValueError(f"canais NPU devem ser positivos: {canais_NPU}")
    return MOE.forma_E3(M, reducao, canais_NPU)


def nome_metadados_densa(forma):
    """Nome do contrato .e3 denso, igual a nome_metadados_densa_E3.

    @param forma: forma E3 densa
    @return: "densa_M<linhas>_K<reducao>_N<colunas>.e3"
    @llmdoc O nome é o que o adaptador F4 procura em diretorioE3.
    """
    return f"densa_M{forma['linhas']}_K{forma['reducao']}_N{forma['colunas']}.e3"


def planejar(projecoes, valores_M, canais_explicitos):
    """Monta o plano de formas densas, uma por (projeção, M físico).

    @param projecoes: nomes de PROJECOES
    @param valores_M: lista de M de bloco
    @param canais_explicitos: dict projeção → canais NPU que sobrepõe o padrão
    @return: dict com divisões e formas (únicas por nome) com seus usos
    @throws ValueError: projeção desconhecida, divisão fora de 1..N-1 ou M inválido
    @llmdoc canais_GPU = N - canais_NPU é o valor a pôr em DivisaoDensaE3::canaisGPU
        da receita do adaptador; a forma depende dele.
    """
    divisoes, formas = {}, {}
    for projecao in projecoes:
        if projecao not in PROJECOES:
            raise ValueError(f"projeção desconhecida: {projecao}")
        dados = PROJECOES[projecao]
        canais_NPU = canais_explicitos.get(projecao)
        if canais_NPU is None:
            canais_NPU = canais_NPU_padrao(dados["canais"])
        if not 1 <= canais_NPU < dados["canais"]:
            raise ValueError(f"{projecao}: canais NPU fora de 1..{dados['canais'] - 1}")
        divisoes[projecao] = {"K": dados["reducao"], "N": dados["canais"], "canais_NPU": canais_NPU,
                              "canais_GPU": dados["canais"] - canais_NPU,
                              "padrao": projecao not in canais_explicitos, "origem": dados["origem"]}
        for M in valores_M:
            forma = selecionar_forma_densa(M, dados["reducao"], canais_NPU)
            nome = nome_metadados_densa(forma)
            registro = formas.setdefault(nome, {"forma": forma, "usos": []})
            registro["usos"].append({"projecao": projecao, "M": M})
    if not formas:
        raise ValueError("plano vazio: informar projeções e M")
    return {"versao": 1, "estado": "planejado", "divisoes": divisoes, "formas": formas}


def validar_destino(texto):
    """Recusa destino UNC, relativo, sem unidade ou já existente.

    @param texto: caminho Windows de saída, ex. C:\\mk395\\npu_e3\\densas_r1
    @return: PureWindowsPath validado
    @throws ValueError: UNC (\\\\servidor\\...), relativo ou sem letra de unidade
    @throws FileExistsError: destino já existe (só checável no Windows)
    @llmdoc Mesmo padrão de drenagem_npu.validar_destino: mkdir em UNC deu WinError5.
        Valida com PureWindowsPath para o --seco no WSL acusar o mesmo erro.
    """
    destino = PureWindowsPath(texto)
    if texto.startswith(("\\\\", "//")) or destino.drive.startswith(("\\\\", "//")):
        raise ValueError(f"destino UNC recusado (mkdir UNC deu WinError5): {texto}")
    if not destino.is_absolute() or len(destino.drive) != 2 or destino.drive[1] != ":":
        raise ValueError(f"destino precisa ser absoluto com unidade nativa (C:\\...): {texto}")
    if sys.platform == "win32" and Path(texto).exists():
        raise FileExistsError(f"destino já existe; sem sobrescrita: {texto}")
    return destino


def exigir_windows():
    """Recusa a geração fora do Windows nativo.

    @return: None
    @throws RuntimeError: plataforma diferente de win32
    @llmdoc Roda antes de qualquer leitura do gerador, import do SDK ou escrita.
    """
    if sys.platform != "win32":
        raise RuntimeError("gerar exige Windows nativo com ironenv")


def gerar_MLIR(plano, gerador):
    """Gera em memória o MLIR de cada forma do plano, sem compilar.

    @param plano: resultado de planejar
    @param gerador: Path de gemm_e3_npu.py
    @return: dict nome-base → texto MLIR
    @throws RuntimeError: fora do Windows/ironenv ou gerador incompatível
    @llmdoc Seleção estática NPU2 de 8 colunas (desenho 4x8, gemm_e3_npu.py:33) antes do
        montar, para get_current_device não abrir runtime XRT. Só generate_mlir; nenhuma
        chamada a compile(). gemm_e3_npu.montar grava mm_e3_<marca>.cc ao lado dele.
    """
    exigir_windows()
    modulo = MOE.carregar_gerador(gerador)
    import aie.iron as iron
    from aie.iron.device import from_name
    iron.set_current_device(from_name("npu2", n_cols=8))
    textos = {}
    for nome, registro in plano["formas"].items():
        programa = modulo.montar(*MOE.argumentos_gerador(registro["forma"]))
        modulo_MLIR = programa.compilable.generate_mlir()
        textos[nome.removesuffix(".e3")] = modulo_MLIR.operation.get_asm(enable_debug_info=True)
    return textos


def gravar_novo(caminho, texto):
    """Grava texto UTF-8 em arquivo novo com LF e devolve o sha256 dos bytes gravados.

    @param caminho: arquivo inexistente
    @param texto: conteúdo
    @return: sha256 hexadecimal, igual ao do arquivo no disco
    @throws FileExistsError: arquivo já existe
    @llmdoc Modo "x" e newline="\\n": no Windows o sha do recibo bate com o disco.
    """
    with open(caminho, "x", encoding="utf-8", newline="\n") as saida:
        saida.write(texto)
    return hashlib.sha256(texto.encode("utf-8")).hexdigest()


def atestar_usos_HOST(texto):
    """Confere o contrato restrito dos patches HOST no lowering textual real.

    @param texto: npu_dma_lowered.mlir preservado pelo compilador
    @return: contagens de patches por argumento HOST 0/1/2
    @throws ValueError: assinatura, operação de patch ou uso extra não reconhecido
    @llmdoc Não interpreta binários nem importa MLIR/SDK. Só reconhece a forma
        textual do lowering E3: runtime_sequence única, três argumentos memref
        arg0/1/2, e address_patch com arg_idx i32. Qualquer uso/forma diferente
        recusa a atestação; não é auditoria universal nem prova de fence.
    """
    sequencias = re.findall(r"^\s*aie\.runtime_sequence\((.*)\) attributes \{scratchpad_parameters = \[\]\} \{$",
                           texto, re.MULTILINE)
    if texto.count("aie.runtime_sequence(") != 1 or len(sequencias) != 1:
        raise ValueError("contrato HOST exige runtime_sequence única reconhecida")
    argumentos = re.findall(r"(%[^\s,:()]+)\s*:\s*memref<", sequencias[0])
    if argumentos != ["%arg0", "%arg1", "%arg2"] or len(re.findall(r"%[^\s,:()]+\s*:", sequencias[0])) != 3:
        raise ValueError("contrato HOST exige exatamente os três primeiros argumentos memref")
    linhas = [linha for linha in texto.splitlines() if "aiex.npu.address_patch" in linha]
    indices = []
    for linha in linhas:
        encontrados = re.findall(r"arg_idx\s*=\s*(\d+)\s*:\s*i32", linha)
        if not re.match(r"^\s*aiex\.npu\.address_patch\(", linha) or len(encontrados) != 1:
            raise ValueError("patch HOST fora da forma reconhecida")
        indices.append(int(encontrados[0]))
    if texto.count("arg_idx") != len(indices) or set(indices) != {0, 1, 2}:
        raise ValueError("lowering contém uso HOST extra ou não declarado")
    return {str(indice): indices.count(indice) for indice in range(3)}


def caminho_local_contrato(texto):
    """Resolve apenas para leitura os caminhos de um contrato Windows preservado.

    @param texto: caminho absoluto nativo gravado no .e3
    @return: Path do mesmo arquivo no host leitor
    @throws ValueError: caminho relativo ou UNC não suportado
    @llmdoc No Windows mantém o caminho. No host de acervo traduz unidade para
        /mnt/letra sem mudar o texto emitido ao consumidor Windows.
    """
    nativo = PureWindowsPath(texto)
    if nativo.is_absolute() and len(nativo.drive) == 2 and nativo.drive[1] == ":":
        return Path(texto) if sys.platform == "win32" else Path("/mnt", nativo.drive[0].lower(), *nativo.parts[1:])
    caminho = Path(texto)
    if not caminho.is_absolute() or texto.startswith(("\\\\", "//")):
        raise ValueError("contrato exige caminho absoluto sem UNC")
    return caminho


def conferir_metadados_densos(texto, forma, fontes):
    """Confere forma/fontes e integridade dos dois binários no protocolo v1/v2.

    @param texto: contrato já existente, sem executar seu conteúdo
    @param forma: forma esperada do plano denso
    @param fontes: identidade real do gerador/microkernels
    @return: linhas do contrato e caminhos textuais dos dois artefatos
    @throws ValueError: versão, campos, forma, fontes, tamanho ou hash divergente
    @llmdoc Leitor textual pequeno do protocolo existente. Reusa argumentos_gerador
        e SHA256_arquivo; não importa o gerador SDK para conferir metadados.
    """
    linhas = texto.splitlines()
    campos = [shlex.split(linha) for linha in linhas]
    if not campos or campos[0] not in (["E3PROGRAMA", "1"], ["E3PROGRAMA", "2"]):
        raise ValueError("versão de metadados densos desconhecida")
    if len(campos) != (7 if campos[0][1] == "1" else 9) or campos[-1] != ["fim"]:
        raise ValueError("campos de metadados densos incompletos ou extras")
    parametros = MOE.argumentos_gerador(forma)
    if campos[1] != ["modo", "x1bf16"] or campos[2] != ["forma", *(str(valor) for valor in parametros[1:])]:
        raise ValueError("modo/forma dos metadados densos divergentes")
    if campos[3] != ["fontes", fontes]:
        raise ValueError("fontes dos metadados densos divergentes")
    caminhos = []
    for indice, nome in ((4, "xclbin"), (5, "instrucoes")):
        campo = campos[indice]
        if len(campo) != 4 or campo[0] != nome:
            raise ValueError("campo de artefato denso inválido")
        caminho = caminho_local_contrato(campo[1])
        tamanho = caminho.stat().st_size
        if tamanho <= 0 or tamanho != int(campo[2]) or (nome == "instrucoes" and tamanho % 4):
            raise ValueError("tamanho de artefato denso divergente")
        if MOE.SHA256_arquivo(caminho) != campo[3]:
            raise ValueError("hash de artefato denso divergente")
        caminhos.append(campo[1])
    return linhas, caminhos


def texto_metadados_HOST(texto, forma, fontes):
    """Emite v2 somente após conferir binários e usos HOST do IR preservado.

    @param texto: contrato v1/v2 com os caminhos reais, conservados literalmente
    @param forma: forma densa esperada
    @param fontes: identidade do gerador/microkernels conferida pela receita
    @return: par texto v2, evidência de contagens/identidade do IR
    @throws ValueError: integridade, lowering ou contrato incompatível
    @llmdoc A declaração se vincula no mesmo .e3 a modo/fontes/forma, xclbin,
        instruções e IR reais. Novo UUID/timestamp requer metadados novos, não
        pinos ou recompilação do consumidor C++. Não altera xclbin/instruções.
    """
    linhas, caminhos = conferir_metadados_densos(texto, forma, fontes)
    binario = PureWindowsPath(caminhos[0]) if PureWindowsPath(caminhos[0]).drive else Path(caminhos[0])
    IR_texto = str(binario.with_suffix(".prj") / "npu_dma_lowered.mlir")
    IR = caminho_local_contrato(IR_texto)
    dados = IR.read_bytes()
    contagens = atestar_usos_HOST(dados.decode("utf-8"))
    resumo = hashlib.sha256(dados).hexdigest()
    IR_citado = '"' + IR_texto.replace("\\", "\\\\").replace('"', '\\"') + '"'
    contrato = ["E3PROGRAMA 2", *linhas[1:6],
                'usos_HOST "primeiros3_address_patch_v1" 3 0 1 2',
                f"IR_HOST {IR_citado} {len(dados)} {resumo}", "fim"]
    emitido = "\n".join(contrato) + "\n"
    if linhas[0] == "E3PROGRAMA 2" and texto != emitido:
        raise ValueError("contrato v2 não corresponde aos usos HOST/IR reais")
    return emitido, {"IR_HOST": IR_texto, "SHA256_IR": resumo, "patches_HOST": contagens}


def atestar_metadados_densos(plano, gerador, origem, destino):
    """Reemite somente contratos densos em diretório novo, sem SDK/compilação.

    @param plano: formas/divisões esperadas da receita
    @param gerador: fontes canônicas usadas para a identidade, somente leitura
    @param origem: diretório dos contratos/binários/IR já produzidos
    @param destino: diretório novo de metadados, sem cópia dos binários
    @return: None
    @throws Exception: destino existente, fonte/contrato/IR divergente ou erro de escrita
    @llmdoc Prepara todas as atestações antes de criar saída. Os caminhos dos
        binários e IR continuam apontando ao acervo anterior; não gera MLIR,
        importa SDK, compila, transfere ou toca hardware.
    """
    if destino.exists():
        raise FileExistsError(f"destino já existe; sem sobrescrita: {destino}")
    fontes = MOE.identidade_fontes(gerador)
    textos, provas = {}, {}
    for nome, registro in plano["formas"].items():
        anterior = (origem / nome).read_text(encoding="utf-8")
        textos[nome], provas[nome] = texto_metadados_HOST(anterior, registro["forma"], fontes)
    destino.mkdir(parents=True, exist_ok=False)
    gravar_novo(destino / "plano_densas.json", json.dumps(dict(plano, fontes=fontes), ensure_ascii=False, indent=2) + "\n")
    resumos = {nome: gravar_novo(destino / nome, texto) for nome, texto in textos.items()}
    gravar_novo(destino / "recibo_atestacao_HOST.json", json.dumps(
        {"acao": "atestar", "fontes_E3": fontes, "contratos_SHA256": resumos, "provas": provas,
         "SDK_importado": False, "binarios_alterados": False, "hardware": False}, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps({"acao": "atestar", "formas": len(textos), "destino": str(destino)}, ensure_ascii=False))


def configurar_ambiente_compilacao():
    """Configura ferramentas no próprio Python Windows, antes de importar o SDK.

    @return: dict com ambiente efetivo e ferramentas conferidas no disco
    @throws FileNotFoundError: ferramenta ou diretório do SDK ausente
    @llmdoc Respeita variáveis já definidas pelo usuário (`MLIR_AIE_REPO`, `AIECC_PATH`, `AIE_XCLBINUTIL`,
        `PEANO_INSTALL_DIR`); só deriva padrões de `MLIR_AIE_REPO` quando alguma estiver ausente. PCH desativado
        evita o subprocesso de prazo 120 s; jobs1 serializa objetos e aiecc.
    """
    exigir_windows()
    mlir_aie_env = os.environ.get("MLIR_AIE_REPO", "").strip()
    if not mlir_aie_env:
        raise FileNotFoundError(
            "MLIR_AIE_REPO is not set: point MLIR_AIE_REPO to your local AMD mlir-aie checkout "
            "(containing ironenv/Lib/site-packages and aie_kernels)."
        )
    repo_aie = Path(mlir_aie_env)
    pacote = repo_aie / "ironenv" / "Lib" / "site-packages"
    aiecc = Path(os.environ.get("AIECC_PATH", "").strip() or (pacote / "mlir_aie/bin/aiecc.exe"))
    xclbinutil = Path(os.environ.get("AIE_XCLBINUTIL", "").strip() or r"C:\Xilinx\XRT\xclbinutil.exe")
    peano = Path(os.environ.get("PEANO_INSTALL_DIR", "").strip() or (pacote / "llvm-aie"))
    xrt_dir = xclbinutil.parent
    mlir_bin = aiecc.parent
    mlir_lib = mlir_bin.parent / "lib"
    prefixos = [xrt_dir, mlir_bin, mlir_lib, xrt_dir / "lib"]
    ambiente = {
        "PEANO_INSTALL_DIR": str(peano),
        "AIECC_PATH": str(aiecc),
        "AIE_XCLBINUTIL": str(xclbinutil),
        "MLIR_AIE_REPO": str(repo_aie),
        "AIE_KERNEL_PCH": os.environ.get("AIE_KERNEL_PCH", "0"),
        "AIE_KERNEL_COMPILE_JOBS": os.environ.get("AIE_KERNEL_COMPILE_JOBS", "1"),
        "AIECC_JOBS": os.environ.get("AIECC_JOBS", "1"),
    }
    ferramentas = [aiecc, xclbinutil, peano / "bin" / "clang++.exe"]
    for caminho in [repo_aie, *ferramentas, *[p for p in prefixos if p != xrt_dir / "lib"]]:
        if not caminho.exists():
            raise FileNotFoundError(f"IRON/XRT toolchain path not found: {caminho}")
    os.environ.update(ambiente)
    existentes = [str(p) for p in prefixos if p.exists()]
    os.environ["PATH"] = ";".join([*existentes, os.environ.get("PATH", "")])
    return dict(ambiente, PATH=os.environ["PATH"], ferramentas=[str(p) for p in ferramentas])


def compilar_forma_densa(modulo, forma, destino):
    """Materializa MLIR, compila objetos e só depois baixa para xclbin/instruções.

    @param modulo: gerador canônico carregado de cópia isolada
    @param forma: especialização exata x1bf16 da projeção
    @param destino: diretório novo da forma
    @return: par Path xclbin, Path instruções reais
    @throws Exception: geração, compilação ou saída incompleta
    @llmdoc Reusa os estágios do SDK instalado: generate_mlir e _build_kernels,
        com cache de objetos por conteúdo. Não chama CallableDesign.compile nem
        seu callback paralelo que cancela aiecc se o objeto falhar. O estágio2
        usa device=None/build_link_files=None; sem runtime ou temporizador externo.
        Intermediários e IR ficam preservados inclusive na falha.
    """
    from aie.utils.compile.utils import compile_mlir_module
    nome = modulo.nome_artefato(*MOE.argumentos_gerador(forma))
    trabalho = destino / f"{nome}.prj"
    trabalho.mkdir(parents=True, exist_ok=False)
    programa = modulo.montar(*MOE.argumentos_gerador(forma))
    compilavel = programa.compilable
    MLIR = compilavel.generate_mlir()
    texto = MLIR.operation.get_asm(enable_debug_info=True)
    gravar_novo(trabalho / "gerado.mlir", texto)
    gerado = compilavel._generated
    compilavel._build_kernels(trabalho, gerado.external_kernels, {}, gerado.devices)
    xclbin, instrucoes = destino / f"{nome}.xclbin", destino / f"{nome}.bin"
    compile_mlir_module(texto, insts_path=instrucoes, xclbin_path=xclbin,
                        work_dir=trabalho, options=[*compilavel.aiecc_flags, "--dump-intermediates", "--nthreads=1"],
                        use_chess=False, device=None, build_link_files=None, verbose=True)
    if not xclbin.is_file() or not instrucoes.is_file():
        raise RuntimeError(f"compilação sem ambos os artefatos finais: {destino}")
    return xclbin, instrucoes


def montar_densas(plano, gerador, destino, compilar):
    """Compila ou confere contratos densos pelo montador existente, sem executar NPU.

    @param plano: formas e divisões produzidas por planejar
    @param gerador: caminho da cópia isolada de gemm_e3_npu.py e seus microkernels
    @param destino: pasta nativa nova ao compilar, existente ao verificar
    @param compilar: True para compilar; False apenas confere plano e hashes
    @return: None
    @throws Exception: plataforma, identidade, plano, compilação ou contrato divergente
    @llmdoc Não fabrica CSR: adapta somente o mapa de formas para a API montar.
        Reusa o texto E3PROGRAMA1 como base e emite v2 após atestar usos HOST
        no lowering; verificar aceita v1 legado e confere integralmente v2.
        O recibo final só existe após todas as formas; falha preserva parcial.
        Seleção NPU2/8 colunas é estática, antes da compilação; não consulta device.
    """
    exigir_windows()
    if compilar:
        validar_destino(str(destino))
    else:
        caminho = PureWindowsPath(str(destino))
        if str(destino).startswith(("\\\\", "//")) or not caminho.is_absolute() or len(caminho.drive) != 2:
            raise ValueError("verificar exige diretório absoluto com unidade nativa")
        if not destino.is_dir():
            raise FileNotFoundError(f"diretório de contratos ausente: {destino}")
    fontes = MOE.identidade_fontes(gerador)
    plano_identificado = dict(plano, fontes=fontes)
    texto_plano = json.dumps(plano_identificado, ensure_ascii=False, indent=2) + "\n"
    if compilar:
        ambiente = configurar_ambiente_compilacao()
        destino.mkdir(parents=True, exist_ok=False)
        gravar_novo(destino / "ambiente_compilacao.json", json.dumps(ambiente, ensure_ascii=False, indent=2) + "\n")
        gravar_novo(destino / "plano_densas.json", texto_plano)
        import aie.iron as iron
        from aie.iron.device import from_name
        iron.set_current_device(from_name("npu2", n_cols=8))
        logging.basicConfig(level=logging.DEBUG)
    elif (destino / "plano_densas.json").read_text(encoding="utf-8") != texto_plano:
        raise ValueError("plano denso existente diverge de formas, divisões ou fontes")
    programas = {nome: registro["forma"] for nome, registro in plano["formas"].items()}
    if compilar:
        modulo = MOE.carregar_gerador(gerador)
        for nome, forma in programas.items():
            xclbin, instrucoes = compilar_forma_densa(modulo, forma, destino / nome.removesuffix(".e3"))
            texto, _ = texto_metadados_HOST(MOE.texto_metadados(forma, fontes, xclbin, instrucoes), forma, fontes)
            MOE.gravar_sem_sobrescrever(destino / nome, texto)
    else:
        for nome, forma in programas.items():
            texto = (destino / nome).read_text(encoding="utf-8")
            conferir_metadados_densos(texto, forma, fontes)
            if texto.startswith("E3PROGRAMA 2\n"):
                texto_metadados_HOST(texto, forma, fontes)
    if compilar:
        recibo = {"acao": "compilar", "fontes_E3": fontes, "formas": list(programas),
                  "gerador_densa_sha256": MOE.SHA256_arquivo(Path(__file__).resolve()),
                  "gerador_MoE_sha256": MOE.SHA256_arquivo(Path(MOE.__file__).resolve()),
                  "contratos_sha256": {nome: MOE.SHA256_arquivo(destino / nome) for nome in programas},
                  "hardware_executado": False, "guarda_E3_alterada": False}
        gravar_novo(destino / "recibo_compilacao_densas.json",
                    json.dumps(recibo, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps({"acao": "compilar" if compilar else "verificar", "formas": len(programas),
                      "fontes_E3": fontes, "destino": str(destino)}, ensure_ascii=False))


def principal():
    """CLI: listar, gerar MLIR, compilar, verificar ou atestar metadados densos.

    @return: None
    @throws ValueError: argumento, divisão, K sem forma ou destino inválido
    @throws FileExistsError: destino existente
    @throws Exception: erro do SDK na geração, sem retry
    @llmdoc Gerar cria o diretório depois do MLIR em memória. Compilar exige saída
        nova e preserva parcial em falha; verificar só lê. Arquivos em modo "x";
        recibos finais não são emitidos para compilação incompleta.
    """
    analisador = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    analisador.add_argument("acao", choices=("listar", "gerar", "compilar", "verificar", "atestar"))
    analisador.add_argument("--projecoes", nargs="+", default=list(PROJECOES), choices=list(PROJECOES))
    analisador.add_argument("--M", nargs="+", type=int, default=list(M_PADRAO), dest="valores_M")
    analisador.add_argument("--canais-npu", action="append", default=[], metavar="PROJECAO=CANAIS",
                            help="sobrepõe a divisão padrão de uma projeção")
    analisador.add_argument("--gerador", help="cópia isolada de gemm_e3_npu.py (exceto listar)")
    analisador.add_argument("--destino", help="pasta nova; nativa Windows exceto atestar, existente em verificar")
    analisador.add_argument("--origem", help="pasta dos contratos existentes, somente em atestar")
    argumentos = analisador.parse_args()
    if argumentos.acao != "atestar" and argumentos.origem:
        raise ValueError("--origem só é aceito em atestar")
    canais = {}
    for item in argumentos.canais_npu:
        projecao, separador, valor = item.partition("=")
        if not separador or projecao not in PROJECOES or projecao in canais:
            raise ValueError(f"--canais-npu inválido ou repetido: {item}")
        canais[projecao] = int(valor)
    plano = planejar(argumentos.projecoes, argumentos.valores_M, canais)
    if argumentos.acao == "listar":
        if argumentos.gerador or argumentos.destino:
            raise ValueError("listar não aceita --gerador/--destino")
        print(json.dumps(plano, ensure_ascii=False, indent=2))
        return
    if not argumentos.gerador or not argumentos.destino:
        raise ValueError(f"{argumentos.acao} exige --gerador e --destino")
    if argumentos.acao == "atestar":
        if not argumentos.origem:
            raise ValueError("atestar exige --origem dos contratos reais")
        atestar_metadados_densos(plano, Path(argumentos.gerador).resolve(),
                                Path(argumentos.origem).resolve(), Path(argumentos.destino).resolve())
        return
    if argumentos.acao in ("compilar", "verificar"):
        montar_densas(plano, Path(argumentos.gerador).resolve(), Path(argumentos.destino),
                      argumentos.acao == "compilar")
        return
    validar_destino(argumentos.destino)
    exigir_windows()
    gerador = Path(argumentos.gerador).resolve()
    recibo = {"acao": "gerar", "somente_MLIR": True, "compile_chamado": False, "argv": sys.argv,
              "gerador_densa_sha256": MOE.SHA256_arquivo(Path(__file__).resolve()),
              "gerador_MoE_sha256": MOE.SHA256_arquivo(Path(MOE.__file__).resolve()),
              "gemm_e3_npu_sha256": MOE.SHA256_arquivo(gerador),
              "fontes_E3": MOE.identidade_fontes(gerador)}
    textos = gerar_MLIR(plano, gerador)
    texto_plano = json.dumps(plano, ensure_ascii=False, indent=2) + "\n"
    destino = Path(argumentos.destino)
    destino.mkdir(parents=True, exist_ok=False)
    arquivos = {"plano_densas.json": gravar_novo(destino / "plano_densas.json", texto_plano)}
    for nome, texto in textos.items():
        arquivos[f"{nome}.mlir"] = gravar_novo(destino / f"{nome}.mlir", texto)
    recibo["arquivos_sha256"] = arquivos
    gravar_novo(destino / "recibo_densas.json", json.dumps(recibo, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps({"acao": "gerar", "formas": len(textos), "destino": str(destino)}, ensure_ascii=False))


if __name__ == "__main__":
    principal()
