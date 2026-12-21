"""Extração de texto de arquivos anexados no chat (texto, código-fonte e PDF).

Responsabilidades:
- Decodificar e validar uploads enviados em JSON (`nome`, `conteudo_base64`, `tipo_mime`) à rota
  `POST /api/anexos/extrair`, impondo limite explícito de tamanho bruto e de texto extraído.
- Extrair texto de PDFs página por página usando `pypdf` (primário), com fallback para `pdftotext` e
  um extrator puro-Python para PDFs simples quando o ambiente de teste não tiver `pypdf` instalado.
- Decodificar arquivos de texto e código (UTF-8 com ou sem BOM, UTF-16, CP1252/Latin-1), recusando
  explicitamente binários não suportados (HTTP 415) e PDFs protegidos ou sem texto extraível (HTTP 422).

@package napkin.server.nucleo.anexos
@llmdoc Módulo isolado sem dependência de GPU, motor ou rede. Toda falha de validação ou extração lança
        `ErroAnexo` com `status` HTTP e `mensagem` explícita em inglês (texto mostrado no chat público), nunca
        devolvendo fallback silencioso.
"""

from __future__ import annotations

import base64
import binascii
import io
import os
import re
import shutil
import subprocess
import tempfile
import zlib

LIMITE_ANEXO_BYTES = 25 * 1024 * 1024
LIMITE_TEXTO_CARACTERES = 400_000
LIMITE_DESCOMPRESSAO_STREAM_BYTES = 16 * 1024 * 1024
LIMITE_ACUMULO_EXTRATOR = LIMITE_TEXTO_CARACTERES + 4_096

NOMES_CODIGO_EXATOS = {
    "dockerfile": "dockerfile",
    "makefile": "makefile",
    ".env": "dotenv",
    ".gitignore": "ini",
    ".editorconfig": "ini",
}

EXTENSOES_CODIGO = {
    ".py": "python", ".pyw": "python",
    ".js": "javascript", ".mjs": "javascript", ".cjs": "javascript",
    ".ts": "typescript", ".tsx": "tsx", ".jsx": "jsx",
    ".php": "php", ".phtml": "php",
    ".c": "c", ".h": "c", ".cpp": "cpp", ".cc": "cpp", ".cxx": "cpp", ".hpp": "cpp", ".hh": "cpp",
    ".cu": "cpp", ".hip": "cpp",
    ".rs": "rust", ".go": "go", ".java": "java", ".kt": "kotlin", ".cs": "csharp", ".rb": "ruby",
    ".sh": "bash", ".bash": "bash", ".zsh": "bash", ".ps1": "powershell", ".bat": "bat", ".cmd": "bat",
    ".sql": "sql", ".html": "html", ".htm": "html", ".css": "css", ".scss": "scss", ".xml": "xml",
    ".json": "json", ".jsonl": "json", ".yaml": "yaml", ".yml": "yaml", ".toml": "toml",
    ".ini": "ini", ".conf": "ini", ".cfg": "ini", ".env": "dotenv",
    ".md": "markdown", ".markdown": "markdown", ".csv": "csv", ".tsv": "tsv",
    ".diff": "diff", ".patch": "diff",
}

EXTENSOES_BINARIAS_BLOQUEADAS = {
    ".png", ".jpg", ".jpeg", ".gif", ".webp", ".bmp", ".ico", ".tiff", ".avif",
    ".mp3", ".wav", ".ogg", ".flac", ".m4a", ".mp4", ".webm", ".mkv", ".avi", ".mov",
    ".zip", ".rar", ".7z", ".tar", ".gz", ".bz2", ".xz", ".zst",
    ".exe", ".dll", ".so", ".dylib", ".bin", ".obj", ".o", ".lib", ".a", ".hsaco",
    ".safetensors", ".pt", ".pth", ".gguf", ".onnx", ".sqlite", ".db",
    ".doc", ".docx", ".xls", ".xlsx", ".ppt", ".pptx", ".odt", ".ods",
}


class ErroAnexo(Exception):
    """Erro explícito de validação ou extração de anexo, com status HTTP correspondente.

    @llmdoc Traduzido diretamente para `{"erro": erro.mensagem}` na rota `POST /api/anexos/extrair`, que sai como
            `{"error": ...}` pela conversão das chaves públicas (`chaves_api`).
    """

    def __init__(self, status: int, mensagem: str) -> None:
        """Inicializa o erro com código HTTP e descrição legível.

        @param status Código HTTP (400, 413, 415 ou 422).
        @param mensagem Mensagem explicativa em inglês.
        @return None
        @llmdoc Preserva a mensagem também como texto padrão da exceção.
        """
        super().__init__(mensagem)
        self.status = status
        self.mensagem = mensagem


def sanitizar_nome_arquivo(nome: str) -> str:
    """Normaliza o nome do arquivo enviado, removendo diretórios e caracteres de controle.

    @param nome Nome original informado pelo cliente.
    @return Nome base seguro e não vazio.
    @throws ErroAnexo HTTP 400 se o nome estiver vazio ou inválido.
    @llmdoc Nunca usa o nome recebido para abrir caminhos no disco; serve apenas para classificação e rótulo.
    """
    if not isinstance(nome, str) or not nome.strip():
        raise ErroAnexo(400, "missing file name")
    limpo = nome.replace("\\", "/").split("/")[-1]
    limpo = "".join(c for c in limpo if ord(c) >= 32 and c != "\x7f").strip()
    if not limpo or limpo in (".", ".."):
        raise ErroAnexo(400, "invalid file name")
    return limpo[:240]


def _decodificar_base64(conteudo_base64: str) -> bytes:
    """Decodifica o payload em base64 (aceitando prefixo `data:...;base64,`) respeitando o limite de bytes.

    @param conteudo_base64 Texto base64 enviado no JSON.
    @return Bytes decodificados do arquivo.
    @throws ErroAnexo HTTP 400 em base64 inválido ou HTTP 413 acima de `LIMITE_ANEXO_BYTES`.
    @llmdoc Verifica o tamanho estimado antes da decodificação para evitar alocação desnecessária.
    """
    if not isinstance(conteudo_base64, str) or not conteudo_base64.strip():
        raise ErroAnexo(400, "missing file content")
    texto = conteudo_base64.strip()
    if texto.startswith("data:") and "," in texto[:256]:
        texto = texto.split(",", 1)[1].strip()
    limite_b64 = ((LIMITE_ANEXO_BYTES + 2) // 3) * 4 + 1024
    if len(texto) > limite_b64:
        raise ErroAnexo(413, f"file exceeds the {LIMITE_ANEXO_BYTES // (1024 * 1024)} MiB limit")
    try:
        dados = base64.b64decode(texto, validate=True)
    except (binascii.Error, ValueError) as erro:
        raise ErroAnexo(400, f"invalid base64: {erro}") from erro
    if not dados:
        raise ErroAnexo(422, "empty file")
    if len(dados) > LIMITE_ANEXO_BYTES:
        raise ErroAnexo(413, f"file exceeds the {LIMITE_ANEXO_BYTES // (1024 * 1024)} MiB limit")
    return dados


def _extrair_pdf_pypdf(dados: bytes) -> tuple[str, int]:
    """Extrai o texto de um PDF página por página usando `pypdf.PdfReader`.

    @param dados Bytes brutos do arquivo PDF.
    @return Tupla `(texto_extraido, numero_paginas)`.
    @throws ErroAnexo HTTP 422 se o PDF estiver criptografado ou corrompido.
    @llmdoc Importa `pypdf` sob demanda para não quebrar ambientes mínimos sem a biblioteca instalada.
    """
    import pypdf  # noqa: PLC0415

    try:
        leitor = pypdf.PdfReader(io.BytesIO(dados))
    except Exception as erro:
        raise ErroAnexo(422, f"could not read the PDF: {erro}") from erro
    if leitor.is_encrypted:
        try:
            if not leitor.decrypt(""):
                raise ErroAnexo(422, "password-protected PDF; remove the protection before sending")
        except ErroAnexo:
            raise
        except Exception as erro:
            raise ErroAnexo(422, "password-protected PDF; remove the protection before sending") from erro
    try:
        paginas = len(leitor.pages)
    except Exception as erro:
        raise ErroAnexo(422, f"invalid PDF page structure: {erro}") from erro
    partes: list[str] = []
    acumulado = 0
    for indice in range(1, paginas + 1):
        try:
            pagina = leitor.pages[indice - 1]
            trecho = (pagina.extract_text() or "").strip()
        except Exception as erro:
            raise ErroAnexo(422, f"failed to extract text from PDF page {indice}: {erro}") from erro
        if trecho:
            bloco = f"--- Page {indice} ---\n{trecho}" if paginas > 1 else trecho
            partes.append(bloco)
            acumulado += len(bloco) + 2
            if acumulado > LIMITE_ACUMULO_EXTRATOR:
                break
    return "\n\n".join(partes), paginas


def _extrair_pdf_pdftotext(dados: bytes) -> tuple[str, int] | None:
    """Tenta extrair texto de um PDF via binário `pdftotext` (poppler), quando disponível no sistema.

    @param dados Bytes brutos do arquivo PDF.
    @return Tupla `(texto_extraido, numero_paginas)` ou None se `pdftotext` não estiver instalado.
    @throws ErroAnexo HTTP 422 se o binário retornar erro explícito de leitura do PDF.
    @llmdoc Usa arquivo temporário fechado antes da chamada (compatível com Windows e Linux) com timeout fixo.
    """
    executavel = shutil.which("pdftotext")
    if not executavel:
        return None
    caminho_tmp = None
    try:
        with tempfile.NamedTemporaryFile(suffix=".pdf", delete=False) as arq:
            arq.write(dados)
            caminho_tmp = arq.name
        limite_bytes = LIMITE_ACUMULO_EXTRATOR * 4
        proc = subprocess.Popen(
            [executavel, "-enc", "UTF-8", caminho_tmp, "-"],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        try:
            assert proc.stdout is not None and proc.stderr is not None
            pedacos_stdout = bytearray()
            estourou = False
            while True:
                bloco = proc.stdout.read(65536)
                if not bloco:
                    break
                pedacos_stdout.extend(bloco)
                if len(pedacos_stdout) > limite_bytes:
                    estourou = True
                    proc.terminate()
                    break
            stderr_bytes = proc.stderr.read(8192)
            proc.wait(timeout=30)
        except subprocess.TimeoutExpired as erro:
            proc.kill()
            proc.wait(timeout=5)
            raise ErroAnexo(422, "timed out extracting the PDF with pdftotext") from erro
        if not estourou and proc.returncode != 0:
            detalhe = stderr_bytes.decode("utf-8", errors="replace").strip()
            raise ErroAnexo(422, f"failed to extract the PDF with pdftotext: {detalhe or proc.returncode}")
        texto_bruto = bytes(pedacos_stdout[:limite_bytes]).decode("utf-8", errors="replace")
        paginas_brutas = [p.strip() for p in texto_bruto.split("\x0c")]
        if paginas_brutas and not paginas_brutas[-1]:
            paginas_brutas.pop()
        paginas = max(1, len(paginas_brutas))
        partes = [
            f"--- Page {i} ---\n{t}" if paginas > 1 else t
            for i, t in enumerate(paginas_brutas, start=1)
            if t
        ]
        return "\n\n".join(partes), paginas
    finally:
        if caminho_tmp and os.path.exists(caminho_tmp):
            try:
                os.unlink(caminho_tmp)
            except OSError:
                pass


def _desescapar_string_pdf(bruto: bytes) -> str:
    """Decodifica uma literal string PDF `(...)` para texto Python.

    @param bruto Bytes internos entre parênteses.
    @return Texto decodificado.
    @llmdoc Suporta escapes básicos (`\\n`, `\\r`, `\\t`, `\\(`, `\\)`, `\\\\` e octais) e UTF-16BE com BOM.
    """
    saida = bytearray()
    i = 0
    n = len(bruto)
    escapes = {ord("n"): 10, ord("r"): 13, ord("t"): 9, ord("b"): 8, ord("f"): 12}
    while i < n:
        b = bruto[i]
        if b == 92 and i + 1 < n:
            prox = bruto[i + 1]
            if prox in escapes:
                saida.append(escapes[prox])
                i += 2
            elif 48 <= prox <= 55:
                octal = bytes([prox])
                i += 2
                for _ in range(2):
                    if i < n and 48 <= bruto[i] <= 55:
                        octal += bytes([bruto[i]])
                        i += 1
                    else:
                        break
                saida.append(int(octal, 8) & 0xFF)
            elif prox in (10, 13):
                i += 2
                if prox == 13 and i < n and bruto[i] == 10:
                    i += 1
            else:
                saida.append(prox)
                i += 2
        else:
            saida.append(b)
            i += 1
    if saida.startswith(b"\xfe\xff"):
        return bytes(saida[2:]).decode("utf-16-be", errors="replace")
    return bytes(saida).decode("latin-1", errors="replace")


def _extrair_operadores_texto_pdf(fluxo: bytes) -> list[str]:
    """Extrai fragmentos de operadores `Tj` e `TJ` de um content stream PDF descomprimido.

    @param fluxo Bytes do stream de conteúdo da página.
    @return Lista de trechos extraídos em ordem de aparição.
    @llmdoc Fallback puro-Python para PDFs simples quando `pypdf` e `pdftotext` não estão disponíveis.
    """
    trechos: list[str] = []
    for bloco in re.findall(rb"BT(.*?)ET", fluxo, flags=re.DOTALL):
        linhas_bloco: list[str] = []
        i = 0
        n = len(bloco)
        while i < n:
            if bloco[i] == 40:  # '('
                profundidade = 1
                i += 1
                inicio = i
                while i < n and profundidade > 0:
                    if bloco[i] == 92:
                        i += 2
                        continue
                    if bloco[i] == 40:
                        profundidade += 1
                    elif bloco[i] == 41:
                        profundidade -= 1
                    i += 1
                if profundidade == 0:
                    linhas_bloco.append(_desescapar_string_pdf(bloco[inicio:i - 1]))
            else:
                i += 1
        junto = "".join(linhas_bloco).strip()
        if junto:
            trechos.append(junto)
    return trechos


def _extrair_pdf_puro_python(dados: bytes) -> tuple[str, int]:
    """Extrator de contingência em Python puro para PDFs sem `pypdf` nem `pdftotext`.

    @param dados Bytes brutos do arquivo PDF.
    @return Tupla `(texto_extraido, numero_paginas)`.
    @throws ErroAnexo HTTP 422 se o PDF estiver criptografado ou não puder ser interpretado.
    @llmdoc Lê streams `FlateDecode` e não comprimidos; usado apenas quando `pypdf` não está instalado.
    """
    if b"/Encrypt" in dados:
        raise ErroAnexo(422, "password-protected PDF; remove the protection before sending")
    paginas = max(1, len(re.findall(rb"/Type\s*/Page\b", dados)))
    trechos: list[str] = []
    acumulado = 0
    for m in re.finditer(rb"stream\r?\n(.*?)\r?\nendstream", dados, flags=re.DOTALL):
        corpo = m.group(1)
        try:
            descompressor = zlib.decompressobj()
            descomprimido = descompressor.decompress(corpo, LIMITE_DESCOMPRESSAO_STREAM_BYTES)
        except zlib.error:
            descomprimido = corpo[:LIMITE_DESCOMPRESSAO_STREAM_BYTES]
        if b"BT" in descomprimido and (b"Tj" in descomprimido or b"TJ" in descomprimido):
            novos = _extrair_operadores_texto_pdf(descomprimido)
            trechos.extend(novos)
            acumulado += sum(len(t) + 1 for t in novos)
            if acumulado > LIMITE_ACUMULO_EXTRATOR:
                break
    return "\n".join(trechos).strip(), paginas


def _extrair_pdf(dados: bytes) -> tuple[str, int, str]:
    """Extrai texto de um PDF escolhendo o melhor extrator disponível no ambiente.

    @param dados Bytes brutos do PDF (já conferidos não vazios).
    @return Tupla `(texto, paginas, nome_extrator)`.
    @throws ErroAnexo HTTP 422 se o arquivo não for PDF válido, estiver protegido ou sem texto extraível.
    @llmdoc Ordem explícita: `pypdf` -> `pdftotext` -> extrator puro-Python; nunca silencia PDF sem texto.
    """
    if not dados.lstrip().startswith(b"%PDF-"):
        raise ErroAnexo(422, "file with the .pdf extension has no valid PDF signature")
    try:
        texto, paginas = _extrair_pdf_pypdf(dados)
        extrator = "pypdf"
    except ImportError:
        resultado_cli = _extrair_pdf_pdftotext(dados)
        if resultado_cli is not None:
            texto, paginas = resultado_cli
            extrator = "pdftotext"
        else:
            texto, paginas = _extrair_pdf_puro_python(dados)
            extrator = "interno"
    if not texto.strip():
        raise ErroAnexo(422, "PDF without extractable text (it may be a scanned image document)")
    return texto, paginas, extrator


def _decodificar_texto(dados: bytes) -> str:
    """Decodifica bytes de um arquivo de texto ou código, rejeitando conteúdo binário.

    @param dados Bytes brutos do arquivo.
    @return Texto decodificado com quebras de linha normalizadas para `\\n`.
    @throws ErroAnexo HTTP 415 se os bytes forem binários não suportados.
    @llmdoc Aceita UTF-8 (com/sem BOM), UTF-16 com BOM e fallback CP1252/Latin-1 após barrar bytes nulos/controle.
    """
    if dados.startswith((b"\xff\xfe", b"\xfe\xff")):
        try:
            texto = dados.decode("utf-16")
        except UnicodeDecodeError as erro:
            raise ErroAnexo(415, f"unreadable UTF-16 file: {erro}") from erro
    else:
        if b"\x00" in dados:
            raise ErroAnexo(415, "unsupported binary file; send text, source code or PDF files")
        try:
            texto = dados.decode("utf-8-sig")
        except UnicodeDecodeError:
            amostra = dados[:8192]
            controles = sum(1 for b in amostra if b < 32 and b not in (9, 10, 13, 12))
            if amostra and (controles / len(amostra)) > 0.05:
                raise ErroAnexo(415, "unsupported binary file; send text, source code or PDF files")
            texto = dados.decode("cp1252", errors="replace")
    amostra_txt = texto[:8192]
    controles_txt = sum(1 for ch in amostra_txt if ord(ch) < 32 and ch not in ("\t", "\n", "\r", "\f"))
    if amostra_txt and (controles_txt / len(amostra_txt)) > 0.05:
        raise ErroAnexo(415, "unsupported binary file; send text, source code or PDF files")
    return texto.replace("\r\n", "\n").replace("\r", "\n")


def extrair_anexo(corpo: dict) -> dict:
    """Processa o payload JSON de `POST /api/anexos/extrair` e devolve texto e metadados.

    @param corpo Dicionário JSON contendo `nome`, `conteudo_base64` e opcionalmente `tipo_mime`.
    @return Dicionário com `nome`, `categoria`, `extensao`, `linguagem`, `tamanho_bytes`, `paginas`,
            `caracteres`, `caracteres_originais`, `truncado`, `tokens_estimados`, `extrator` e `texto`.
    @throws ErroAnexo Em payload inválido (400), arquivo grande (413), binário não suportado (415) ou
            PDF sem texto/corrompido/criptografado (422).
    @llmdoc Trunca apenas acima de `LIMITE_TEXTO_CARACTERES`, sempre sinalizando `truncado=True` e o total original.
    """
    if not isinstance(corpo, dict):
        raise ErroAnexo(400, "the JSON body must be an object with nome and conteudo_base64")
    nome = sanitizar_nome_arquivo(corpo.get("nome", ""))
    tipo_mime = str(corpo.get("tipo_mime") or "").strip().lower()
    dados = _decodificar_base64(corpo.get("conteudo_base64", ""))
    nome_min = nome.lower()
    extensao = os.path.splitext(nome)[1].lower()
    if not extensao and nome_min.startswith(".") and nome_min.count(".") == 1:
        extensao = nome_min
    eh_pdf = (extensao == ".pdf" or dados.lstrip().startswith(b"%PDF-"))
    if not eh_pdf and extensao in EXTENSOES_BINARIAS_BLOQUEADAS:
        raise ErroAnexo(415, f"unsupported extension {extensao}; send text, source code or PDF files")

    paginas: int | None = None
    linguagem = ""
    if eh_pdf:
        texto_bruto, paginas, extrator = _extrair_pdf(dados)
        categoria = "pdf"
        linguagem = "text"
    else:
        texto_bruto = _decodificar_texto(dados)
        if not texto_bruto.strip():
            raise ErroAnexo(422, "empty text file")
        extrator = "texto"
        if nome_min in NOMES_CODIGO_EXATOS:
            categoria = "codigo"
            linguagem = NOMES_CODIGO_EXATOS[nome_min]
        elif extensao in EXTENSOES_CODIGO:
            categoria = "codigo"
            linguagem = EXTENSOES_CODIGO[extensao]
        else:
            categoria = "texto"
            linguagem = ""

    caracteres_originais = len(texto_bruto)
    truncado = caracteres_originais > LIMITE_TEXTO_CARACTERES
    texto_final = texto_bruto[:LIMITE_TEXTO_CARACTERES] if truncado else texto_bruto
    return {
        "nome": nome,
        "categoria": categoria,
        "extensao": extensao,
        "linguagem": linguagem,
        "tamanho_bytes": len(dados),
        "paginas": paginas,
        "caracteres": len(texto_final),
        "caracteres_originais": caracteres_originais,
        "truncado": truncado,
        "tokens_estimados": max(1, (len(texto_final) + 3) // 4),
        "extrator": extrator,
        "texto": texto_final,
    }
