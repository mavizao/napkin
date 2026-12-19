"""Leitor Python das dimensões do modelo: a fonte é `kernels/native/gfx1151/dimensoes_modelo.h`, sem cópia dos valores.

Responsabilidades:
  - ler, no lugar da linha `#include "modelos/modelo_escolhido.h"` do cabeçalho, o arquivo de bases do modelo pedido
    (`modelos/<modelo>.h`), sem avaliar diretiva condicional nenhuma (a escolha por macro do lado C++ fica toda em
    `modelos/modelo_escolhido.h`, que este leitor não lê);
  - ler as instruções `inline constexpr int NOME = expressão;` do arquivo de bases (só inteiros literais) e as
    `inline constexpr int|uint64_t NOME = expressão;` do cabeçalho comum (as derivadas), na ordem em que aparecem,
    juntando as linhas de continuação até o `;`;
  - avaliar cada expressão só com inteiros (com ou sem sufixo `u`/`ull`), nomes já lidos, parênteses, `uint64_t(x)`,
    `+`, `-`, `*`, `/` e `%` (como no C++, truncando para zero), `&`, `&&` e comparações, sem `eval`;
  - conferir os `static_assert(expressão, "mensagem");` de coerência do cabeçalho, como o compilador confere, para um
    gerador não produzir artefatos de uma geometria que o C++ recusa;
  - expor o resultado do modelo do ambiente como `DIMENSOES` (dicionário somente leitura) e pela função
    `dimensao(nome)`, e qualquer modelo por `ler_dimensoes(modelo=…)` e `ler_modelo(…)`.

Escolha do modelo: o nome é o do Hugging Face em minúsculas, sem organização nem sufixo de quantização (por exemplo
`qwen3.8-flash-next` e `qwen4-35b-a3b`). O arquivo de bases é `modelos/<nome com . e - trocados por _>.h` e a macro é
`MK395_MODELO_` seguido desse nome de arquivo em maiúsculas. Sem modelo (nem parâmetro nem a variável de ambiente
`MK395_MODELO`), vale MODELO_PADRAO, o Qwen3.8-Flash-Next, que é o modelo do `#else` de `modelos/modelo_escolhido.h`
(o que o compilador toma sem macro). Quem chama pelo NAPKIN (`napkin programs`) sempre passa `MK395_MODELO`.

Uso nos geradores: `from modelo.dimensoes_modelo import dimensao` e `dimensao("OCULTO")`; para gerar as formas de
outro modelo, `MK395_MODELO=qwen4-35b-a3b` no ambiente do gerador. Quem roda fora do pacote (por exemplo um roteiro
copiado para outra pasta) passa o caminho do cabeçalho a `ler_dimensoes(caminho)`.

@package napkin.programas.gerador.modelo
@llmdoc Falha com ValueError (mensagem com o nome e a linha) em linha `constexpr`, `static_assert` ou diretiva fora
    da forma (qualquer `#if`, `#ifdef`, `#else` ou `#include` diferente do da escolha, no cabeçalho ou no arquivo de
    bases), expressão no arquivo de bases, nome repetido, nome desconhecido na expressão, divisão por zero, coerência
    violada, escolha ausente ou repetida no cabeçalho, nome de modelo fora da forma ou cabeçalho sem constantes; com
    OSError (FileNotFoundError com a lista dos arquivos de bases existentes) para modelo sem arquivo de bases; nunca
    devolve valor padrão. O formato das linhas está descrito no comentário de abertura do cabeçalho.
"""
import ast
import os
import re
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType

# Cabeçalho do próprio NAPKIN (`kernels/native/gfx1151`), o mesmo que o build compila: o gerador não guarda cópia.
CABECALHO = Path(__file__).resolve().parents[4] / "kernels" / "native" / "gfx1151" / "dimensoes_modelo.h"
# Variável de ambiente que escolhe o modelo de DIMENSOES (nome do modelo; ausente = MODELO_PADRAO).
VARIAVEL_MODELO = "MK395_MODELO"
PREFIXO_MACRO = "MK395_MODELO_"
# Modelo do `#else` de modelos/modelo_escolhido.h: o que o compilador toma sem macro e este leitor sem modelo.
MODELO_PADRAO = "qwen3.8-flash-next"
# Linha do cabeçalho que inclui a escolha por macro; o leitor lê no lugar dela o arquivo de bases do modelo pedido.
INCLUSAO_ESCOLHA = '#include "modelos/modelo_escolhido.h"'
# Instruções aceitas do cabeçalho: a constante (`int` ou `uint64_t`) e o static_assert de coerência, cada um podendo
# ocupar mais de uma linha até o `;`.
LINHA = re.compile(r"^inline constexpr (int|uint64_t) ([A-Z][A-Z0-9_]*) = ([^;]+);$")
COERENCIA = re.compile(r'^static_assert\((.+),\s*"([^"]*)"\);$')
LITERAL_INTEIRO = re.compile(r"^[0-9]+$")
# Sufixo de literal inteiro do C++ (`2ull`, `256u`), que o ast do Python não lê.
SUFIXO_LITERAL = re.compile(r"\b([0-9]+)(?:ull|ULL|ul|UL|ll|LL|u|U)\b")
# Faixa de cada tipo aceito, conferida no valor de cada constante.
FAIXA_TIPO = {"int": (-(2**31), 2**31 - 1), "uint64_t": (0, 2**64 - 1)}
NOME_MODELO = re.compile(r"^[a-z0-9]+(?:[.\-][a-z0-9]+)*$")


@dataclass(frozen=True)
class LeituraModelo:
    """Resultado da leitura do cabeçalho para um modelo.

    @llmdoc `dimensoes` tem as bases e as derivadas na ordem do arquivo (bases primeiro); `bases` são só os nomes do
        arquivo de bases, na ordem dele; `arquivo_bases` é o caminho relativo ao cabeçalho (`modelos/<modelo>.h`).
    """

    dimensoes: MappingProxyType
    bases: tuple
    arquivo_bases: str


def arquivo_do_modelo(nome: str) -> str:
    """Caminho, relativo ao cabeçalho, do arquivo de bases de um modelo.

    @param nome nome do modelo (por exemplo "qwen4-35b-a3b")
    @return "modelos/<nome com . e - trocados por _>.h"
    @throws ValueError nome fora da forma (minúsculas, dígitos, e `.` ou `-` entre eles)
    @llmdoc A convenção é a mesma do comentário de abertura do cabeçalho; não confere se o arquivo existe.
    """
    if type(nome) is not str or NOME_MODELO.match(nome) is None:
        raise ValueError(f"nome de modelo fora da forma: {nome!r}")
    return "modelos/" + re.sub(r"[.\-]", "_", nome) + ".h"


def macro_do_modelo(nome: str) -> str:
    """Macro de pré-processador que escolhe o arquivo de bases de um modelo.

    @param nome nome do modelo
    @return "MK395_MODELO_<NOME DO ARQUIVO EM MAIÚSCULAS>"
    @throws ValueError nome fora da forma
    @llmdoc Para o MODELO_PADRAO a macro também escolhe o modelo certo (cai no `#else` de modelo_escolhido.h), mas a
        receita de hoje não a passa.
    """
    return PREFIXO_MACRO + Path(arquivo_do_modelo(nome)).stem.upper()


def modelo_do_ambiente() -> str | None:
    """Modelo pedido pela variável de ambiente MK395_MODELO.

    @return nome do modelo, ou None com a variável ausente
    @throws ValueError variável presente e vazia (pedido ambíguo)
    @llmdoc Ausente quer dizer o MODELO_PADRAO; vazia é erro, para um `MK395_MODELO=` esquecido não virar
        o padrão em silêncio.
    """
    valor = os.environ.get(VARIAVEL_MODELO)
    if valor is None:
        return None
    if not valor:
        raise ValueError(f"{VARIAVEL_MODELO} definida e vazia")
    return valor


def _expressao_python(expressao: str, onde: str) -> ast.Expression:
    """Converte uma expressão inteira do C++ para o ast do Python.

    @param expressao texto da expressão C++
    @param onde arquivo:linha, para a mensagem
    @return nó `ast.Expression`
    @throws ValueError `||`, `!`, `?:` ou texto que o ast não lê
    @llmdoc Tira o sufixo de literal (`2ull`) e troca `&&` por `and`. O `&` do C++ tem precedência menor que a do
        `==`, ao contrário do Python; `_avaliar` recusa `&` sem parênteses dentro de comparação.
    """
    if "||" in expressao or "?" in expressao or re.search(r"!(?!=)", expressao):
        raise ValueError(f"{onde}: operador fora da forma (só &&, &, comparações e aritmética): {expressao}")
    texto = SUFIXO_LITERAL.sub(r"\1", expressao).replace("&&", " and ")
    try:
        return ast.parse(texto, mode="eval")
    except SyntaxError as erro:
        raise ValueError(f"{onde}: expressão fora da forma: {expressao}") from erro


def _avaliar(no: ast.AST, valores: dict[str, int], nome: str, texto: str = "") -> int:
    """Avalia um nó da expressão de uma constante ou de um static_assert.

    @param no nó do ast (modo eval) da expressão
    @param valores constantes já lidas
    @param nome constante ou arquivo:linha em leitura (só para a mensagem)
    @param texto texto já convertido da expressão, para conferir os parênteses do `&` dentro de comparação
    @return valor inteiro (comparação e `&&` valem 1 ou 0)
    @throws ValueError nó fora do conjunto permitido, nome desconhecido, divisão ou resto por zero, conversão
        `uint64_t` de negativo ou `&` sem parênteses dentro de comparação
    @llmdoc A divisão e o resto seguem o C++ (truncam para zero), não o `//` e o `%` do Python. `uint64_t(x)` só
        aceita x não negativo, e então não muda o valor.
    """
    if isinstance(no, ast.Expression):
        return _avaliar(no.body, valores, nome, texto)
    if isinstance(no, ast.Constant) and type(no.value) is int:
        return no.value
    if isinstance(no, ast.Name):
        if no.id not in valores:
            raise ValueError(f"{nome}: nome desconhecido {no.id}")
        return valores[no.id]
    if (isinstance(no, ast.Call) and isinstance(no.func, ast.Name) and no.func.id == "uint64_t"
            and len(no.args) == 1 and not no.keywords):
        valor = _avaliar(no.args[0], valores, nome, texto)
        if valor < 0:
            raise ValueError(f"{nome}: uint64_t de valor negativo ({valor})")
        return valor
    if isinstance(no, ast.UnaryOp) and isinstance(no.op, ast.USub):
        return -_avaliar(no.operand, valores, nome, texto)
    if isinstance(no, ast.BoolOp) and isinstance(no.op, ast.And):
        return int(all(_avaliar(v, valores, nome, texto) for v in no.values))
    if isinstance(no, ast.Compare) and len(no.ops) == 1:
        for lado in (no.left, no.comparators[0]):
            if (isinstance(lado, ast.BinOp) and isinstance(lado.op, ast.BitAnd)
                    and (lado.col_offset == 0 or texto[lado.col_offset - 1] != "(")):
                raise ValueError(f"{nome}: & sem parênteses dentro de comparação (a precedência do C++ é outra)")
        a = _avaliar(no.left, valores, nome, texto)
        b = _avaliar(no.comparators[0], valores, nome, texto)
        operacoes = {ast.Eq: a == b, ast.NotEq: a != b, ast.GtE: a >= b, ast.LtE: a <= b, ast.Gt: a > b,
                     ast.Lt: a < b}
        if type(no.ops[0]) in operacoes:
            return int(operacoes[type(no.ops[0])])
    if isinstance(no, ast.BinOp):
        a = _avaliar(no.left, valores, nome, texto)
        b = _avaliar(no.right, valores, nome, texto)
        if isinstance(no.op, ast.Add):
            return a + b
        if isinstance(no.op, ast.Sub):
            return a - b
        if isinstance(no.op, ast.Mult):
            return a * b
        if isinstance(no.op, ast.BitAnd):
            return a & b
        if isinstance(no.op, (ast.Div, ast.Mod)):
            if b == 0:
                raise ValueError(f"{nome}: divisão por zero")
            q = abs(a) // abs(b)
            q = q if (a >= 0) == (b >= 0) else -q
            return q if isinstance(no.op, ast.Div) else a - q * b
    raise ValueError(f"{nome}: expressão fora da forma ({ast.dump(no)})")


def _conferir_coerencia(instrucao: str, valores: dict[str, int], onde: str) -> None:
    """Confere um static_assert de coerência do cabeçalho com os valores já lidos.

    @param instrucao static_assert inteiro (linhas de continuação já juntadas), sem espaços nas pontas
    @param valores constantes já lidas
    @param onde arquivo:linha, para a mensagem
    @return None
    @throws ValueError instrução fora da forma `static_assert(expressão, "mensagem");` ou coerência violada (com a
        mensagem do próprio assert)
    @llmdoc Mesma conferência que o compilador faz, com as operações aceitas por `_avaliar`.
    """
    casado = COERENCIA.match(instrucao)
    if casado is None:
        raise ValueError(f"{onde}: static_assert fora da forma: {instrucao}")
    arvore = _expressao_python(casado.group(1), onde)
    texto = SUFIXO_LITERAL.sub(r"\1", casado.group(1)).replace("&&", " and ")
    if not _avaliar(arvore, valores, onde, texto):
        raise ValueError(f"{onde}: coerência violada ({casado.group(1)} é falso): {casado.group(2)}")


def _ler_constante(instrucao: str, valores: dict[str, int], onde: str, so_literal: bool) -> str:
    """Lê uma instrução `inline constexpr int|uint64_t NOME = expressão;` e guarda o valor.

    @param instrucao instrução inteira (linhas de continuação já juntadas)
    @param valores constantes já lidas (recebe a nova)
    @param onde arquivo:linha, para a mensagem
    @param so_literal True no arquivo de bases, que só aceita `int` com inteiro literal
    @return nome da constante lida
    @throws ValueError instrução fora da forma, expressão ou `uint64_t` no arquivo de bases, nome repetido, expressão
        inválida ou valor fora da faixa do tipo
    @llmdoc O arquivo de bases guarda só os valores do checkpoint; toda conta fica no cabeçalho comum.
    """
    casado = LINHA.match(instrucao.strip())
    if casado is None:
        raise ValueError(f"{onde}: linha constexpr fora da forma: {instrucao.strip()}")
    tipo, nome, expressao = casado.group(1), casado.group(2), casado.group(3).strip()
    if nome in valores:
        raise ValueError(f"{onde}: {nome} repetido")
    if so_literal and (tipo != "int" or LITERAL_INTEIRO.match(expressao) is None):
        raise ValueError(f"{onde}: o arquivo de bases só aceita int com inteiro literal: {instrucao.strip()}")
    texto = SUFIXO_LITERAL.sub(r"\1", expressao).replace("&&", " and ")
    valor = _avaliar(_expressao_python(expressao, onde), valores, nome, texto)
    minimo, maximo = FAIXA_TIPO[tipo]
    if not minimo <= valor <= maximo:
        raise ValueError(f"{onde}: {nome} = {valor} fora da faixa de {tipo}")
    valores[nome] = valor
    return nome


def _instrucoes(caminho: Path):
    """Percorre as instruções de um cabeçalho, juntando as linhas de continuação até o `;`.

    @param caminho cabeçalho
    @return gerador de (número da primeira linha, instrução sem espaços nas pontas); comentários e linhas vazias saem
    @throws ValueError instrução aberta no fim do arquivo
    @throws OSError arquivo ilegível
    @llmdoc Só `constexpr` e `static_assert` continuam na linha seguinte; diretivas e o resto são uma linha cada.
    """
    aberta, inicio = "", 0
    for numero, linha in enumerate(caminho.read_text(encoding="utf-8").splitlines(), start=1):
        limpa = linha.strip()
        if not aberta:
            if not limpa or limpa.startswith(("//", "/*", "*")):
                continue
            if not (limpa.startswith("static_assert") or "constexpr" in limpa) or limpa.endswith(";"):
                yield numero, limpa
                continue
            aberta, inicio = limpa, numero
            continue
        aberta += " " + limpa
        if limpa.endswith(";"):
            yield inicio, aberta
            aberta = ""
    if aberta:
        raise ValueError(f"{caminho}:{inicio}: instrução sem ; no fim do arquivo")


def _ler_bases(caminho: Path, valores: dict[str, int]) -> list[str]:
    """Lê o arquivo de bases de um modelo.

    @param caminho arquivo `modelos/<modelo>.h`
    @param valores constantes já lidas (recebe as bases)
    @return nomes das bases, na ordem do arquivo
    @throws ValueError diretiva diferente de `#pragma once`, static_assert, expressão ou linha fora da forma, nome
        repetido ou arquivo sem constante
    @throws OSError arquivo ausente ou ilegível
    @llmdoc Linhas de comentário, a abertura e o fecho do namespace e linhas vazias são ignoradas.
    """
    nomes: list[str] = []
    for numero, limpa in _instrucoes(caminho):
        onde = f"{caminho}:{numero}"
        linha = limpa
        if limpa.startswith("#"):
            if limpa != "#pragma once":
                raise ValueError(f"{onde}: diretiva fora da forma no arquivo de bases: {limpa}")
            continue
        if limpa.startswith("static_assert"):
            raise ValueError(f"{onde}: static_assert fica no cabeçalho comum, não no arquivo de bases")
        if "constexpr" not in linha:
            continue
        nomes.append(_ler_constante(linha, valores, onde, so_literal=True))
    if not nomes:
        raise ValueError(f"{caminho}: arquivo de bases sem constante")
    return nomes


def ler_modelo(modelo: str | None = None, caminho: Path = CABECALHO) -> LeituraModelo:
    """Lê o cabeçalho com o arquivo de bases de um modelo e confere os static_assert de coerência.

    @param modelo nome do modelo; None lê o MODELO_PADRAO (o mesmo do compilador sem macro)
    @param caminho cabeçalho de dimensões (padrão: o da árvore deste pacote)
    @return LeituraModelo com as dimensões, os nomes das bases e o arquivo de bases lido
    @throws ValueError linha ou diretiva fora da forma, escolha ausente ou repetida no cabeçalho, nome de modelo fora
        da forma, nome repetido, expressão inválida, coerência violada ou nenhuma constante
    @throws FileNotFoundError modelo sem arquivo de bases (a mensagem lista os existentes)
    @throws OSError cabeçalho ou arquivo de bases ilegível
    @llmdoc Nenhuma diretiva condicional é avaliada: o cabeçalho só pode ter `#pragma once` e a inclusão da escolha,
        e no lugar dela entra o arquivo de bases do modelo pedido. Que o compilador escolha o mesmo arquivo com a macro
        do modelo é a convenção de `modelos/modelo_escolhido.h`, não conferida aqui.
    """
    caminho = Path(caminho)
    nome = MODELO_PADRAO if modelo is None else modelo
    arquivo_bases = arquivo_do_modelo(nome)
    caminho_bases = caminho.parent / arquivo_bases
    if not caminho_bases.is_file():
        existentes = sorted(p.name for p in (caminho.parent / "modelos").glob("*.h") if p.name != "modelo_escolhido.h")
        raise FileNotFoundError(f"modelo {nome} sem arquivo de bases ({caminho_bases}); existentes: "
                                f"{', '.join(existentes) or 'nenhum'}")
    valores: dict[str, int] = {}
    bases: list[str] = []
    escolhas = 0
    for numero, limpa in _instrucoes(caminho):
        onde = f"{caminho}:{numero}"
        linha = limpa
        if limpa.startswith("#"):
            if limpa == INCLUSAO_ESCOLHA:
                escolhas += 1
                if escolhas > 1:
                    raise ValueError(f"{onde}: inclusão da escolha repetida")
                bases = _ler_bases(caminho_bases, valores)
            elif limpa != "#pragma once":
                raise ValueError(f"{onde}: diretiva fora da forma (só #pragma once e {INCLUSAO_ESCOLHA}): {limpa}")
            continue
        if limpa.startswith("static_assert"):
            _conferir_coerencia(limpa, valores, onde)
            continue
        if "constexpr" not in linha:
            continue
        _ler_constante(linha, valores, onde, so_literal=False)
    if escolhas != 1:
        raise ValueError(f"{caminho}: sem a linha {INCLUSAO_ESCOLHA}")
    if not valores:
        raise ValueError(f"{caminho}: nenhuma constante lida")
    return LeituraModelo(MappingProxyType(valores), tuple(bases), arquivo_bases)


def ler_dimensoes(caminho: Path = CABECALHO, modelo: str | None = None) -> MappingProxyType:
    """Lê e avalia as constantes do cabeçalho para um modelo e confere os static_assert de coerência.

    @param caminho cabeçalho de dimensões (padrão: o da árvore deste pacote)
    @param modelo nome do modelo; None lê o MODELO_PADRAO
    @return dicionário somente leitura nome → valor, na ordem do arquivo (bases primeiro)
    @throws ValueError as mesmas de `ler_modelo`
    @throws OSError cabeçalho ou arquivo de bases ausente ou ilegível
    @llmdoc A expressão C++ só usa operadores que o ast do Python lê com o mesmo sentido; a `/` vira divisão de C++.
    """
    return ler_modelo(modelo, caminho).dimensoes


DIMENSOES = ler_dimensoes(modelo=modelo_do_ambiente())


def dimensao(nome: str) -> int:
    """Valor de uma dimensão do modelo do ambiente (MK395_MODELO, ou o MODELO_PADRAO).

    @param nome nome da constante (por exemplo "OCULTO")
    @return valor inteiro
    @throws KeyError nome que o cabeçalho não define
    @llmdoc Sem valor padrão: nome desconhecido é erro.
    """
    if nome not in DIMENSOES:
        raise KeyError(f"dimensão desconhecida: {nome}")
    return DIMENSOES[nome]
