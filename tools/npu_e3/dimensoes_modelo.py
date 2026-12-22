"""Leitor Python das dimensões do modelo: a fonte é `native/gfx1151/dimensoes_modelo.h`, sem cópia dos valores.

Responsabilidades:
  - ler, no lugar da linha `#include "modelos/modelo_escolhido.h"` do cabeçalho, o arquivo de bases do modelo pedido
    (`modelos/<modelo>.h`), sem avaliar diretiva condicional nenhuma (a escolha por macro do lado C++ fica toda em
    `modelos/modelo_escolhido.h`, que este leitor não lê);
  - ler as linhas `inline constexpr int NOME = expressão;` do arquivo de bases (só inteiros literais) e do cabeçalho
    comum (as derivadas), na ordem em que aparecem;
  - avaliar cada expressão só com inteiros, nomes já lidos, parênteses e `+`, `-`, `*` e `/` (divisão inteira de C++,
    que trunca para zero), sem `eval`;
  - conferir os `static_assert` de coerência do cabeçalho (`A % B == 0`, `A == B` e `A >= B`), como o compilador
    confere, para um gerador não produzir artefatos de uma geometria que o C++ recusa;
  - expor o resultado do modelo do ambiente como `DIMENSOES` (dicionário somente leitura) e pela função
    `dimensao(nome)`, e qualquer modelo por `ler_dimensoes(modelo=…)` e `ler_modelo(…)`.

Escolha do modelo: o nome é o do Hugging Face em minúsculas, sem organização nem sufixo de quantização (por exemplo
`qwen3.8-flash-next` e `qwen4-35b-a3b`). O arquivo de bases é `modelos/<nome com . e - trocados por _>.h` e a macro é
`MK395_MODELO_` seguido desse nome de arquivo em maiúsculas. Sem modelo (nem parâmetro nem a variável de ambiente
`MK395_MODELO`), vale `MODELO_PADRAO` (`qwen3.8-flash-next`), espelhando o ramo `#else` de
`kernels/native/gfx1151/modelos/modelo_escolhido.h`.

Uso nos geradores de `tools/npu_e3/`: `from dimensoes_modelo import dimensao` e `dimensao("OCULTO")`; para gerar as
formas de outro modelo, defina `MK395_MODELO=qwen4-35b-a3b` no ambiente do gerador. Quem roda fora desta pasta passa o
caminho explícito do cabeçalho a `ler_dimensoes(caminho)`.

@package megakernel.modelo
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

_RAIZ_NAPKIN = Path(__file__).resolve().parents[2]
_CAB_NAPKIN = _RAIZ_NAPKIN / "kernels" / "native" / "gfx1151" / "dimensoes_modelo.h"
CABECALHO = _CAB_NAPKIN if _CAB_NAPKIN.is_file() else (Path(__file__).resolve().parents[1] / "native" / "gfx1151" / "dimensoes_modelo.h")
# Variável de ambiente que escolhe o modelo de DIMENSOES (nome do modelo; ausente = MODELO_PADRAO).
VARIAVEL_MODELO = "MK395_MODELO"
PREFIXO_MACRO = "MK395_MODELO_"
# Modelo do `#else` de modelos/modelo_escolhido.h: o que o compilador toma sem macro e este leitor sem modelo.
MODELO_PADRAO = "qwen3.8-flash-next"
# Linha do cabeçalho que inclui a escolha por macro; o leitor lê no lugar dela o arquivo de bases do modelo pedido.
INCLUSAO_ESCOLHA = '#include "modelos/modelo_escolhido.h"'
# Linhas aceitas do cabeçalho: a constante e os static_assert de coerência (divisão exata e comparação == ou >=).
LINHA = re.compile(r"^inline constexpr (?:int|uint32_t|uint64_t) ([A-Z][A-Z0-9_]*) = ([^;]+);$")
DIVISAO_EXATA = re.compile(r'^static_assert\((.+) % (.+) == 0, "([^"]*)"\);$')
COMPARACAO = re.compile(r'^static_assert\((.+) (==|>=) (.+), "([^"]*)"\);$')
LITERAL_INTEIRO = re.compile(r"^[0-9]+$")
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


def _avaliar(no: ast.AST, valores: dict[str, int], nome: str) -> int:
    """Avalia um nó da expressão de uma constante.

    @param no nó do ast (modo eval) da expressão
    @param valores constantes já lidas
    @param nome constante que está sendo lida (só para a mensagem)
    @return valor inteiro
    @throws ValueError nó fora do conjunto permitido, nome desconhecido ou divisão por zero
    @llmdoc A divisão segue o C++ (trunca para zero), não o `//` do Python, que arredonda para baixo.
    """
    if isinstance(no, ast.Expression):
        return _avaliar(no.body, valores, nome)
    if isinstance(no, ast.Constant) and type(no.value) is int:
        return no.value
    if isinstance(no, ast.Name):
        if no.id not in valores:
            raise ValueError(f"{nome}: nome desconhecido {no.id}")
        return valores[no.id]
    if isinstance(no, ast.Call) and isinstance(no.func, ast.Name) and no.func.id in ("int", "uint32_t", "uint64_t") and len(no.args) == 1 and not no.keywords:
        return _avaliar(no.args[0], valores, nome)
    if isinstance(no, ast.UnaryOp) and isinstance(no.op, ast.USub):
        return -_avaliar(no.operand, valores, nome)
    if isinstance(no, ast.BinOp):
        a = _avaliar(no.left, valores, nome)
        b = _avaliar(no.right, valores, nome)
        if isinstance(no.op, ast.Add):
            return a + b
        if isinstance(no.op, ast.Sub):
            return a - b
        if isinstance(no.op, ast.Mult):
            return a * b
        if isinstance(no.op, ast.BitAnd):
            return a & b
        if isinstance(no.op, ast.Mod):
            return a % b
        if isinstance(no.op, ast.Div):
            if b == 0:
                raise ValueError(f"{nome}: divisão por zero")
            q = abs(a) // abs(b)
            return q if (a >= 0) == (b >= 0) else -q
    raise ValueError(f"{nome}: expressão fora da forma ({ast.dump(no)})")


def _conferir_coerencia(linha: str, valores: dict[str, int], onde: str) -> None:
    """Confere um static_assert de coerência do cabeçalho com os valores já lidos.

    @param linha linha completa do static_assert (pode ter sido reunida de várias linhas), sem espaços nas pontas
    @param valores constantes já lidas
    @param onde arquivo:linha, para a mensagem
    @return None
    @throws ValueError linha fora das formas aceitas ou coerência violada (com a mensagem do próprio assert)
    @llmdoc Mesma conferência que o compilador faz; aceita cláusulas compostas por `&&` além das três formas base.
    """
    m = re.match(r'^static_assert\((.+),\s*"([^"]*)"\);$', linha)
    if m is None:
        raise ValueError(f"{onde}: static_assert fora da forma: {linha}")
    cond_bruta = re.sub(r"\b([0-9]+)(?:[uU][lL]{0,2}|[lL]{1,2}[uU]?)\b", r"\1", m.group(1).strip())
    msg = m.group(2)
    for clausula in (c.strip() for c in cond_bruta.split("&&")):
        if " % " in clausula and clausula.endswith(" == 0"):
            lhs, rhs = clausula[:-5].split(" % ", 1)
            a = _avaliar(ast.parse(lhs.strip(), mode="eval"), valores, onde)
            b = _avaliar(ast.parse(rhs.strip(), mode="eval"), valores, onde)
            if b == 0:
                raise ValueError(f"{onde}: divisão por zero no static_assert")
            if a % b != 0:
                raise ValueError(f"{onde}: coerência violada ({a} % {b} != 0): {msg}")
        elif " == " in clausula:
            lhs, rhs = clausula.split(" == ", 1)
            a = _avaliar(ast.parse(lhs.strip(), mode="eval"), valores, onde)
            b = _avaliar(ast.parse(rhs.strip(), mode="eval"), valores, onde)
            if a != b:
                raise ValueError(f"{onde}: coerência violada ({a} == {b} é falso): {msg}")
        elif " >= " in clausula:
            lhs, rhs = clausula.split(" >= ", 1)
            a = _avaliar(ast.parse(lhs.strip(), mode="eval"), valores, onde)
            b = _avaliar(ast.parse(rhs.strip(), mode="eval"), valores, onde)
            if a < b:
                raise ValueError(f"{onde}: coerência violada ({a} >= {b} é falso): {msg}")
        else:
            raise ValueError(f"{onde}: static_assert fora da forma: {linha}")


def _ler_constante(linha: str, valores: dict[str, int], onde: str, so_literal: bool) -> str:
    """Lê uma linha `inline constexpr int NOME = expressão;` e guarda o valor.

    @param linha linha do arquivo
    @param valores constantes já lidas (recebe a nova)
    @param onde arquivo:linha, para a mensagem
    @param so_literal True no arquivo de bases, que só aceita inteiro literal
    @return nome da constante lida
    @throws ValueError linha fora da forma, expressão no arquivo de bases, nome repetido ou expressão inválida
    @llmdoc O arquivo de bases guarda só os valores do checkpoint; toda conta fica no cabeçalho comum.
    """
    casado = LINHA.match(linha)
    if casado is None:
        raise ValueError(f"{onde}: linha constexpr fora da forma: {linha.strip()}")
    nome, expressao = casado.group(1), casado.group(2).strip()
    if nome in valores:
        raise ValueError(f"{onde}: {nome} repetido")
    if so_literal and LITERAL_INTEIRO.match(expressao) is None:
        raise ValueError(f"{onde}: o arquivo de bases só aceita inteiro literal: {linha.strip()}")
    expressao_py = re.sub(r"\b([0-9]+)(?:[uU][lL]{0,2}|[lL]{1,2}[uU]?)\b", r"\1", expressao)
    valores[nome] = _avaliar(ast.parse(expressao_py, mode="eval"), valores, nome)
    return nome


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
    for numero, linha in enumerate(caminho.read_text(encoding="utf-8").splitlines(), start=1):
        onde = f"{caminho}:{numero}"
        limpa = linha.strip()
        if limpa.startswith(("//", "/*", "*")):
            continue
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
        e no lugar dela entra o arquivo de bases do modelo pedido (espelhando `modelos/modelo_escolhido.h`).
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
    assert_acum = ""
    assert_onde = ""
    for numero, linha in enumerate(caminho.read_text(encoding="utf-8").splitlines(), start=1):
        onde = f"{caminho}:{numero}"
        limpa = linha.split("//", 1)[0].strip()
        if assert_acum:
            assert_acum = f"{assert_acum} {limpa}".strip()
            if limpa.endswith(");"):
                _conferir_coerencia(assert_acum, valores, assert_onde)
                assert_acum = ""
            continue
        if not limpa or limpa.startswith(("/*", "*")):
            continue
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
            if limpa.endswith(");"):
                _conferir_coerencia(limpa, valores, onde)
            else:
                assert_acum = limpa
                assert_onde = onde
            continue
        if "constexpr" not in linha:
            continue
        _ler_constante(linha, valores, onde, so_literal=False)
    if assert_acum:
        raise ValueError(f"{assert_onde}: static_assert sem fechamento ');': {assert_acum}")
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
