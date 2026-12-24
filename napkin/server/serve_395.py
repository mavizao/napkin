"""Texto do checkpoint para o motor: tokenizador e chat template.

Responsabilidades:
- abrir o `tokenizer.json` do checkpoint (pacote `tokenizers`) e tokenizar o prompt já com o template;
- aplicar o chat template do `tokenizer_config.json` (jinja2, `add_generation_prompt`), com `enable_thinking` e
  `reasoning_effort` como variáveis, e ler os ids de parada do `generation_config.json`, os dois em cache por arquivo.

@package napkin.server.serve_395
@llmdoc O template é inteiramente deste lado: o motor nunca vê texto nem as variáveis do template. Quem conduz o motor é
  `napkin.server.motor.real`; este módulo não abre processo.
"""
import functools
import json
import os
import threading
from pathlib import Path

ESFORCOS_RACIOCINIO = ('xhigh', 'medium', 'low')


def carregar_tokenizador(pasta_pesos):
    """Tokenizer do checkpoint.

    @param pasta_pesos: pasta com tokenizer.json
    @return: tokenizers.Tokenizer
    @throws FileNotFoundError: tokenizer.json ausente
    @llmdoc Apenas abre o tokenizador local; não inicia o HOST.
    """
    from tokenizers import Tokenizer
    caminho = Path(pasta_pesos) / 'tokenizer.json'
    if not caminho.is_file():
        raise FileNotFoundError('tokenizer.json missing: %s' % caminho)
    return Tokenizer.from_file(str(caminho))


_TRAVA_CACHE_CFG = threading.Lock()


@functools.lru_cache(maxsize=16)
def _carregar_eos_em_cache(caminho_resolvido, mtime_ns, tamanho):
    """Lê e valida eos_token_id com invalidação por (caminho, mtime_ns, tamanho).

    @param caminho_resolvido: caminho absoluto de generation_config.json
    @param mtime_ns: carimbo de modificação em nanossegundos
    @param tamanho: tamanho do arquivo em bytes
    @return: frozenset de ids EOS
    @throws ValueError: eos_token_id ausente
    @llmdoc A1.7a: evita reler e fazer json.loads do disco a cada requisição.
    """
    del mtime_ns, tamanho
    cfg = json.loads(Path(caminho_resolvido).read_text(encoding='utf-8'))
    eos = cfg.get('eos_token_id')
    if eos is None:
        raise ValueError('generation_config without eos_token_id')
    return frozenset(eos if isinstance(eos, list) else [eos])


@functools.lru_cache(maxsize=16)
def _carregar_template_em_cache(caminho_resolvido, mtime_ns, tamanho):
    """Compila e cacheia o template Jinja2 de tokenizer_config.json com invalidação por stat.

    @param caminho_resolvido: caminho absoluto de tokenizer_config.json
    @param mtime_ns: carimbo de modificação em nanossegundos
    @param tamanho: tamanho do arquivo em bytes
    @return: jinja2.Template compilado
    @throws ValueError: chat_template ausente
    @llmdoc A1.7a: evita reler JSON e recompilar Jinja2 a cada chamada a montar_prompt.
    """
    del mtime_ns, tamanho
    import jinja2
    import jinja2.ext
    cfg = json.loads(Path(caminho_resolvido).read_text(encoding='utf-8'))
    modelo = cfg.get('chat_template')
    if not modelo:
        raise ValueError('tokenizer_config without chat_template')

    class _ExtensaoGeracao(jinja2.ext.Extension):
        """Suporta blocos {% generation %}...{% endgeneration %} dos chat templates Qwen4/HF.

        @llmdoc Equivalente ao marcador de geração do HuggingFace transformers; preserva o corpo sem alterar saída.
        """

        tags = {'generation'}

        def parse(self, parser):
            """Analisa o bloco {% generation %}...{% endgeneration %}.

            @param parser: parser Jinja2 ativo
            @return: lista de nós internos do bloco
            @llmdoc Descarta as marcas de contorno e devolve o corpo renderizado intacto.
            """
            next(parser.stream)
            return parser.parse_statements(('name:endgeneration',), drop_needle=True)

    def levantar(msg):
        """Recusa erro explícito do template.

        @param msg: descrição fornecida pelo contrato externo
        @return: não retorna
        @throws ValueError: sempre
        @llmdoc Não substitui template inválido por prompt vazio.
        """
        raise ValueError(msg)

    amb = jinja2.Environment(
        trim_blocks=True,
        lstrip_blocks=True,
        extensions=['jinja2.ext.loopcontrols', _ExtensaoGeracao],
    )
    amb.globals['raise_exception'] = levantar
    amb.filters['tojson'] = lambda v, indent=None, **_: json.dumps(v, ensure_ascii=False, indent=indent)
    return amb.from_string(modelo)


def ids_eos(pasta_pesos):
    """Ids de parada do generation_config.json (cacheado por caminho/mtime/tamanho).

    @param pasta_pesos: pasta do checkpoint
    @return: frozenset de ids
    @throws FileNotFoundError: generation_config.json ausente
    @throws ValueError: eos_token_id ausente
    @llmdoc A1.7a: consulta os.stat() para invalidar automaticamente se o arquivo mudar no disco.
    """
    caminho = (Path(pasta_pesos) / 'generation_config.json').resolve()
    st = os.stat(caminho)
    with _TRAVA_CACHE_CFG:
        return _carregar_eos_em_cache(str(caminho), st.st_mtime_ns, st.st_size)


def montar_prompt(pasta_pesos, mensagens, **variaveis):
    """Texto do chat template do tokenizer_config.json com o prompt de geração (template cacheado).

    @param pasta_pesos: pasta do checkpoint
    @param mensagens: lista de {'role', 'content'}
    @param variaveis: variáveis extras do template (ex.: enable_thinking)
    @return: str
    @throws FileNotFoundError: tokenizer_config.json ausente
    @throws ValueError: tokenizer_config sem chat_template, ou exceção levantada pelo template
    @llmdoc A1.7a: template Jinja2 compilado uma vez por (caminho, mtime_ns, tamanho).
    """
    caminho = (Path(pasta_pesos) / 'tokenizer_config.json').resolve()
    st = os.stat(caminho)
    with _TRAVA_CACHE_CFG:
        template = _carregar_template_em_cache(str(caminho), st.st_mtime_ns, st.st_size)
    return template.render(messages=mensagens, add_generation_prompt=True, **variaveis)


def variaveis_template(enable_thinking=None, reasoning_effort=None):
    """Variáveis do chat template a partir dos dois parâmetros do serve; `None` = não definir no template.

    @param enable_thinking: True, False ou None (indefinido: o template pensa, como True)
    @param reasoning_effort: 'xhigh', 'medium', 'low' ou None (indefinido: o template usa xhigh)
    @return: dict só com as variáveis definidas
    @throws ValueError: reasoning_effort fora dos valores que o template aceita
    @llmdoc `None` tem de ficar de fora do dict: o template testa `enable_thinking is undefined` (pensa) e
      `enable_thinking is defined and is false` (bloco vazio); um `None` passado não é nem um nem outro e renderizaria
      sem a instrução de esforço mas com `<think>\\n` aberto, que o checkpoint não produz. O esforço é conferido aqui
      mesmo com enable_thinking=False (o template só o confere quando pensa).
    """
    variaveis = {}
    if enable_thinking is not None:
        variaveis['enable_thinking'] = bool(enable_thinking)
    if reasoning_effort is not None:
        if reasoning_effort not in ESFORCOS_RACIOCINIO:
            raise ValueError('reasoning_effort %r outside %s' % (reasoning_effort, '/'.join(ESFORCOS_RACIOCINIO)))
        variaveis['reasoning_effort'] = reasoning_effort
    return variaveis


def tokenizar(tokenizador, texto):
    """Ids do texto já com o template (os especiais vêm escritos no texto; nenhum é acrescentado).

    @param tokenizador: tokenizers.Tokenizer
    @param texto: texto
    @return: list[int]
    @throws Exception: erro do tokenizador local, sem fallback
    @llmdoc Preserva exatamente os IDs produzidos pelo tokenizador do checkpoint.
    """
    return tokenizador.encode(texto, add_special_tokens=False).ids
