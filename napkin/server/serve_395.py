"""PORTE-395 HOST-SERVE: prefill em blocos e decode MTP=3/k=3 no Windows nativo.

Responsabilidades:
- tokenizar o prompt com o `tokenizer.json` do checkpoint (pacote `tokenizers`) e aplicar o chat template do
  `tokenizer_config.json` (jinja2, `add_generation_prompt`), com `enable_thinking` e `reasoning_effort` do template
  expostos como parâmetros de `responder` e da linha de comando (`python -m napkin.server.serve_395`);
- conduzir o `mk395_host.exe` como processo filho pelo protocolo de linha de `host_win/laco_tokens.h`
  (`passo <token> <posicao>` ou `bloco <posicao> <tokens...>` → `argmax <id>`; `fim` encerra a requisição);
  decode MTP usa `mtp <ancora> <posicao> <limite>` → `aceitos <n> <id0> ... <id(n-1)>`;
- prefill MKG1 em blocos16/32/64 ou externo2048 com caudaM1; plano textual conhecido antes do HOST, de uma a
  quatro requisições sequenciais por processo, e continuação opcional só na GPU sem `fim` (medição quente);
- permitir diagnóstico optativo com ambiente/stderr próprios e barreira anterior à primeira escrita de bloco,
  sem alterar o transporte, o protocolo nem o caminho padrão da CLI;
  argv Windows por array JSON e ambiente herdado do launcher;
  decode greedy M1 ou MTP até EOS (generation_config) ou o máximo de tokens, com texto em streaming;
- espelho de CPU do que o host grava por passo (tabela de páginas e comprimentos da QSA, controle da GDN, contexto
  n-gram do Engram), para os testes contra `laco_tokens.h`, `programa_mkg1.h::ControlesGDN` e o `modo=serve`
  (`host_win/modo_serve.h`).

@package napkin.server.serve_395
@llmdoc Desenho do plano ("Caminho até o primeiro serve"): Python no venv do Windows com `tokenizers` chamando o .exe.
  O .exe guarda o estado do device entre passos; o Python só manda ids e posições e lê o argmax. O template é
  inteiramente deste lado: o `mk395_host modo=serve` nunca vê texto nem as variáveis do template.
"""
import argparse
import functools
import json
import os
import shlex
import subprocess
import sys
import threading
from dataclasses import dataclass, field
from math import ceil
from pathlib import Path
from time import perf_counter_ns

QSA_TOKENS_PAGINA = 16
GDN_ANEL = 8
GDN_CAP_MAX = 16
CONTEXTO_MAXIMO = 32768
# contexto do argv do HOST → S do nível quente exigido no texto externo (o S é o dos programas emitidos)
CONTEXTOS_TEXTO = {'32768': '100000000', '262144': '16000000'}
ESFORCOS_RACIOCINIO = ('xhigh', 'medium', 'low')
MAXIMO_TOKENS_PADRAO = 256
BLOCOS_PREFILL = (64, 32, 16)
BLOCO_PREFILL_EXTERNO = 2048
CAUDA_EXTERNA_MINIMA = 16


def validar_prefill_m(prefill_m):
    """Confere o maior bloco permitido no prefill.

    @param prefill_m: inteiro 1, 16, 32, 64 ou 2048
    @return: None
    @throws ValueError: valor ou tipo fora do contrato
    @llmdoc M2048 seleciona somente a rota externa; sua cauda de 16 a 2047 tokens vai num bloco externo
      parcial só na GPU, e cauda menor usa M1, sem supor formas MKG1 pequenas.
    """
    if type(prefill_m) is not int or prefill_m not in (1, BLOCO_PREFILL_EXTERNO) + BLOCOS_PREFILL:
        raise ValueError('prefill_m must be an integer among 1/16/32/64/2048')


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


def tabela_paginas(posicao, contexto_maximo=CONTEXTO_MAXIMO):
    """Tabela de páginas da QSA no passo do token na posição `posicao` (B = 1, sequência, página física = lógica).

    @param posicao: posição do token novo (0-based; contexto = posicao)
    @param contexto_maximo: contexto reservado
    @return: list[int] com ⌈(posicao + 1) / 16⌉ páginas
    @throws ValueError: posição fora do contexto reservado
    @llmdoc Mesmo número de páginas que `emissor_w8a16_395.cadeia_qsahc(M=1, contexto=posicao, sequencia=True)`.
    """
    if posicao < 0 or posicao >= contexto_maximo:
        raise ValueError('position %d outside context %d' % (posicao, contexto_maximo))
    return list(range(ceil((posicao + 1) / QSA_TOKENS_PAGINA)))


def controle_gdn_antes(ini, w, p, T, cap):
    """Controle do passo {ini, w, modo, p} que o host grava antes do passo.

    @param ini: início dos registros válidos no anel (0..CAP-1)
    @param w: registros válidos
    @param p: início do histórico da conv no anel de 8
    @param T: tokens do passo
    @param cap: CAP
    @return: tupla (ini, w, modo, p)
    @throws ValueError: CAP fora de [2T, 16] no decode, ou estado fora das faixas
    @llmdoc modo 2 se T > 4 (prefill); senão modo 1 se w + 2T > CAP (dobra antes dos tokens), modo 0 nos demais casos.
    """
    if not (0 <= ini < cap and 0 <= w <= cap and 0 <= p < GDN_ANEL and cap <= GDN_CAP_MAX):
        raise ValueError('GDN control outside the ranges: ini=%d w=%d p=%d CAP=%d' % (ini, w, p, cap))
    if T > 4:
        return ini, w, 2, p
    if cap < 2 * T:
        raise ValueError('CAP=%d < 2T=%d no decode' % (cap, 2 * T))
    return ini, w, 1 if w + 2 * T > cap else 0, p


def controle_gdn_depois(controle, aceitos, T, cap):
    """Estado {ini, w, p} depois do passo, com `aceitos` tokens aceitos (1..T; T no prefill).

    @param controle: tupla (ini, w, modo, p) gravada antes do passo
    @param aceitos: tokens aceitos
    @param T: tokens do passo
    @param cap: CAP
    @return: tupla (ini, w, p) para o próximo `controle_gdn_antes`
    @throws ValueError: aceitos fora de 1..T
    @llmdoc modo 2: ini = 0, w = 0, p = (p + 3) mod 8; modo 1: ini = (ini + w) mod CAP, w = aceitos,
      p = (p + aceitos) mod 8; modo 0: w += aceitos, p = (p + aceitos) mod 8.
    """
    ini, w, modo, p = controle
    if not 1 <= aceitos <= T:
        raise ValueError('aceitos=%d outside 1..%d' % (aceitos, T))
    if modo == 2:
        return 0, 0, (p + 3) % GDN_ANEL
    if modo == 1:
        return (ini + w) % cap, aceitos, (p + aceitos) % GDN_ANEL
    return ini, w + aceitos, (p + aceitos) % GDN_ANEL


def sequencia_passos(n_passos, cap, contexto_maximo=CONTEXTO_MAXIMO):
    """O que o host grava em cada passo de uma requisição M = 1 (prefill token a token + decode).

    @param n_passos: passos (prompt + gerados − 1)
    @param cap: CAP da recorrência da GDN
    @param contexto_maximo: contexto reservado
    @return: list[dict] com posicao, tabela, comprimentos e controle_gdn (ini, w, modo, p)
    @throws ValueError: como `tabela_paginas` e `controle_gdn_antes`
    @llmdoc T = 1 e aceitos = 1 em todo passo; o estado da GDN começa em (0, 0, 0) a cada requisição.
    """
    estado, passos = (0, 0, 0), []
    for pos in range(n_passos):
        controle = controle_gdn_antes(*estado, 1, cap)
        passos.append({'posicao': pos, 'tabela': tabela_paginas(pos, contexto_maximo), 'comprimentos': [pos],
                       'controle_gdn': controle})
        estado = controle_gdn_depois(controle, 1, 1, cap)
    return passos


def contextos_engram(tokens, eos):
    """Contexto n-gram de cada passo de uma requisição (os dois tokens anteriores, o mais antigo primeiro).

    @param tokens: tokens de entrada dos passos, na ordem das posições
    @param eos: EOS do n-gram da PLE (text_config.eos_token_id; 248044 no checkpoint)
    @return: list[tuple[int, int]] contexto antes de cada passo
    @throws TypeError: tokens não iteráveis
    @llmdoc Começa em (EOS, EOS), como o `ngram` da F5 (`conferir_ple.py`), e anda um token por passo. É o que o
      `modo=serve` passa a `engram::preparar_passo` e grava em `global.engram.contexto` (host_win/modo_serve.h).
    """
    contexto, r = (eos, eos), []
    for t in tokens:
        r.append(contexto)
        contexto = (contexto[1], t)
    return r


@dataclass
class ProcessoHost:
    """Processo filho `mk395_host.exe modo=serve` (protocolo de laco_tokens.h).

    @llmdoc `comando` é a linha completa do .exe; stdin/stdout em texto, uma linha por passo ou bloco.
      `prefill_m` limita os blocos usados por `gerar`; o argmax de um bloco é o do último token.
      mtp=False preserva M1; passos_mtp acumula contagens, ids e tempos reais das chamadas MTP da sessão.
      ambiente/saida_erros ausentes preservam a herança padrão. antes_primeiro_bloco é gancho diagnóstico
      optativo sem argumentos; só seu retorno normal autoriza a primeira escrita, não apenas o flush.
      antes_primeiro_mtp é o gancho equivalente da primeira linha `mtp`, chamado depois da resposta ao
      último comando de prefill e fora do tempo registrado do passo MTP.
      O dono diagnóstico deve preservar o processo se sua barreira ficar pendente.
      proxima/ancora espelham o que o host já consumiu na requisição aberta: proxima é a posição da próxima
      entrada e ancora o último id devolvido e ainda não consumido (None sem requisição aberta), inclusive os
      ids que o MTP devolveu depois de um EOS; é o ponto de partida de uma continuação sem `fim`.
    """
    comando: list
    mtp: bool = True
    prefill_m: int = 1
    ambiente: dict = None
    saida_erros: object = None
    antes_primeiro_bloco: object = None
    antes_primeiro_mtp: object = None
    processo: subprocess.Popen = field(default=None, init=False)
    passos_mtp: list = field(default_factory=list, init=False)
    primeiro_bloco_liberado: bool = field(default=False, init=False)
    primeiro_mtp_liberado: bool = field(default=False, init=False)
    proxima: int = field(default=0, init=False)
    ancora: int = field(default=None, init=False)

    def __post_init__(self):
        """Valida a configuração antes de criar o processo filho.

        @return: None
        @throws ValueError: prefill_m ou gancho inválido
        @llmdoc O prefill começa em M1 salvo configuração de blocos; o decode usa MTP3 por padrão.
        """
        validar_prefill_m(self.prefill_m)
        if self.antes_primeiro_bloco is not None and (not callable(self.antes_primeiro_bloco) or self.prefill_m == 1):
            raise ValueError('first-block barrier requires a callable hook and block prefill')
        if self.antes_primeiro_mtp is not None and (not callable(self.antes_primeiro_mtp) or not self.mtp):
            raise ValueError('first-MTP barrier requires a callable hook and MTP decode')

    def iniciar(self):
        """Sobe o processo filho.

        @return: None
        @throws OSError: criação do processo recusada
        @llmdoc O chamador prepara o prompt e a admissão finita antes desta chamada.
          Diagnóstico pode redirecionar stderr a arquivo, evitando pipe cheio; stdin/stdout continuam proprietários.
        """
        opcoes = {}
        if self.ambiente is not None:
            opcoes['env'] = self.ambiente
        if self.saida_erros is not None:
            opcoes['stderr'] = self.saida_erros
        self.processo = subprocess.Popen(self.comando, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True,
                                         bufsize=1, **opcoes)

    def passo(self, token, posicao):
        """Um passo M = 1: manda o token e a posição e lê o argmax.

        @param token: id de entrada
        @param posicao: posição do token
        @return: int argmax
        @throws RuntimeError: processo encerrado ou resposta fora do protocolo
        @llmdoc M1 serve ao prefill, à cauda e ao braço explícito de comparação; MTP usa `passo_mtp`.
        """
        if self.antes_primeiro_bloco is not None and not self.primeiro_bloco_liberado:
            raise RuntimeError('diagnostic requires the first block before any step')
        self.processo.stdin.write('passo %d %d\n' % (token, posicao))
        return self._ler_argmax(posicao + 1)

    def bloco(self, tokens, posicao):
        """Envia um bloco exato de prefill, sem padding, e lê o argmax do último token.

        @param tokens: 16, 32 ou 64 IDs (MKG1) ou, na rota externa M2048, de 16 a 2048 IDs
        @param posicao: posição do primeiro token do bloco
        @return: int argmax do último token
        @throws ValueError: tamanho fora dos blocos suportados
        @throws RuntimeError: processo encerrado ou resposta fora do protocolo
        @llmdoc A linha não leva M explícito: `bloco <posicao> <token0> ... <tokenM-1>`.
          O gancho optativo antecede stdin.write: reter somente flush não é uma barreira.
          Bloco externo parcial (cauda) corre só na GPU; o plano NPU cobre os blocos M2048.
        """
        externo = self.prefill_m == BLOCO_PREFILL_EXTERNO
        if not (len(tokens) in BLOCOS_PREFILL + (BLOCO_PREFILL_EXTERNO,) or
                (externo and CAUDA_EXTERNA_MINIMA <= len(tokens) < BLOCO_PREFILL_EXTERNO)):
            raise ValueError('prefill block must hold 16, 32, 64 or 2048 tokens, or an external tail of 16 to 2047')
        linha = 'bloco %d %s\n' % (posicao, ' '.join('%d' % token for token in tokens))
        if not self.primeiro_bloco_liberado:
            if self.antes_primeiro_bloco is not None:
                self.antes_primeiro_bloco()
            self.primeiro_bloco_liberado = True
        self.processo.stdin.write(linha)
        return self._ler_argmax(posicao + len(tokens))

    def _ler_argmax(self, proxima):
        """Lê a resposta comum a um passo M = 1 ou a um bloco de prefill.

        @param proxima: posição da próxima entrada depois deste comando
        @return: int argmax
        @throws RuntimeError: processo encerrado ou resposta fora do protocolo
        @throws ValueError: id da resposta não inteiro
        @llmdoc Ambos os comandos respondem uma única linha `argmax <id>`; só a resposta válida atualiza
          proxima/ancora.
        """
        self.processo.stdin.flush()
        resposta = self.processo.stdout.readline().strip()
        partes = resposta.split()
        if len(partes) != 2 or partes[0] != 'argmax':
            raise RuntimeError('out-of-protocol serve response: %r' % resposta)
        saida = int(partes[1])
        self.proxima, self.ancora = proxima, saida
        return saida

    def passo_mtp(self, ancora, posicao, limite):
        """Pede até quatro próximos tokens, com compromisso limitado no próprio host.

        @param ancora: último id gerado, ainda não consumido pelo host
        @param posicao: posição da âncora (inteiro não negativo)
        @param limite: máximo de tokens a comprometer e retornar, de 1 a 4
        @return: lista de 1..limite ids gerados após a âncora
        @throws ValueError: entrada não inteira/não negativa ou limite fora de 1..4
        @throws RuntimeError: resposta fora do protocolo `aceitos <n> <id0> ... <id(n-1)>`
        @llmdoc O host consome n entradas (âncora + prefixo dos drafts), não o último id retornado.
          A próxima chamada usa esse último id e posicao+n. O tempo real de ida e volta inclui transporte
          e validação, não estima CPU/device; a lista preserva todos os ids retornados, inclusive após EOS.
          O gancho optativo antes_primeiro_mtp roda uma vez antes da primeira escrita `mtp` e antes do
          relógio do passo; só seu retorno normal autoriza a escrita.
        """
        if (type(ancora) is not int or ancora < 0 or type(posicao) is not int or posicao < 0 or
                type(limite) is not int or not 1 <= limite <= 4):
            raise ValueError('MTP requires integer anchor/position >= 0 and an integer limit from 1 to 4')
        if not self.primeiro_mtp_liberado:
            if self.antes_primeiro_mtp is not None:
                self.antes_primeiro_mtp()
            self.primeiro_mtp_liberado = True
        inicio = perf_counter_ns()
        self.processo.stdin.write('mtp %d %d %d\n' % (ancora, posicao, limite))
        self.processo.stdin.flush()
        resposta = self.processo.stdout.readline().strip()
        partes = resposta.split()
        if (len(partes) < 3 or partes[0] != 'aceitos' or
                any(not p.isascii() or not p.isdecimal() for p in partes[1:])):
            raise RuntimeError('out-of-protocol MTP response: %r' % resposta)
        try:
            n, *tokens = map(int, partes[1:])
        except ValueError as erro:
            raise RuntimeError('out-of-protocol MTP response: %r' % resposta) from erro
        if not 1 <= n <= limite or len(tokens) != n:
            raise RuntimeError('out-of-protocol MTP count: %r' % resposta)
        tempo_ns = perf_counter_ns() - inicio
        self.passos_mtp.append({'ancora': ancora, 'posicao': posicao, 'limite': limite,
                                'aceitos': n, 'tokens': tokens.copy(), 'tempo_ns': tempo_ns,
                                'tempo_por_token_ns': tempo_ns / n})
        self.proxima, self.ancora = posicao + n, tokens[-1]
        return tokens

    def gravar_registro_mtp(self, caminho):
        """Grava o registro informativo dos passos MTP após a sessão.

        @param caminho: destino JSON, com pasta existente
        @return: None
        @throws OSError: destino existente ou escrita recusada
        @llmdoc Tempos por token são médias do tempo real do passo, não medições individuais nem
          estimativas CPU. Total cobre somente chamadas MTP válidas, sem prefill, primeiro token M1 ou fim;
          todos os tokens retornados pelo host entram no registro, mesmo se a emissão parou no EOS.
        """
        total_tokens = sum(p['aceitos'] for p in self.passos_mtp)
        total_ns = sum(p['tempo_ns'] for p in self.passos_mtp)
        registro = {'informativo': True, 'escopo': 'MTP step round trips; no prefill/M1/end',
                    'passos_mtp': self.passos_mtp,
                    'tokens_por_passo': [p['aceitos'] for p in self.passos_mtp],
                    'tempos_por_token_ns': [p['tempo_por_token_ns'] for p in self.passos_mtp],
                    'total_tokens': total_tokens, 'tempo_total_ns': total_ns,
                    'tempo_por_token_ns': total_ns / total_tokens if total_tokens else None}
        with Path(caminho).open('x', encoding='utf-8') as arquivo:
            arquivo.write(json.dumps(registro, ensure_ascii=False, indent=2) + '\n')

    def encerrar_requisicao(self):
        """Manda `fim` (o host zera o estado para a próxima requisição).

        @return: None
        @throws RuntimeError: host não confirmou
        @llmdoc Fim encerra a requisição lógica e zera proxima/ancora; EOF é responsabilidade de encerrar.
        """
        self.processo.stdin.write('fim\n')
        self.processo.stdin.flush()
        if self.processo.stdout.readline().strip() != 'fim':
            raise RuntimeError('host did not confirm the end of the request')
        self.proxima, self.ancora = 0, None

    def encerrar(self, prazo=60):
        """Fecha o stdin (o host sai no fim da entrada) e espera o processo.

        @param prazo: segundos de espera
        @return: None
        @throws RuntimeError: host saiu com código diferente de 0
        @throws subprocess.TimeoutExpired: host não saiu no prazo
        @llmdoc Não mata o processo nem trata timeout como prova de liberação device.
        """
        self.processo.stdin.close()
        codigo = self.processo.wait(prazo)
        self.processo.stdout.close()
        if codigo != 0:
            raise RuntimeError('host exited with code %d' % codigo)


def gerar(host, ids_prompt, eos, maximo_tokens, contexto_maximo=CONTEXTO_MAXIMO, continuacao=False, encerrar=True):
    """Prefill em blocos configuráveis e decode greedy M1 ou MTP até EOS/máximo, em streaming.

    @param host: objeto com passo/encerrar_requisicao; bloco se prefill_m > 1 e passo_mtp se mtp=True;
      com continuacao, também proxima/ancora (ProcessoHost)
    @param ids_prompt: ids do prompt (não vazio); com continuacao, o sufixo novo, sem a âncora
    @param eos: ids de parada
    @param maximo_tokens: máximo de tokens gerados (≥ 1)
    @param contexto_maximo: contexto reservado
    @param continuacao: False começa a requisição em 0; True continua a requisição aberta (sem `fim` anterior)
      com o bloco [âncora] + sufixo na posição proxima do host, só na GPU (menos de 2048 entradas)
    @param encerrar: True manda `fim` ao terminar (inclusive por exceção); False deixa a requisição aberta
      para uma continuação, e o chamador responde pelo `fim`
    @return: gerador de ids (o EOS é rendido e encerra)
    @throws ValueError: prefill_m inválido, prompt vazio, máximo < 1, prompt + máximo além do contexto, ou
      continuação sem requisição aberta, sem MTP/rota M2048 ou com M2048 (plano NPU)
    @llmdoc M2048 usa exclusivamente blocos externos; a cauda de 16 a 2047 tokens vai num bloco externo
      parcial e cauda menor em M1. Nos demais modos,
      usa o maior bloco entre64/32/16 dentro do limite configurado. Só o último
      argmax do prompt inicia o decode. MTP limita compromissos ao orçamento restante.
      Com encerrar, o finally confirma fim mesmo quando o consumidor fecha o gerador no EOS.
      A âncora da continuação é o último id devolvido pelo host e não consumido (o host é a fonte: o MTP pode
      ter comprometido entradas depois de um EOS que o consumidor não viu), por isso ela abre o bloco.
    """
    prefill_m = getattr(host, 'prefill_m', 1)
    validar_prefill_m(prefill_m)
    if not ids_prompt or maximo_tokens < 1:
        raise ValueError('empty prompt or max tokens < 1')
    inicio = 0
    if continuacao:
        if host.ancora is None or not host.proxima:
            raise ValueError('continuation requires an open request with an unconsumed anchor')
        if prefill_m != BLOCO_PREFILL_EXTERNO or not getattr(host, 'mtp', False):
            raise ValueError('continuation requires the external M2048 route and MTP decode')
        if len(ids_prompt) + 1 >= BLOCO_PREFILL_EXTERNO:
            raise ValueError('continuation requires fewer than 2048 inputs (anchor + suffix), outside the NPU plan')
        inicio = host.proxima
        ids_prompt = [host.ancora] + list(ids_prompt)
    if inicio + len(ids_prompt) + maximo_tokens > contexto_maximo:
        raise ValueError('prompt + maximum beyond context %d' % contexto_maximo)
    try:
        lidos = 0
        while lidos < len(ids_prompt):
            restante = len(ids_prompt) - lidos
            if prefill_m == BLOCO_PREFILL_EXTERNO:
                m = min(restante, BLOCO_PREFILL_EXTERNO) if restante >= CAUDA_EXTERNA_MINIMA else 1
            else:
                m = next((m for m in BLOCOS_PREFILL if m <= restante and m <= prefill_m), 1)
            if m == 1:
                saida = host.passo(ids_prompt[lidos], inicio + lidos)
            else:
                saida = host.bloco(ids_prompt[lidos:lidos + m], inicio + lidos)
            lidos += m
        pos = inicio + lidos
        if getattr(host, 'mtp', False):
            yield saida
            emitidos = 1
            while saida not in eos and emitidos < maximo_tokens:
                restantes = min(4, maximo_tokens - emitidos)
                tokens = host.passo_mtp(saida, pos, restantes)
                pos += len(tokens)
                for tok in tokens:
                    yield tok
                    emitidos += 1
                    if tok in eos:
                        return
                saida = tokens[-1]
            return
        for i in range(maximo_tokens):
            yield saida
            if saida in eos or i + 1 == maximo_tokens:
                return
            saida = host.passo(saida, pos)
            pos += 1
    finally:
        if encerrar:
            host.encerrar_requisicao()


def responder(host, tokenizador, pasta_pesos, mensagens, maximo_tokens, enable_thinking=None, reasoning_effort=None):
    """Uma requisição de chat: template, tokenização, geração e texto em streaming (sem o EOS).

    @param host: ProcessoHost iniciado
    @param tokenizador: tokenizers.Tokenizer
    @param pasta_pesos: pasta do checkpoint
    @param mensagens: lista de {'role', 'content'}
    @param maximo_tokens: máximo de tokens gerados
    @param enable_thinking: ver `variaveis_template`
    @param reasoning_effort: ver `variaveis_template`
    @return: gerador de pedaços de texto
    @throws ValueError: os de `variaveis_template`, `montar_prompt` e `gerar`
    @llmdoc O texto é decodificado do acumulado e rende só o sufixo novo, para não partir UTF-8 multibyte.
    """
    eos = ids_eos(pasta_pesos)
    variaveis = variaveis_template(enable_thinking, reasoning_effort)
    ids = tokenizar(tokenizador, montar_prompt(pasta_pesos, mensagens, **variaveis))
    yield from responder_IDs(host, tokenizador, ids, eos, maximo_tokens)


def responder_IDs(host, tokenizador, IDs, eos, maximo_tokens, detokenizacao_incremental=True):
    """Decodifica um prompt já preparado e fecha explicitamente o gerador de IDs.

    @param host: processo iniciado com plano compatível com o prompt
    @param tokenizador: tokenizador do checkpoint
    @param IDs: prompt real já tokenizado
    @param eos: conjunto de IDs terminais
    @param maximo_tokens: orçamento de geração
    @param detokenizacao_incremental: True (padrão A1.7a) decodifica em janela deslizante O(1)/token;
        False usa o caminho legado O(T^2) para bisseção
    @return: gerador de fragmentos de texto sem EOS
    @throws RuntimeError: falha do transporte ou do HOST
    @throws ValueError: prompt ou orçamento inválido
    @llmdoc A1.7a: substitui decode(gerados) O(T^2) por janela deslizante de contexto W_CTX = 2 + pendentes UTF-8,
        produzindo exatamente o mesmo texto concatenado com custo O(1) por token.
    """
    gerados, texto = [], ''
    geracao = gerar(host, IDs, eos, maximo_tokens)
    try:
        if detokenizacao_incremental:
            w_ctx = 2
            prefixo_ids = []
            texto_prefixo = ''
            pendentes = []
            for tok in geracao:
                if tok in eos:
                    break
                gerados.append(tok)
                pendentes.append(tok)
                janela = prefixo_ids + pendentes
                novo = tokenizador.decode(janela, skip_special_tokens=False)
                if novo.startswith(texto_prefixo):
                    delta = novo[len(texto_prefixo):]
                    if not delta.endswith('\ufffd'):
                        if delta:
                            yield delta
                            texto += delta
                        prefixo_ids = gerados[-w_ctx:]
                        texto_prefixo = tokenizador.decode(prefixo_ids, skip_special_tokens=False)
                        pendentes = []
                else:
                    # Fallback seguro sobre o histórico completo quando a fronteira BPE altera o prefixo da janela.
                    completo = tokenizador.decode(gerados, skip_special_tokens=False)
                    if not completo.endswith('\ufffd'):
                        delta = completo[len(texto):]
                        if delta:
                            yield delta
                        texto = completo
                        prefixo_ids = gerados[-w_ctx:]
                        texto_prefixo = tokenizador.decode(prefixo_ids, skip_special_tokens=False)
                        pendentes = []
            if pendentes:
                completo = tokenizador.decode(gerados, skip_special_tokens=False)
                delta = completo[len(texto):]
                if delta:
                    yield delta
            return
        for tok in geracao:
            if tok in eos:
                break
            gerados.append(tok)
            novo = tokenizador.decode(gerados, skip_special_tokens=False)
            if not novo.endswith('�'):
                yield novo[len(texto):]
                texto = novo
    finally:
        geracao.close()


def descrever_rota_texto(quantidade_prompt, com_NPU):
    """Descreve a rota textual de um prompt: prefixo NPU M2048 e cauda GPU/M1, ou GPU declarada.

    @param quantidade_prompt: tamanho real após template e tokenização
    @param com_NPU: receita com prefill_NPU declarado
    @return: str rota, igual à que o condutor confere
    @throws Nenhuma
    @llmdoc Só descreve; a admissão (prompt curto sem NPU) é de preparar_comando_texto.
    """
    prefixo = quantidade_prompt // BLOCO_PREFILL_EXTERNO * BLOCO_PREFILL_EXTERNO
    descricao_cauda = 'bloco_GPU' if quantidade_prompt - prefixo >= CAUDA_EXTERNA_MINIMA else 'M1'
    return ('NPU_entrada_GDN0_prefixo_%d_cauda_%s' % (prefixo, descricao_cauda)
            if prefixo and com_NPU else 'GPU_declarada')


def preparar_comando_texto(comando, quantidade_prompt, maximo_tokens, prefill_m, usar_MTP, continuacao_GPU=False):
    """Liga a invocação textual ao plano finito conhecido antes do subprocesso.

    @param comando: argumentos completos do HOST com ativos declarados
    @param quantidade_prompt: tamanho real após template e tokenização (int), ou lista de 1 a 4 tamanhos de
      requisições sequenciais no mesmo processo, uma por `fim`
    @param maximo_tokens: orçamento de geração de cada requisição
    @param prefill_m: limite legado de blocos
    @param usar_MTP: seleção explícita do protocolo MTP
    @param continuacao_GPU: acrescenta prefill_continuacao=GPU (bloco de continuação sem `fim`, só GPU)
    @return: tupla comando, bloco e descrição da rota selecionada (comum a todas as requisições)
    @throws ValueError: forma, plano, ativos ou opções incompatíveis, ou requisições com rotas diferentes
    @llmdoc O prompt mais o orçamento cabem no contexto do argv do HOST (32768 ou 262144, CONTEXTOS_TEXTO), e o texto
      externo exige o S do nível quente do par, como no condutor CONDUTOR-prefill-CONTEXTO-262K-r1. Não transforma
      falha NPU em GPU. Prompt curto seleciona GPU antes do spawn; prefixo NPU usa somente GDN0/M2048. API sem rota
      externa conserva seu contrato anterior. Várias requisições exigem a mesma rota (o plano NPU vira o de lote, um
      prefixo por requisição); a lista vai ao HOST separada por vírgula. A continuação exige rota externa e MTP; o
      orçamento de contexto da continuação é conferido por gerar.
    """
    validar_prefill_m(prefill_m)
    quantidades = list(quantidade_prompt) if isinstance(quantidade_prompt, (list, tuple)) else [quantidade_prompt]
    if not 1 <= len(quantidades) <= 4:
        raise ValueError('text allows 1 to 4 requests per process')
    if continuacao_GPU and not usar_MTP:
        raise ValueError('text continuation requires MTP decode')
    opcoes = {}
    for argumento in comando[2:]:
        if '=' in argumento:
            chave, valor = argumento.split('=', 1)
            if chave in opcoes:
                raise ValueError('repeated HOST option: ' + chave)
            opcoes[chave] = valor
    contexto = opcoes.get('contexto', '32768')
    if contexto not in CONTEXTOS_TEXTO:
        raise ValueError('HOST context outside %s: %s' % (sorted(CONTEXTOS_TEXTO), contexto))
    limite_contexto = int(contexto)
    if (any(type(q) is not int or q < 1 or q + maximo_tokens > limite_contexto for q in quantidades) or
            maximo_tokens < 1):
        raise ValueError('prompt or budget beyond context %s' % contexto)
    if usar_MTP and not all(opcoes.get(chave) for chave in (
            'programa_mtp', 'manifesto_mtp', 'programa_draft', 'manifesto_draft',
            'programa_publicar', 'manifesto_publicar')):
        raise ValueError('MTP3 requires the three program/manifest pairs in the HOST command')
    if opcoes.get('prefill_grande', '0') != '2048':
        if opcoes.get('prefill_NPU') or prefill_m == BLOCO_PREFILL_EXTERNO:
            raise ValueError('NPU/bloco2048 text requires prefill_grande=2048')
        if len(quantidades) > 1 or continuacao_GPU:
            raise ValueError('multiple text requests or continuation require prefill_grande=2048')
        return list(comando), prefill_m, 'GPU_declarada'
    if any(chave in opcoes for chave in ('prefill_lote', 'pedidos', 'prefill_NPU_tokens',
                                         'prefill_prompt_tokens', 'prefill_total_tokens', 'prefill_continuacao')):
        raise ValueError('interactive text does not allow a frozen protocol or a duplicate plan')
    if (opcoes.get('modo') != 'serve' or opcoes.get('draft_cabeca', 'inteira') != 'inteira' or
            opcoes.get('quente_linhas') != CONTEXTOS_TEXTO[contexto]):
        raise ValueError('external text requires serve, full head and the context/S pair from %s' % CONTEXTOS_TEXTO)
    if usar_MTP and not opcoes.get('redraft_diretorio'):
        raise ValueError('prefill externo MTP exige prefixos redraft M1..M8')
    rotas = {descrever_rota_texto(q, bool(opcoes.get('prefill_NPU'))) for q in quantidades}
    if len(rotas) != 1:
        raise ValueError('text requests of the same process require the same route: %s' % sorted(rotas))
    prefixo = quantidades[0] // BLOCO_PREFILL_EXTERNO * BLOCO_PREFILL_EXTERNO
    chaves_NPU = ('prefill_NPU', 'prefill_NPU_camadas', 'prefill_NPU_diretorio', 'prefill_NPU_fontes')
    if opcoes.get('prefill_NPU') and (opcoes['prefill_NPU'] != 'entrada' or
                                      opcoes.get('prefill_NPU_camadas') != '0'):
        raise ValueError('NPU text allows only an explicit GDN layer-0 input')
    comando_preparado = [argumento for argumento in comando
                         if prefixo or argumento.split('=', 1)[0] not in chaves_NPU]
    comando_preparado.append('prefill_prompt_tokens=%s' % ','.join('%d' % q for q in quantidades))
    if continuacao_GPU:
        comando_preparado.append('prefill_continuacao=GPU')
    return comando_preparado, BLOCO_PREFILL_EXTERNO, rotas.pop()


def ler_opcoes(argv):
    """Opções da linha de comando do orquestrador.

    @param argv: argumentos sem o nome do programa
    @return: argparse.Namespace com pesos, comando, mensagens (lista), maximo_tokens, enable_thinking (bool ou None),
      reasoning_effort (str ou None), prefill_m, so_prompt, mtp (bool) e registro_mtp (Path ou None)
    @throws SystemExit: argparse (uso errado)
    @throws ValueError: texto e mensagens juntos ou nenhum dos dois; arquivo de mensagens sem lista
    @llmdoc `--comando-JSON` lê argv de arquivo UTF-8 sem interpretação de barras Windows;
      o ambiente é herdado do launcher. `--comando` preserva a entrada shlex legada.
      `--enable-thinking` e `--reasoning-effort` têm os nomes das variáveis do template (contrato do checkpoint);
      ausentes ficam indefinidos no template (pensa com xhigh). `--mensagens` é um JSON com a lista de
      {'role','content'[, 'reasoning_content']}, para multi-turno; `--texto` é uma conversa de um turno (com `--system`
      opcional). `--so-prompt` imprime o template renderizado e sai sem subir o host. MTP=3/k=3 é o padrão;
      `--m1` seleciona comparação e `--mtp` explicita produção. `--registro-mtp CAMINHO` grava apenas após sessão MTP.
      `--prefill-m` limita os blocos de prefill; o padrão 1 não exige suporte a `bloco` no host.
    """
    p = argparse.ArgumentParser(prog='python -m napkin.server.serve_395',
                                description='Serve gfx1151: MTP=3/k=3 by default, M1 as an explicit comparison.')
    p.add_argument('--pesos', required=True, help='checkpoint folder (tokenizer.json, tokenizer_config.json, generation_config.json)')
    origem_comando = p.add_mutually_exclusive_group()
    origem_comando.add_argument('--comando', default='', help='JSON list of arguments or a legacy shlex line with quoted paths')
    origem_comando.add_argument('--comando-JSON', type=Path, help='UTF-8 file with a JSON array of Windows arguments; environment inherited from the launcher')
    p.add_argument('--texto', help='user message (one turn)')
    p.add_argument('--system', help='system message (only with --texto)')
    p.add_argument('--mensagens', help='JSON with the message list (multi-turn)')
    p.add_argument('--maximo-tokens', type=int, default=MAXIMO_TOKENS_PADRAO, dest='maximo_tokens')
    p.add_argument('--prefill-m', type=int, choices=(1,) + tuple(reversed(BLOCOS_PREFILL)) + (BLOCO_PREFILL_EXTERNO,), default=1,
                   help='largest prefill block; 2048 selects the external route with an M1 tail')
    p.add_argument('--enable-thinking', choices=('true', 'false'), dest='enable_thinking',
                   help='template enable_thinking; absent = undefined (thinks)')
    p.add_argument('--reasoning-effort', choices=ESFORCOS_RACIOCINIO, dest='reasoning_effort',
                   help='template reasoning_effort; absent = undefined (xhigh)')
    perfil = p.add_mutually_exclusive_group()
    perfil.add_argument('--mtp', action='store_true', dest='mtp', help='MTP=3/k=3 (D42 production default)')
    perfil.add_argument('--m1', action='store_false', dest='mtp', help='explicit M1 for comparison')
    p.set_defaults(mtp=True)
    p.add_argument('--registro-mtp', type=Path, help='informational JSON destination after the session (requires --mtp)')
    p.add_argument('--so-prompt', action='store_true', dest='so_prompt', help='imprime o prompt renderizado e sai')
    o = p.parse_args(argv)
    if o.registro_mtp is not None and (not o.mtp or o.so_prompt):
        raise ValueError('--registro-mtp requires --mtp and a host session (without --so-prompt)')
    if (o.texto is None) == (o.mensagens is None):
        raise ValueError('give --texto or --mensagens (one of the two)')
    if o.mensagens is not None:
        if o.system is not None:
            raise ValueError('--system only with --texto')
        o.mensagens = json.loads(Path(o.mensagens).read_text(encoding='utf-8'))
        if not isinstance(o.mensagens, list):
            raise ValueError('--mensagens must be a JSON list')
    else:
        o.mensagens = ([{'role': 'system', 'content': o.system}] if o.system is not None else []) + \
            [{'role': 'user', 'content': o.texto}]
    if o.enable_thinking is not None:
        o.enable_thinking = o.enable_thinking == 'true'
    if not o.so_prompt and not (o.comando or o.comando_JSON):
        raise ValueError('--comando or --comando-JSON is required without --so-prompt')
    return o


def principal(argv=None, saida=None):
    """Linha de comando: uma requisição de chat pelo host, texto em streaming na saída.

    @param argv: argumentos (padrão sys.argv[1:])
    @param saida: arquivo de texto (padrão sys.stdout)
    @return: 0
    @throws ValueError: os de `ler_opcoes` e `responder`
    @throws RuntimeError: os de `ProcessoHost`
    @llmdoc Uma invocação prepara um prompt, inicia um HOST e fecha sua entrada após fim.
    """
    o = ler_opcoes(sys.argv[1:] if argv is None else argv)
    saida = sys.stdout if saida is None else saida
    if o.so_prompt:
        saida.write(montar_prompt(o.pesos, o.mensagens, **variaveis_template(o.enable_thinking, o.reasoning_effort)))
        return 0
    tokenizador = carregar_tokenizador(o.pesos)
    eos = ids_eos(o.pesos)
    ids = tokenizar(tokenizador, montar_prompt(o.pesos, o.mensagens,
                    **variaveis_template(o.enable_thinking, o.reasoning_effort)))
    if o.comando_JSON is not None:
        comando = json.loads(o.comando_JSON.read_text(encoding='utf-8'))
    else:
        comando = json.loads(o.comando) if o.comando.lstrip().startswith('[') else shlex.split(o.comando)
    if not isinstance(comando, list) or len(comando) < 2 or any(not isinstance(item, str) or not item for item in comando):
        raise ValueError('--comando requires a non-empty list of HOST and core arguments')
    comando, bloco, rota = preparar_comando_texto(comando, len(ids), o.maximo_tokens, o.prefill_m, o.mtp)
    print('serve_texto prompt_tokens=%d rota=%s MTP3=%d cabeca=inteira' % (len(ids), rota, o.mtp), file=sys.stderr)
    host = ProcessoHost(comando, mtp=o.mtp, prefill_m=bloco)
    host.iniciar()
    resposta = responder_IDs(host, tokenizador, ids, eos, o.maximo_tokens)
    try:
        for pedaco in resposta:
            saida.write(pedaco)
            saida.flush()
        saida.write('\n')
    finally:
        try:
            resposta.close()
        finally:
            try:
                host.encerrar()
            finally:
                if o.registro_mtp is not None:
                    host.gravar_registro_mtp(o.registro_mtp)
    return 0


if __name__ == '__main__':
    sys.exit(principal())
