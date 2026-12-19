"""Subprocessos `git show`/`git rev-parse` das admissões de fontes upstream sem o tool do rocprof e com cache.

Sob rocprofv3 (TRACE e, principalmente, PMC) o tool é injetado por LD_PRELOAD/ROCP_* em CADA processo filho: cada
`git show PIN:caminho` das admissões custa ~1,7 s no PMC e o worker MK faz milhares deles (r169: 481 em 14 min, ~5068
no total). Este módulo, instalado pelos owners MK no import, troca `subprocess.check_output`/`subprocess.run` só para
argv `git ... show|rev-parse ...`:

- o filho recebe o ambiente sem o tool do rocprof (LD_PRELOAD sem librocprofiler*, sem ROCP_*/ROCPROF_*/HSA_TOOLS_LIB);
- `git show <sha40>:<caminho>` (objeto imutável) é guardado por (cwd, argv) no processo; `rev-parse` nunca é cacheado.

Saídas e erros iguais aos do `git` real (mesmos bytes/texto, mesmo CalledProcessError); qualquer outro argv segue o
subprocess original intacto. Não muda o hook nem as fontes do lado BASE (instalado só por módulos do megakernel).
"""
import os
import re
import subprocess

_SHA_CAMINHO = re.compile(r'^[0-9a-f]{40}:.+')
_ORIGINAL = {}
_CACHE = {}
ESTADO = {'chamadas': 0, 'acertos': 0}


def ambiente_sem_perfil(env=None):
    """Cópia do ambiente sem as variáveis que injetam o tool do rocprof em processos filhos."""
    base = dict(os.environ if env is None else env)
    for k in list(base):
        if k.startswith(('ROCP_', 'ROCPROF', 'ROCPROFILER')) or k == 'HSA_TOOLS_LIB':
            del base[k]
    if 'LD_PRELOAD' in base:
        resto = [x for x in base['LD_PRELOAD'].split(':') if x and 'rocprofiler' not in os.path.basename(x)]
        if resto:
            base['LD_PRELOAD'] = ':'.join(resto)
        else:
            del base['LD_PRELOAD']
    return base


def _git(argv):
    """(subcomando, cacheável) para argv de git show/rev-parse; None para o resto."""
    if not isinstance(argv, (list, tuple)) or not argv or argv[0] != 'git':
        return None
    resto = list(argv[1:])
    while len(resto) >= 2 and resto[0] == '-C':
        resto = resto[2:]
    if not resto or resto[0] not in ('show', 'rev-parse'):
        return None
    return resto[0], resto[0] == 'show' and len(resto) == 2 and bool(_SHA_CAMINHO.match(resto[1]))


def _check_output(argv, *a, **kw):
    g = _git(argv)
    if g is None:
        return _ORIGINAL['check_output'](argv, *a, **kw)
    ESTADO['chamadas'] += 1
    kw['env'] = ambiente_sem_perfil(kw.get('env'))
    if not g[1] or a or set(kw) - {'cwd', 'env', 'text', 'timeout', 'universal_newlines'}:
        return _ORIGINAL['check_output'](argv, *a, **kw)
    chave = (os.path.realpath(kw.get('cwd') or os.getcwd()), tuple(argv))
    if chave not in _CACHE:
        _CACHE[chave] = _ORIGINAL['check_output'](argv, cwd=kw.get('cwd'), env=kw['env'],
                                                  timeout=kw.get('timeout'))
    else:
        ESTADO['acertos'] += 1
    raw = _CACHE[chave]
    return raw.decode() if kw.get('text') or kw.get('universal_newlines') else raw


def _run(argv, *a, **kw):
    if _git(argv) is not None:
        ESTADO['chamadas'] += 1
        kw['env'] = ambiente_sem_perfil(kw.get('env'))
    return _ORIGINAL['run'](argv, *a, **kw)


def instalar():
    """Idempotente: substitui subprocess.check_output/run no processo (só muda argv git show/rev-parse)."""
    if _ORIGINAL:
        return False
    _ORIGINAL.update(check_output=subprocess.check_output, run=subprocess.run)
    subprocess.check_output = _check_output
    subprocess.run = _run
    return True
