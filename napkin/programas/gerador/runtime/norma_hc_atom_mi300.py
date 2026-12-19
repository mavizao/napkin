"""Contratos, alvos e listas HC (norma Gemma, GEMMs down/up/inject, residuais) do encaixe composto.

Responsabilidades:
- `AlvoHC`, `alvos_hc_48`, `modelo_alvo`, `alias_frame_hc`: alvos HC do passo e aliases dos operadores;
- `conferir_upstream`, `conferir_fontes_hc`, `conferir_vistas_fused_w_cat`: fontes e métodos literais do ATOM pinado;
- `plano_norma`, `emitir_norma_hc`, `emitir_gemm_hc`, `emitir_residual_hc`, `grafo_hc_48`, `conferir_lista_hc`: listas
  HC emitidos no programa do encaixe (runtime/forward_composto_mi300.py) e no harness R63.

Importação só metadata, sem Torch/HIP.

@package napkin.programas.gerador.runtime
@llmdoc O fallback de qualquer forma fora do contrato é o Original do ATOM.
"""
import contextlib
import contextvars
import hashlib
from pathlib import Path
import struct
import subprocess
import types
from dataclasses import dataclass

from .qsa_atom_emprestada_mi300 import ATOM, _codigo
from runtime.git_sem_perfil_mi300 import instalar as _instalar_git_sem_perfil
from modelo.dimensoes_modelo import dimensao
_instalar_git_sem_perfil()  # git show/rev-parse das admissões sem o tool do rocprof; show por SHA em cache

UPSTREAM = ('atom/model_ops/qwen4_exp/hyperconnection.py',
            'atom/model_ops/triton_gemma_rmsnorm.py')
RAMOS_HC = ('attn_hyper_connection', 'mlp_hyper_connection')
# SHA-256 dos arquivos reais de cada checkout ATOM pinado (alvo_gpu.BACKENDS[...].pins['ATOM']).
# Além de UPSTREAM/gated.py, o rocm101 (ATOM df4829e7) fecha os arquivos que decidem se os
# métodos encaixados são de fato chamados no decode (DecoderLayer fused_hc, mix_fused, PR5820).
FONTES_HC_POR_BACKEND = {
    'fp8-mi300-r4': {
        'atom/model_ops/qwen4_exp/hyperconnection.py': '41bcb8425bdf29d1e67365fa6bae622371a240f0cf254522fd76c1cd9b206177',
        'atom/model_ops/triton_gemma_rmsnorm.py': 'a3a0c950b8095d625bfda6c97c8f0390384da5c162fad44290a4b4e85a3e8f4b',
        'atom/model_ops/qwen4_exp/ops/gated.py': 'c60eab7e45c37be9ef18c54b56fc74dcaeb2bc8766fb1c40e9e3abb79d2e3998'},
    'rocm101': {
        'atom/model_ops/qwen4_exp/hyperconnection.py': '113601750ef79804509e3a4354c58364f7257e77828f67292b3d39223c654fbb',
        'atom/model_ops/triton_gemma_rmsnorm.py': 'a3a0c950b8095d625bfda6c97c8f0390384da5c162fad44290a4b4e85a3e8f4b',
        'atom/model_ops/qwen4_exp/ops/gated.py': 'c60eab7e45c37be9ef18c54b56fc74dcaeb2bc8766fb1c40e9e3abb79d2e3998',
        'atom/model_ops/qwen4_exp/ops/hc_fused.py': '8f132f5aeb73978c80070a1c7af84d5ac00c82adc79f2623b4c6e9a1037c6ad4',
        'atom/model_ops/pr5820_ops.py': 'd8d53df80999bb780f6ac7fbb99155edbadf44c20f413340ec24e6448287a5cd',
        'atom/models/qwen4_exp.py': '86d945f3ec6968553e32cc8886599fefdf892a63c5bb46e52747a66e00a6693d',
        'atom/models/qwen4_exp_mtp.py': 'f765e9b1fb4601ba758c25c3269cd9a580b18bd32eb2cef7253dff10874c2410'}}


def pin_atom():
    """HEAD exigido do checkout ATOM importado: pin do backend ativo (sem herdar o de outro backend)."""
    from .alvo_gpu import backend
    b = backend()
    if Path(b.atom).resolve() != Path(ATOM).resolve():
        raise ValueError('Backend ATOM ativo diverge do checkout importado pelo owner QSA')
    return b.pins['ATOM']


def fontes_hc_backend():
    from .alvo_gpu import por_backend
    return por_backend(FONTES_HC_POR_BACKEND)


def conferir_fontes_hc(nomes):
    """Bytes de HEAD == git show PIN e SHA-256 igual à tabela do backend ativo."""
    pin, tabela = pin_atom(), fontes_hc_backend()
    if subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ATOM, text=True).strip() != pin:
        raise ValueError('ATOM pinado do backend exigido (%s)' % pin)
    hashes = {}
    for name in nomes:
        if name not in tabela:
            raise ValueError('Fonte HC sem SHA pinado no backend: ' + name)
        raw = (ATOM / name).read_bytes()
        if raw != subprocess.check_output(['git', 'show', pin + ':' + name], cwd=ATOM):
            raise ValueError('Fonte upstream HC alterada: ' + name)
        hashes[name] = hashlib.sha256(raw).hexdigest()
        if hashes[name] != tabela[name]:
            raise ValueError('SHA-256 HC diverge do pin do backend: ' + name)
    return hashes


def conferir_vistas_fused_w_cat(hc, alias):
    """ATOM df4829e7: `process_weights_after_loading` concluído e down/inject como vistas de `fused_w_cat`.

    O Original lê `fused_w_cat` [324|320, 10240] (down 320 linhas + inject 4) no `mix_fused`; os parâmetros
    `input_mix_weight_down`/`block_inject_weight` são vistas de linhas dele. Um encaixe que lesse outra cópia
    (ou um peso desalinhado) não seria o mesmo dado do Original. Devolve o resumo da conferência.
    """
    fused = getattr(hc, 'fused_w_cat', None)
    rank = getattr(hc, 'fused_rank', None)
    if fused is None or rank != 320:
        raise ValueError('HC ' + alias + ' exige process_weights_after_loading concluído '
                         '(fused_w_cat [down|inject]) antes da admissão')
    down = hc.input_mix_weight_down.weight
    inject = hc.block_inject_weight
    linhas = 324 if inject is not None else 320
    if (tuple(fused.shape) != (linhas, 10240) or not fused.is_contiguous()
            or down.data_ptr() != fused.data_ptr() or tuple(down.shape) != (320, 10240)
            or inject is not None and (tuple(inject.weight.shape) != (4, 10240)
                or inject.weight.data_ptr() != fused.data_ptr() + 320 * 10240 * fused.element_size())):
        raise ValueError('Pesos HC ' + alias + ' não são as vistas de fused_w_cat lidas pelo Original')
    return {'alias': alias, 'linhas': linhas, 'rank': rank, 'inject': inject is not None,
            'fused_w_cat_ptr': fused.data_ptr()}


@dataclass(frozen=True)
class AlvoHC:
    """Um módulo original, sem roteador ou código copiado por alias."""
    camada: int | None = 0
    ramo: str = 'attn_hyper_connection'
    modelo: str = 'target'

    def __post_init__(self):
        if self.modelo not in ('target', 'draft'):
            raise ValueError('Owner HC target/draft explícito exigido')
        if self.ramo == 'final':
            if self.camada is not None:
                raise ValueError('Mixer final exige camada=None')
        elif (self.ramo not in RAMOS_HC or type(self.camada) is not int
              or not 0 <= self.camada < 48):
            raise ValueError('Alvo HC target: camada inteira0–47 e ramo original')
        if self.modelo == 'draft' and self.camada not in (0, None):
            raise ValueError('Draft MTP possui somente model.layers.0, lógico48')

    @property
    def alias(self):
        return ('draft::' if self.modelo == 'draft' else '') + self.alias_local

    @property
    def alias_local(self):
        return ('model.hyper_connection_mixer' if self.ramo == 'final'
                else 'model.layers.%d.%s' % (self.camada, self.ramo))

    def metadata(self, *, norma_final_target=False):
        return {'camada': self.camada, 'ramo': self.ramo, 'alias': self.alias,
                'has_block_inject': self.ramo != 'final',
                'owner_norma': 'ROOT readonly' if self.ramo == 'final' and self.modelo == 'target' and not norma_final_target else 'OWN60 HC',
                'modelo': self.modelo, 'camada_logica': 48 if self.modelo == 'draft' and self.camada == 0 else self.camada}

    def resolver(self, model):
        hc = (model.model.hyper_connection_mixer if self.ramo == 'final'
              else getattr(model.model.layers[self.camada], self.ramo))
        if self.ramo == 'final' and hc.block_inject_weight is not None:
            raise ValueError('Mixer final ATOM922 não possui block_inject_weight')
        return hc


def selecionar_alvos(*, camadas=(0,), ramos=('attn_hyper_connection',), mixer_final=False,
                     draft_hc=False):
    n_camadas = dimensao('CAMADAS')
    if (type(camadas) not in (list, tuple) or type(ramos) not in (list, tuple)
            or type(mixer_final) is not bool or not ramos
            or any(type(n) is not str or n not in RAMOS_HC for n in ramos)
            or any(type(i) is not int or not 0 <= i < n_camadas for i in camadas)
            or len(set(camadas)) != len(camadas) or len(set(ramos)) != len(ramos)
            or type(draft_hc) is not bool or not camadas and not mixer_final and not draft_hc):
        raise ValueError(f'Seleção HC tipada/única de camadas 0..{n_camadas - 1}/ramos/final exigida')
    return (tuple(AlvoHC(i, n) for i in camadas for n in ramos)
            + ((AlvoHC(None, 'final'),) if mixer_final else ())
            + (tuple(AlvoHC(0, n, 'draft') for n in RAMOS_HC)
               + (AlvoHC(None, 'final', 'draft'),) if draft_hc else ()))


def modelo_alvo(model, draft_model, alvo):
    if alvo.modelo == 'draft':
        if draft_model is None:
            raise ValueError('Opt-in draft HC exige modelo real do drafter')
        return draft_model
    return model


def conferir_upstream(norm):
    """Pin, fontes literais e método ligado à norma do modelo original."""
    hashes = conferir_fontes_hc(UPSTREAM)
    path = ATOM / UPSTREAM[0]
    expected = _codigo(_codigo(compile(path.read_bytes(), str(path), 'exec', dont_inherit=True),
                              'Qwen4ExpGroupedRMSNorm'), 'forward')
    fn = norm.forward
    if (type(fn) is not types.MethodType or fn.__self__ is not norm
            or fn.__func__.__code__ != expected
            or Path(fn.__func__.__globals__.get('__file__', '')).resolve() != path):
        raise ValueError('Forward HC original ligado exigido')
    return hashes


def plano_norma(*, tokens, hidden=2560, grupos=4, epsilon=1e-6, peso_dtype='bf16'):
    if (type(tokens) is not int or not 1 <= tokens <= max(tokens_hc_admitidos())
            or type(hidden) is not int or hidden != 2560
            or type(grupos) is not int or grupos != 4
            or type(epsilon) not in (float, int) or epsilon != 1e-6
            or peso_dtype not in ('bf16', 'f32')):
        raise ValueError('Contrato HC ATOM922 T1-32/4x2560/epsilon1e-6 exigido')
    return {'tokens': tokens, 'hidden': hidden, 'grupos': grupos, 'epsilon': epsilon,
            'peso_dtype': peso_dtype, 'entrada_shape': (tokens, hidden * grupos),
            'peso_shape': (hidden * grupos,), 'saida_dtype': 'bf16',
            'eps_bits': struct.unpack('<I', struct.pack('<f', epsilon))[0]}


def emitir_norma_hc(p, construtor, entrada, peso, saida, *, prefixo='hc.norm.', combine_original=False):
    """Emite na lista do caller; admissão BF16 composta continua no owner HOST.

    C5 (gfx950, NaN): `combine_original=True` marca (HC=4) a norma que o Original faz no `_hc_combine_norm_kernel`
    (COMBINE=0: módulo do target sem combine pendente); sem a marca, a ordem do `_gemma_rmsnorm_kernel` (cabeça, draft,
    PLE). As duas diferem só no src0 do row_bcast15 (native/gfx950/hc_bits_cdna4.h, norma_hc_totais). No gfx942 a marca não
    é emitida (lista de antes)."""
    from grafo.abi import CORPO_NORMA_HC_BF16_TREE
    from grafo.decode import acessos_norma, produtores_norma
    from grafo.descritores import Opcode
    if p != plano_norma(tokens=p['tokens'], peso_dtype=p['peso_dtype']):
        raise ValueError('Plano HC divergente')
    for b in (entrada, peso, saida):
        if not 0 <= b.id < len(construtor.buffers) or construtor.buffers[b.id] is not b:
            raise ValueError('Buffer HC não pertence ao construtor do caller')
    if (entrada.elementos != p['tokens'] * 10240 or saida.forma != entrada.forma
            or peso.elementos != 10240 or entrada.dtype != 'bf16' or saida.dtype != 'bf16'
            or peso.dtype != p['peso_dtype'] or peso.categoria != 'peso'
            or saida.categoria in ('peso', 'entrada') or type(prefixo) is not str or not prefixo):
        raise ValueError('Contrato dos buffers HC divergente')
    if any(construtor.escritas[saida.id].sobrepostos(0, saida.elementos)):
        raise ValueError('Saída HC composta exige writer único, sem reutilização de arena')
    n = p['hidden']
    rows = p['tokens'] * p['grupos']
    # R72 opt-in: só os writers da faixa lida (inferidos pelo Construtor); padrão = todos os writers do X.
    deps = () if _HC_DEPS_PRECISAS.get() else produtores_norma(construtor, entrada)
    if type(combine_original) is not bool:
        raise ValueError('combine_original exige bool literal')
    marca = {'HC': 4} if combine_original and gsu_gemm_hc() is GSU_GEMM_HC_GFX950 else {}
    return tuple(construtor.tarefa(prefixo + str(row), Opcode.NORMA, quantidade=n,
                    acessos=acessos_norma(entrada, peso, saida, linha=row, grupos=p['grupos']),
                    dependencias=deps, parametros={'GEMMA': 1, 'EPS_BITS': p['eps_bits'],
                                                   'CORPO': CORPO_NORMA_HC_BF16_TREE, **marca})
                 for row in range(rows))


# Etapa U1 da unificação (D-R28-3): um único child persistente com todas as
# normas HC do passo de decode. O que NÃO entra nesta lista permanece nos owners
# atuais (parent hipGraph/Original): HC down/up/inject/mix, GDN (conv, gating,
# recorrência, publicação), QSA, MoE, PLE, embedding/lm_head/argmax e MTP.
LIMITES_U1 = {
    'etapa': 'U1-normas-hc-child-unico',
    'inclui': ['NORMA Gemma HC BF16 4x2560 (CORPO=1) das 48 camadas target (attn/mlp)',
               'norma do mixer final target', 'normas draft MTP (attn/mlp/final da camada lógica 48)'],
    'exclui': ['HC down/up/inject/mix', 'GDN conv/gating/recorrência/publicação', 'QSA', 'MoE',
               'PLE', 'embedding/lm_head/argmax', 'MTP controle/propose', 'prefill'],
    'entradas': 'cada norma lê seu próprio buffer de entrada produzido pelo parent antes do child '
                '(categoria entrada, readonly no child); modo encadeado é contrato sintético '
                'x_k = y_{k-1} para exercitar RAW direto com writer único',
    'reuso_arena': False, 'writer_unico_por_faixa': True,
    'numerica_comprovada': False, 'producao_comprovada': False, 'forward48_comprovado': False}


def alvos_normas_hc_48():
    """Normas HC do passo: 2*CAMADAS target (camadas x attn/mlp), mixer final e 3 draft."""
    n_camadas = dimensao('CAMADAS')
    alvos_target = 2 * n_camadas + 1
    alvos = selecionar_alvos(camadas=tuple(range(n_camadas)), ramos=RAMOS_HC, mixer_final=True, draft_hc=True)
    if len(alvos) != alvos_target + 3 or sum(a.modelo == 'target' for a in alvos) != alvos_target:
        raise ValueError(f'Cobertura HC do passo deve ser {alvos_target} target + 3 draft')
    return alvos


def grafo_normas_hc_48(*, tokens, peso_dtype='bf16', encadeado=False):
    """Uma lista com as 100 normas HC; bindings globais (um id por buffer da lista inteira).

    Modo independente (produção U1): sem arestas entre normas; FIM depende de todas.
    Modo encadeado (sintético): y_{k-1} alimenta x_k, RAW direto por faixa, sem reuso.
    """
    from grafo.descritores import Construtor, Grafo, Opcode
    from grafo.validacao import validar
    if type(encadeado) is not bool:
        raise ValueError('Modo encadeado exige bool literal')
    p = plano_norma(tokens=tokens, peso_dtype=peso_dtype)
    if p['peso_dtype'] != 'bf16':
        raise ValueError('Child único HC composto exige peso BF16 (admissão HOST composta)')
    construtor = Construtor()
    normas, anterior = [], None
    for ordem, alvo in enumerate(alvos_normas_hc_48()):
        base = alvo.alias + '.hc_norm'
        entrada = (anterior if encadeado and anterior is not None else
                   construtor.buffer(base + '.input', p['entrada_shape'], 'bf16', 'entrada'))
        peso = construtor.buffer(base + '.weight', p['peso_shape'], 'bf16', 'peso')
        saida = construtor.buffer(base + '.saida', p['entrada_shape'], 'bf16')
        tarefas = emitir_norma_hc(p, construtor, entrada, peso, saida, prefixo=base + '.')
        normas.append({'ordem': ordem, 'alias': alvo.alias, 'modelo': alvo.modelo, 'ramo': alvo.ramo,
                       'camada_logica': alvo.metadata()['camada_logica'],
                       'entrada': entrada.id, 'peso': peso.id, 'saida': saida.id,
                       'tarefas': [tarefas[0].id, tarefas[-1].id]})
        anterior = saida
    construtor.tarefa('fim', Opcode.FIM,
                      dependencias=tuple(t.id for t in construtor.tarefas if t.opcode == Opcode.NORMA))
    graph = Grafo(construtor.buffers, construtor.tarefas,
                  {'prova': 'normas-hc-48-u1', 'lote': tokens, 'encadeado': encadeado,
                   'normas': normas, 'target': 97, 'draft': 3, 'limites': LIMITES_U1})
    validar(graph)
    return graph


def planejar_vinculos_normas_hc_48(graph):
    """(elementos, dtype, imutavel) por buffer, na ordem dos ids globais; endereços vêm do caller."""
    codigo = {'f32': 1, 'bf16': 2}
    return [(b.elementos, codigo[b.dtype], int(b.categoria in ('peso', 'entrada'))) for b in graph.buffers]


# Etapa U2 (D-R28-3): o bloco HyperConnection inteiro de cada módulo numa lista
# persistente com bindings globais. Mesma ordem/contratos do Qwen4ExpHyperConnection.mix/combine do ATOM:
#   mix(X):     NORMA(CORPO1) → GEMM down(CORPO2) → HC_ATIVAR → GEMM up(CORPO2) → HC_MISTURAR
#   combine:    GEMM inject(CORPO2, lê normed) → HC_INJETAR(X, bloco, raw) → X'
# O bloco (atenção GDN/QSA ou MoE) entre mix e combine continua Original: é o
# único ponto externo e define as fronteiras de segmento (um child por fronteira).
LIMITES_U2 = {
    'etapa': 'U2-bloco-hc-lista-unica',
    'inclui': ['NORMA Gemma HC BF16 4x2560 (CORPO=1)',
               'GEMM HC down 10240→320, up 320→10240, inject 10240→4 (CORPO=2, árvore r2 gemm_bf16_tile, '
               'publicação BF16 RNE fundida no lugar do Tensor.copy_ do caller)',
               'HC_ATIVAR scaled_silu HC4 BF16', 'HC_MISTURAR mix_gated_mean HC4 BF16',
               'HC_INJETAR combine_inject HC4 BF16',
               '96 módulos target (48 camadas x attn/mlp) + mixer final target; draft camada lógica 48 (attn/mlp/final)'],
    'exclui': ['GDN conv/gating/recorrência/publicação (bloco attn de camadas lineares)',
               'QSA (bloco attn de camadas full)', 'MoE (bloco mlp)', 'PLE', 'norma final/embedding/lm_head/argmax',
               'MTP controle/propose/fc', 'prefill'],
    'pontos_externos': 'saída de cada bloco (M x 2560 BF16) é produzida pelo Original entre o mix e o combine '
                       'do mesmo módulo; na lista inteira é buffer de entrada readonly (sintético até U3)',
    'child_por_passo': 'lista inteira só é executável num child quando os blocos estiverem na mesma lista (U3); '
                       'em U2 o encaixe serving é um child por fronteira de bloco (segmento)',
    'reuso_arena': False, 'writer_unico_por_faixa': True, 'dependencias': 'RAW diretas; WAR recusado (sem versão)',
    'numerica_comprovada': False, 'producao_comprovada': False, 'forward48_comprovado': False}

TOKENS_HC_U2 = (1, 2, 3, 4, 5, 6, 7, 8, 12, 16, 20, 24, 28, 32)
# PORTE-395: no gfx1151 (teto de M 64, prefill em bloco) o HC também admite 36..64 de 4 em 4.
TOKENS_HC_GFX1151 = TOKENS_HC_U2 + tuple(range(36, 65, 4))


def tokens_hc_admitidos():
    """M admitidos pelo HC U2 no alvo resolvido.

    @return: tuple (TOKENS_HC_U2 nos CDNA; TOKENS_HC_GFX1151 quando o teto do alvo é 64)
    """
    from runtime.recorte_grid import m_maximo
    return TOKENS_HC_GFX1151 if m_maximo() == 64 else TOKENS_HC_U2
CONTRATOS_GEMM_HC = {'down': ('input_mix_weight_down', dimensao('HC_POSTO'), dimensao('HC_LARGURA')),
                     'up': ('input_mix_weight_up', dimensao('HC_LARGURA'), dimensao('HC_POSTO')),
                     'inject': ('block_inject_weight', dimensao('HC_RAMOS'), dimensao('HC_LARGURA'))}


def alvos_hc_48(*, draft=True):
    """Módulos HC target (ordem do forward: 2*CAMADAS + 1) e, opcionalmente, os 3 draft depois."""
    if type(draft) is not bool:
        raise ValueError('Opt-in draft exige bool literal')
    n_camadas = dimensao('CAMADAS')
    alvos_target = 2 * n_camadas + 1
    alvos = selecionar_alvos(camadas=tuple(range(n_camadas)), ramos=RAMOS_HC, mixer_final=True, draft_hc=draft)
    if len(alvos) != (alvos_target + 3 if draft else alvos_target) or sum(a.modelo == 'target' for a in alvos) != alvos_target:
        raise ValueError(f'Cobertura HC do passo deve ser {alvos_target} target (+3 draft)')
    return alvos


def tarefas_hc_por_modulo(tokens, *, final=False):
    """Contagem estática por módulo HC (sem FIM)."""
    if type(tokens) is not int or not 1 <= tokens <= 32:
        raise ValueError('HC U2 admite T1-32')
    blocos = (tokens + 15) // 16
    gemm = {n: blocos * ((CONTRATOS_GEMM_HC[n][1] + 15) // 16) for n in CONTRATOS_GEMM_HC}
    r = {'NORMA': 4 * tokens, 'GEMM_down': gemm['down'], 'HC_ATIVAR': tokens, 'GEMM_up': gemm['up'],
         'HC_MISTURAR': 5 * tokens, 'GEMM_inject': 0 if final else gemm['inject'],
         'HC_INJETAR': 0 if final else 5 * tokens}
    r['total'] = sum(r.values())
    return r


# R72: GSU do hipBLASLt Original por projeção (gemm_bf16_tile_hc_original): (DepthU, GSU).
GSU_GEMM_HC = {'down': (512, 6), 'inject': (256, 13)}
# gfx950 (FICHAS-GFX950-GEMM-BF16.md F1): o Original funde [down|inject] num GEMM N324 do hipBLASLt (MT16x16x128
# LSU1, blocos K128, G fatias + PostGSU16); a árvore por elemento não depende de N, então down e inject usam o
# mesmo (128, G). G = 10 [LIDO 14/10/2026: TENSILE_DB, gsu=10 e skGrid 210=21x10 em M1/2/4/8]. Espelhos:
# MK_HC_GSU_G_GFX950 em native/gfx950/gemm_hc_gsu_r72.h (device) e native/gfx950/norma_hc_atom.h (HOST).
HC_GSU_G_GFX950 = 10
GSU_GEMM_HC_GFX950 = {'down': (128, HC_GSU_G_GFX950), 'inject': (128, HC_GSU_G_GFX950)}


# PORTE-395 (gfx1151, grid persistente 80 pela sonda da F4): split K casado com o grid, não com o Tensile do MI300.
# down N320 = 20 tiles N16 x GSU 4 = 80 fatias, uma onda do grid; inject N4 = 1 tile x 8 fatias (1280 de K cada, peso
# de 80 KB, nó de latência). [E] escolha pela conta do grid; o corpo W8A16 da F3 lê a fatia [K_INICIO, +K_QUANTIDADE).
GSU_GEMM_HC_GFX1151 = {'down': (512, 4), 'inject': (256, 8)}


def gsu_gemm_hc(alvo=None):
    """(DepthU, GSU) do GEMM HC por projeção no alvo resolvido (runtime/alvo_gpu.py: parâmetro > MK_ALVO_GPU > KFD).

    @param alvo: nome do alvo ou None (alvo resolvido)
    @return: dict projeção -> (DepthU, GSU)
    @throws ValueError: alvo sem geometria GSU
    @llmdoc gfx942 = Original hipBLASLt (512, 6)/(256, 13); gfx950 = (128, 10) do N324 fundido; gfx1151 = split K
        pelo grid 80 (GSU_GEMM_HC_GFX1151).
    """
    from runtime.alvo_gpu import resolver_alvo
    gfx = alvo if type(alvo) is str else resolver_alvo().gfx
    if gfx == 'gfx942':
        return GSU_GEMM_HC
    if gfx == 'gfx950':
        return GSU_GEMM_HC_GFX950
    if gfx == 'gfx1151':
        return GSU_GEMM_HC_GFX1151
    raise ValueError('GSU HC sem geometria para o alvo ' + str(gfx))
# PORTE-HC-RESTO (gfx950, ficha GEMM BF16 F12): fora do mix_fused do target (cabeça = compute_logits -> mix(), draft =
# mix()/combine()), o Original chama tgemm.mm em down N320 e inject N4 separados, que caem no FlyDSL ksd G8 (split-K
# atômico BF16 com 8 fatias, CSV bf16_tuned_gemm do campeão). Esses GEMMs vão como GEMM CORPO 2 com PARTES=8 (o device
# escolhe SPLITK G8; D-MI350-5), sem as fatias GSU do HC fundido. Só no alvo gfx950; no gfx942 a lista não muda.
HC_SPLITK_G_GFX950 = 8
_HC_NAO_FUNDIDO = contextvars.ContextVar('hc_nao_fundido_gfx950', default=False)


@contextlib.contextmanager
def hc_nao_fundido_ativo(ativo=True):
    """Módulos HC da cabeça/draft (mix()/combine() do Original): down/inject não fundidos no gfx950."""
    if type(ativo) is not bool:
        raise ValueError('hc_nao_fundido exige bool literal')
    tok = _HC_NAO_FUNDIDO.set(ativo)
    try:
        yield ativo
    finally:
        _HC_NAO_FUNDIDO.reset(tok)


def hc_nao_fundido_gfx950(projecao):
    """True quando o GEMM HC (down/inject) do contexto é o não fundido do gfx950 (PARTES=8)."""
    return bool(_HC_NAO_FUNDIDO.get()) and projecao in GSU_GEMM_HC and gsu_gemm_hc() is GSU_GEMM_HC_GFX950


# C5 (gfx950): na BASE campeã (ATOM df4829e74, ATOM_PR5820_HC=1) o mix() da cabeça e do draft chama o FlyDSL hc_mix
# do PR5820 (aiter/ops/flydsl/hc_mix.py) quando 1 <= M <= 16: down split-K 64 em parciais F32, soma + silu, up com o
# gate e a média dos 4 ramos (ficha em docs/entregas/PORTE-HC-GFX950.md §7; corpo native/gfx950/hc_mix_cdna4.h). Acima de
# M=16 o Original volta ao mix de antes (ksd G8 + _mix_gated_mean). Só no alvo gfx950.
HC_MIX_M_MAX = 16
HC_MIX_SPLIT = 64
HC_MIX_SPLITS_TAREFA = 8
HC_MIX_UNIDADES_TAREFA = 32


def hc_mix_gfx950(tokens):
    """True quando o mix() não fundido (cabeça/draft) desta forma é o hc_mix FlyDSL do Original gfx950."""
    return (bool(_HC_NAO_FUNDIDO.get()) and 1 <= tokens <= HC_MIX_M_MAX
            and gsu_gemm_hc() is GSU_GEMM_HC_GFX950)


def emitir_hc_mix(c, nome, normed, w_down, silu, w_up, mixed, *, tokens):
    """Tarefas do hc_mix (down, soma+silu, up+gate+média) de `tokens` <= 16 linhas; devolve (down, soma, up)."""
    from grafo.descritores import Acesso, Modo, Opcode
    m = tokens
    if (not 1 <= m <= HC_MIX_M_MAX or normed.forma != (m, 10240) or w_down.forma != (320, 10240)
            or w_up.forma != (10240, 320) or silu.forma != (m, 320) or mixed.forma != (m, 2560)
            or any(b.dtype != 'bf16' for b in (normed, w_down, silu, w_up, mixed))):
        raise ValueError('Contrato hc_mix M<=16 divergente: ' + nome)
    for b in (silu, mixed):
        if any(c.escritas[b.id].sobrepostos(0, b.elementos)):
            raise ValueError('Saída hc_mix exige writer único, sem reuso de arena: ' + b.nome)
    parc = c.buffer(nome + '.parciais', (320 // 16 * HC_MIX_SPLIT * m * 16,), 'f32', 'intermediario')
    base = {'M': m, 'HC': 4, 'PARTES': HC_MIX_SPLIT, 'CORPO': 1}
    down, soma, up = [], [], []
    for n0 in range(0, 320, 16):
        nt = n0 // 16
        for s0 in range(0, HC_MIX_SPLIT, HC_MIX_SPLITS_TAREFA):
            down.append(c.tarefa('%s.down.%d.%d' % (nome, n0, s0), Opcode.GEMM_PARCIAL, cabeca=s0, inicio=n0,
                quantidade=16, acessos=(Acesso(normed.id, Modo.LER, 0, m * 10240),
                                        Acesso(w_down.id, Modo.LER, n0 * 10240, 16 * 10240),
                                        Acesso(parc.id, Modo.GRAVAR, (nt * HC_MIX_SPLIT + s0) * m * 16,
                                               HC_MIX_SPLITS_TAREFA * m * 16)),
                parametros={**base, 'N': 320, 'K': 10240}))
    for n0 in range(0, 320, 16):
        nt = n0 // 16
        soma.append(c.tarefa('%s.soma.%d' % (nome, n0), Opcode.SOMAR_PARCIAIS, inicio=n0, quantidade=16,
            acessos=(Acesso(parc.id, Modo.LER, nt * HC_MIX_SPLIT * m * 16, HC_MIX_SPLIT * m * 16),)
            + tuple(Acesso(silu.id, Modo.GRAVAR, r * 320 + n0, 16) for r in range(m)),
            parametros={**base, 'N': 320, 'K': 10240}))
    for c0 in range(0, 2560, HC_MIX_UNIDADES_TAREFA):
        up.append(c.tarefa('%s.up.%d' % (nome, c0), Opcode.HC_MISTURAR, inicio=c0, quantidade=HC_MIX_UNIDADES_TAREFA,
            acessos=(Acesso(silu.id, Modo.LER, 0, m * 320), Acesso(normed.id, Modo.LER, 0, m * 10240))
            + tuple(Acesso(w_up.id, Modo.LER, (b * 2560 + c0) * 320, HC_MIX_UNIDADES_TAREFA * 320) for b in range(4))
            + tuple(Acesso(mixed.id, Modo.GRAVAR, r * 2560 + c0, HC_MIX_UNIDADES_TAREFA) for r in range(m)),
            parametros={**base, 'N': 10240, 'K': 320}))
    return tuple(down), tuple(soma), tuple(up)


# C2 (porte-bf16-resto, TENSILE_DB): no HC fundido N324 o Original gfx950 usa GSU=10+PostGSU só com M<16; em M>=16
# (B4 M=16, M=32) troca para MT16x16x512 LSU4 Stream-K de 2 vias, sem Post. Sem o GSU R72 essas formas vão como GEMM
# CORPO 2 (o device escolhe pela forma em escolher_arvore_gfx950); com o GSU R72 (produção) vão como as partes DEF-HC
# abaixo. Espelhos: validar_gemm_hc_gsu (device) e hc_composto::gemm_gsu (HOST), com a mesma regra por M.
HC_STREAMK_M_MIN_GFX950 = 16
# DEF-HC (TABELA-OPERADOR-P1, B4 +9,54 ms): o Stream-K LSU4 de 2 vias do Original (MT16x16x512, ItersPerTile 20,
# SKItersPerWG 10, sem PostGSU) vira PARTES tarefas paralelas por tile, como as fatias GSU: a parte g = 4h + s calcula
# a cadeia LSU s da metade h de K (blocos K512 [10h, 10h+10), sub-bloco K128 s de cada bloco) e grava o parcial F32; a
# soma do tile faz (((p0+p1)+p2)+p3) + (((p4+p5)+p6)+p7), o epílogo Tensile (+0) e publica com v_cvt_pk_bf16_f32. São
# as MFMA e as somas de gemm_bf16_tile_k32_sk2_lsu4 (mi350/gemm_bf16.h), na mesma ordem: bits iguais por construção.
# Antes era uma tarefa por tile com as 8 cadeias em série (66-69 µs, três vezes por camada no CP do t4c0).
HC_SK2_BLOCO_GFX950 = 512
HC_SK2_PARTES_GFX950 = 8


def fatias_sk2_lsu4(k, bloco=HC_SK2_BLOCO_GFX950):
    """Faixas K [k0, k1) das partes do Stream-K LSU4 de 2 vias (DEF-HC): parte g = 4h + s cobre a metade h
    (nit = K/bloco blocos, metade 0 = nit//2 blocos, metade 1 = o resto); a cadeia s sai de g % 4 no device."""
    if k % bloco:
        raise ValueError('Stream-K HC sem cauda: K%DepthU != 0')
    nit = k // bloco
    h = nit // 2
    metades = ((0, h * bloco), (h * bloco, k))
    return tuple(metades[g // 4] for g in range(HC_SK2_PARTES_GFX950))


def hc_fundido_streamk_gfx950(projecao, tokens):
    """True quando o GEMM HC fundido (down/inject) desta forma é o Stream-K LSU4 do Original gfx950 (sem GSU)."""
    return (projecao in GSU_GEMM_HC and tokens >= HC_STREAMK_M_MIN_GFX950 and not _HC_NAO_FUNDIDO.get()
            and gsu_gemm_hc() is GSU_GEMM_HC_GFX950)


# R72: opt-in da lista (padrão desligado = lista/SHA de antes). Vale para todo emitir_gemm_hc chamado dentro do
# contexto, inclusive os módulos HC do draft emitidos por produtores aninhados (saida_composta_u6_mi300).
_GEMM_HC_GSU = contextvars.ContextVar('gemm_hc_gsu_r72', default=False)


@contextlib.contextmanager
def gemm_hc_gsu_ativo(ativo=True):
    """Contexto do opt-in R72 (GEMM HC down/inject com uma tarefa por fatia GSU); exige core --gemm-hc-gsu."""
    if type(ativo) is not bool:
        raise ValueError('gemm_hc_gsu exige bool literal')
    tok = _GEMM_HC_GSU.set(ativo)
    try:
        yield ativo
    finally:
        _GEMM_HC_GSU.reset(tok)


def gemm_hc_gsu_atual():
    return _GEMM_HC_GSU.get()


# R72 fusão (opt-in sobre o GSU; core --hc-r72-fusao): soma do down publica também o scaled_silu (sem as
# tarefas HC_ATIVAR) e o up usa N32 por tarefa (uma wave por tile N16).
_HC_FUSAO = contextvars.ContextVar('hc_fusao_r72', default=False)


@contextlib.contextmanager
def hc_fusao_ativo(ativo=True):
    """Contexto da fusão R72 (liga também o GSU)."""
    if type(ativo) is not bool:
        raise ValueError('hc_fusao exige bool literal')
    tok = _HC_FUSAO.set(ativo)
    try:
        if ativo:
            with gemm_hc_gsu_ativo(True):
                yield ativo
        else:
            yield ativo
    finally:
        _HC_FUSAO.reset(tok)


def hc_fusao_atual():
    return _HC_FUSAO.get()


# R72 (opt-in, só na lista): a norma HC depende só dos writers da faixa (linha, grupo) que ela lê (RAW inferido pelo
# Construtor), e não de todos os writers do X do módulo (produtores_norma). Mesma aritmética; menos arestas e sem
# a barreira de módulo entre o combine e a norma seguinte.
_HC_DEPS_PRECISAS = contextvars.ContextVar('hc_deps_precisas_r72', default=False)


@contextlib.contextmanager
def hc_deps_precisas_ativo(ativo=True):
    if type(ativo) is not bool:
        raise ValueError('hc_deps_precisas exige bool literal')
    tok = _HC_DEPS_PRECISAS.set(ativo)
    try:
        yield ativo
    finally:
        _HC_DEPS_PRECISAS.reset(tok)


def hc_deps_precisas_atual():
    return _HC_DEPS_PRECISAS.get()


# R72 (opt-in; core --hc-combine-norma): o combine_inject de um módulo e a norma HC do módulo seguinte numa tarefa
# por (linha, grupo) (HC_INJETAR CORPO 1), quando a norma lê exatamente o X' do combine (sem PLE nem seleção).
_HC_COMBINE_NORMA = contextvars.ContextVar('hc_combine_norma_r72', default=False)


@contextlib.contextmanager
def hc_combine_norma_ativo(ativo=True):
    if type(ativo) is not bool:
        raise ValueError('hc_combine_norma exige bool literal')
    tok = _HC_COMBINE_NORMA.set(ativo)
    try:
        yield ativo
    finally:
        _HC_COMBINE_NORMA.reset(tok)


def emitir_combine_norma_hc(c, nome, x, bloco, raw, saida, peso_norma, normed, *, tokens):
    """R72: tarefas (linha, grupo h) do combine_inject + norma Gemma HC seguinte (HC_INJETAR, CORPO 1)."""
    from grafo.descritores import Acesso, Modo, Opcode
    p = plano_norma(tokens=tokens)
    if (x.forma != (tokens, 10240) or saida.forma != (tokens, 10240) or normed.forma != (tokens, 10240)
            or bloco.forma != (tokens, 2560) or raw.forma != (tokens, 4) or peso_norma.elementos != 10240
            or any(b.dtype != 'bf16' for b in (x, bloco, raw, saida, peso_norma, normed))):
        raise ValueError('Contrato combine+norma HC divergente: ' + nome)
    tasks = []
    for row in range(tokens):
        for h in range(4):
            base = (row * 4 + h) * 2560
            tasks.append(c.tarefa('%s.%d.%d' % (nome, row, h), Opcode.HC_INJETAR, requisicao=row, cabeca=h,
                inicio=0, quantidade=2560,
                acessos=(Acesso(bloco.id, Modo.LER, row * 2560, 2560), Acesso(raw.id, Modo.LER, row * 4, 4),
                         Acesso(x.id, Modo.LER, base, 2560), Acesso(saida.id, Modo.GRAVAR, base, 2560),
                         Acesso(peso_norma.id, Modo.LER, h * 2560, 2560), Acesso(normed.id, Modo.GRAVAR, base, 2560)),
                parametros={'HC': 4, 'GEMMA': 1, 'EPS_BITS': p['eps_bits'], 'CORPO': 1}))
    return tuple(tasks)


# PORTE-HC-RESTO (gfx950): hc_rows do Original para M <= 2 (ATOM hc_fused.py `_hc_pre_kernel`/`_hc_mix_kernel`;
# corpo native/gfx950/hc_rows_cdna4.h, só no core gfx950). Pré: GEMM_PARCIAL CORPO 1 por (linha, stream, faixa de 16 das
# 324 saídas [down | inject]); a faixa 0 publica h_out (combine) e normed. Mix: HC_MISTURAR CORPO 1 por (linha, 16
# colunas); a faixa 0 publica raw_out (com inject). Dependências RAW inferidas pelo Construtor.
HC_ROWS_MAX = 2
HC_ROWS_NT = 16
HC_ROWS_NC = 16


def emitir_hc_rows(c, nome, x, peso_norma, w_cat, part, normed, w_up, mixed, *, tokens, bloco=None, raw=None,
                   saida=None, raw_out=None):
    """Tarefas hc_rows (pré e mix) de `tokens` <= 2 linhas; devolve (pre, mix)."""
    from grafo.descritores import Acesso, Modo, Opcode
    p = plano_norma(tokens=tokens)
    combine = bloco is not None
    if (not 1 <= tokens <= HC_ROWS_MAX or (raw is None) != (not combine) or (saida is None) != (not combine)
            or x.forma != (tokens, 10240) or normed.forma != (tokens, 10240) or peso_norma.elementos != 10240
            or w_cat.forma != (324, 10240) or w_up.forma != (10240, 320) or mixed.forma != (tokens, 2560)
            or part.forma != (tokens, 4, 324) or part.dtype != 'f32'
            or (combine and (bloco.forma != (tokens, 2560) or raw.forma != (tokens, 4) or saida.forma != (tokens, 10240)))
            or (raw_out is not None and raw_out.forma != (tokens, 4))
            or any(b.dtype != 'bf16' for b in (x, peso_norma, w_cat, normed, w_up, mixed)
                   + ((bloco, raw, saida) if combine else ()) + ((raw_out,) if raw_out is not None else ()))):
        raise ValueError('Contrato hc_rows M<=2 divergente: ' + nome)
    pre, mix = [], []
    for row in range(tokens):
        for s in range(4):
            base = (row * 4 + s) * 2560
            for n0 in range(0, 324, HC_ROWS_NT):
                nt = min(HC_ROWS_NT, 324 - n0)
                acessos = [Acesso(x.id, Modo.LER, base, 2560)]
                if combine:
                    acessos += [Acesso(bloco.id, Modo.LER, row * 2560, 2560), Acesso(raw.id, Modo.LER, row * 4, 4)]
                acessos += [Acesso(peso_norma.id, Modo.LER, s * 2560, 2560),
                            Acesso(w_cat.id, Modo.LER, n0 * 10240, nt * 10240),
                            Acesso(part.id, Modo.GRAVAR, row * 1296 + s * 324 + n0, nt)]
                if n0 == 0:
                    if combine:
                        acessos.append(Acesso(saida.id, Modo.GRAVAR, base, 2560))
                    acessos.append(Acesso(normed.id, Modo.GRAVAR, base, 2560))
                pre.append(c.tarefa('%s.pre.%d.%d.%d' % (nome, row, s, n0), Opcode.GEMM_PARCIAL, requisicao=row,
                    cabeca=s, inicio=n0, quantidade=nt, acessos=tuple(acessos),
                    parametros={'M': tokens, 'N': 324, 'K': 10240, 'HC': 4, 'EPS_BITS': p['eps_bits'], 'CORPO': 1}))
    for row in range(tokens):
        for c0 in range(0, 2560, HC_ROWS_NC):
            acessos = [Acesso(part.id, Modo.LER, row * 1296, 1296), Acesso(normed.id, Modo.LER, row * 10240, 10240),
                       Acesso(w_up.id, Modo.LER, 0, 10240 * 320), Acesso(mixed.id, Modo.GRAVAR, row * 2560 + c0, HC_ROWS_NC)]
            if raw_out is not None and c0 == 0:
                acessos.append(Acesso(raw_out.id, Modo.GRAVAR, row * 4, 4))
            mix.append(c.tarefa('%s.mix.%d.%d' % (nome, row, c0), Opcode.HC_MISTURAR, requisicao=row, inicio=c0,
                quantidade=HC_ROWS_NC, acessos=tuple(acessos),
                parametros={'M': tokens, 'N': 10240, 'K': 320, 'HC': 4, 'CORPO': 1}))
    return tuple(pre), tuple(mix)


# F2 (opt-in sobre a fusão R72; core --hc-r72-up-soma): o up N32 lê os parciais GSU do down e refaz, no prólogo, a
# soma p0+...+p5 e o scaled_silu (mesmas funções da soma) para as linhas do tile, sem depender da tarefa de soma (que
# continua publicando down/silu, fora do caminho crítico). Só com M<=8 (LDS FOLHA); acima, o up N32 de antes.
_HC_UP_SOMA = contextvars.ContextVar('hc_up_soma_f2', default=False)
UP_SOMA_LINHAS = 8


@contextlib.contextmanager
def hc_up_soma_ativo(ativo=True):
    if type(ativo) is not bool:
        raise ValueError('hc_up_soma exige bool literal')
    tok = _HC_UP_SOMA.set(ativo)
    try:
        yield ativo
    finally:
        _HC_UP_SOMA.reset(tok)


def hc_up_soma_atual():
    return _HC_UP_SOMA.get()


# PROF-FUSAO (opt-in sobre a fusão R72 e os residuais rápidos; core --hc-up-misturar): o HC_MISTURAR (elementwise
# nas 4 cabeças da mesma coluna) vai para dentro do up. Uma tarefa por 16 colunas c0 de mixed calcula os 4 tiles N16
# do up (h·2560+c0, mesmo corpo de tile do up N32), publica o up e faz o mix das M linhas nessas colunas
# (opcode HC_MISTURAR, CORPO 2). Sai um nível por módulo HC. Só com M<=16 (bm=0); acima, up N32 + HC_MISTURAR.
# Com o up+soma F2 ativo nas mesmas linhas (M<=8), vale o up+soma (o corpo combinado é trabalho à parte).
_HC_UP_MISTURAR = contextvars.ContextVar('hc_up_misturar_prof', default=False)
UP_MISTURAR_LINHAS = 16
UP_MISTURAR_COLUNAS = 16


@contextlib.contextmanager
def hc_up_misturar_ativo(ativo=True):
    if type(ativo) is not bool:
        raise ValueError('hc_up_misturar exige bool literal')
    tok = _HC_UP_MISTURAR.set(ativo)
    try:
        yield ativo
    finally:
        _HC_UP_MISTURAR.reset(tok)


def hc_up_misturar_atual():
    return _HC_UP_MISTURAR.get()


def emitir_up_misturar(c, nome, silu, w_up, up, normed, mixed, *, tokens):
    """PROF-FUSAO: tarefas up+misturar (HC_MISTURAR, CORPO 2), uma por 16 colunas de mixed (contrato em
    native/<alvo>/hc_up_misturar_fusao.h). Acessos: silu, W up, up (h, r), normed (r, h), mixed (r).

    @return: tuple das tarefas
    @throws ValueError: contrato dos buffers divergente
    @llmdoc PORTE-395: no alvo com recorte (gfx1151) as 2560 colunas de mixed saem em ondas x grid_programa faixas
        (runtime/recorte_grid.py, classe hc_upmix: 80 de 32 colunas); nos CDNA, 160 de 16 (DAG de antes).
    """
    from grafo.abi import CORPO_GEMM_HC_BF16
    from grafo.descritores import Acesso, Modo, Opcode
    from runtime.recorte_grid import recorte_do_alvo, faixas_recorte, grid_do_recorte
    _, n, k = CONTRATOS_GEMM_HC['up']
    q = dimensao('OCULTO')
    rc = recorte_do_alvo()
    faixas = (faixas_recorte(q, grid_do_recorte(), **rc['hc_upmix']) if rc is not None
              else [(c0, UP_MISTURAR_COLUNAS) for c0 in range(0, q, UP_MISTURAR_COLUNAS)])
    if (type(tokens) is not int or not 1 <= tokens <= UP_MISTURAR_LINHAS or silu.elementos != tokens * k
            or w_up.elementos != n * k or up.elementos != tokens * n or normed.elementos != tokens * n
            or mixed.elementos != tokens * q or any(b.dtype != 'bf16' for b in (silu, w_up, up, normed, mixed))
            or w_up.categoria != 'peso' or len({silu.id, w_up.id, up.id, normed.id, mixed.id}) != 5):
        raise ValueError('Contrato up+misturar HC divergente: ' + nome)
    if (any(c.escritas[up.id].sobrepostos(0, up.elementos))
            or any(c.escritas[mixed.id].sobrepostos(0, mixed.elementos))):
        raise ValueError('Up+misturar HC exige writer único, sem reuso de arena')
    tasks = []
    for c0, cols in faixas:
        acessos = [Acesso(silu.id, Modo.LER, 0, tokens * k), Acesso(w_up.id, Modo.LER, 0, n * k)]
        acessos += [Acesso(up.id, Modo.GRAVAR, r * n + h * q + c0, cols) for h in range(4) for r in range(tokens)]
        acessos += [Acesso(normed.id, Modo.LER, (r * 4 + h) * q + c0, cols) for r in range(tokens) for h in range(4)]
        acessos += [Acesso(mixed.id, Modo.GRAVAR, r * q + c0, cols) for r in range(tokens)]
        tasks.append(c.tarefa('%s.c%d' % (nome, c0), Opcode.HC_MISTURAR, cabeca=0, inicio=c0, quantidade=cols,
            acessos=tuple(acessos),
            parametros={'M': tokens, 'N': n, 'K': k, 'CORPO': CORPO_GEMM_HC_BF16, 'HC': 4}))
    return tuple(tasks)


def emitir_down_silu_up_mix(c, nomes, nome_mix, normed, w_down, down, silu, w_up, up, mixed, *, tokens):
    """down → scaled_silu → up → mix de um módulo HC: com o opt-in PROF-FUSAO (contexto hc_up_misturar_ativo, fusão
    R72, M<=16 e sem o up+soma nas mesmas linhas) o up e o mix numa tarefa; senão emitir_down_silu_up + HC_MISTURAR
    (lista/SHA de antes). C5: no gfx950, o mix() da cabeça/draft (contexto hc_nao_fundido) com M <= 16 é o hc_mix
    FlyDSL do PR5820 (emitir_hc_mix; `silu` guarda o T do Original; `down`/`up` ficam sem escritor)."""
    if hc_mix_gfx950(tokens):
        emitir_hc_mix(c, nomes[0].rsplit('.', 1)[0] + '.hc_mix', normed, w_down, silu, w_up, mixed, tokens=tokens)
        return False
    if (_HC_UP_MISTURAR.get() and _HC_FUSAO.get() and tokens <= UP_MISTURAR_LINHAS
            and not (_HC_UP_SOMA.get() and tokens <= UP_SOMA_LINHAS)):
        emitir_gemm_hc(c, nomes[0], 'down', normed, w_down, down, tokens=tokens, gsu=True, silu=silu)
        emitir_up_misturar(c, nomes[2] + '+' + nome_mix.rsplit('.', 1)[-1], silu, w_up, up, normed, mixed,
                           tokens=tokens)
        return True
    emitir_down_silu_up(c, nomes, normed, w_down, down, silu, w_up, up, tokens=tokens)
    emitir_residual_hc(c, nome_mix, 'misturar', (normed, up), mixed, tokens=tokens)
    return False


@contextlib.contextmanager
def contexto_r72(geo):
    """Opt-ins R72 da geometria de uma prova (geo['gemm_hc_gsu'], geo['hc_fusao'], geo['hc_deps_precisas']) ou já
    abertos no contexto."""
    fusao = bool(geo.get('hc_fusao')) or _HC_FUSAO.get()
    gsu = bool(geo.get('gemm_hc_gsu')) or _GEMM_HC_GSU.get() or fusao
    deps = bool(geo.get('hc_deps_precisas')) or _HC_DEPS_PRECISAS.get()
    cn = bool(geo.get('hc_combine_norma')) or _HC_COMBINE_NORMA.get()
    us = bool(geo.get('hc_up_soma')) or _HC_UP_SOMA.get()
    if us and not fusao:
        raise ValueError('hc_up_soma exige a fusão R72 (hc_fusao)')
    um = bool(geo.get('hc_up_misturar')) or _HC_UP_MISTURAR.get()
    if um and not fusao:
        raise ValueError('hc_up_misturar exige a fusão R72 (hc_fusao)')
    with gemm_hc_gsu_ativo(gsu), hc_fusao_ativo(fusao), hc_deps_precisas_ativo(deps), hc_combine_norma_ativo(cn), \
            hc_up_soma_ativo(us), hc_up_misturar_ativo(um):
        yield (gsu, fusao)


def emitir_down_silu_up(c, nomes, normed, w_down, down, silu, w_up, up, *, tokens):
    """down → scaled_silu → up de um módulo HC. Com a fusão R72 a soma GSU do down publica o silu e o up é N32;
    sem ela, as três emissões de antes (lista/SHA inalterados)."""
    nome_down, nome_silu, nome_up = nomes
    if _HC_FUSAO.get():
        emitir_gemm_hc(c, nome_down, 'down', normed, w_down, down, tokens=tokens, gsu=True, silu=silu)
        parciais = None
        if _HC_UP_SOMA.get() and tokens <= UP_SOMA_LINHAS:
            parciais = c.buffers[c.nomes[nome_down + '.gsu.parciais']]
        emitir_gemm_hc(c, nome_up, 'up', silu, w_up, up, tokens=tokens, n32=True, parciais_soma=parciais)
        return
    emitir_gemm_hc(c, nome_down, 'down', normed, w_down, down, tokens=tokens)
    emitir_residual_hc(c, nome_silu, 'ativar', (down,), silu, tokens=tokens)
    emitir_gemm_hc(c, nome_up, 'up', silu, w_up, up, tokens=tokens)


def fatias_gsu(k, bloco, gsu):
    """Faixas K [k0, k1) das fatias GSU (regra GSUC do ISA 82640/82643: nit = K/DepthU, q = nit/GSU,
    r = nit%GSU; fatia g começa no bloco g*q+min(g,r) e tem q+(g<r) blocos). Exige K%DepthU == 0."""
    if k % bloco:
        raise ValueError('GSU HC sem cauda: K%DepthU != 0')
    nit = k // bloco
    q, r = divmod(nit, gsu)
    out = []
    for g in range(gsu):
        b0 = g * q + min(g, r)
        out.append((b0 * bloco, (b0 + q + (1 if g < r else 0)) * bloco))
    return tuple(out)


def emitir_gemm_hc(construtor, nome, projecao, entrada, peso, saida, *, tokens, gsu=None, silu=None, n32=False,
                   parciais_soma=None):
    """Tiles 16x16 de M×N (acumulador F32) com CORPO=2 e ids globais do construtor.

    gsu=True (R72, opt-in; core --gemm-hc-gsu): nas projeções GSU do Original (down GSU6, inject GSU13)
    cada fatia GSU de cada tile é uma tarefa GEMM_PARCIAL (CORPO 2) que grava o parcial F32 do tile em
    `<nome>.gsu.parciais` (tile (bm,bn) da fatia g em ((bm*nb+bn)*G+g)*256, 16x16 linha-maior), e uma
    tarefa SOMAR_PARCIAIS (CORPO 2) por tile soma p0+...+p(G-1) em ordem e publica como o GEMM CORPO 2.
    O up (K320, sem GSU) continua um tile por tarefa. gsu=None segue o contexto gemm_hc_gsu_ativo."""
    from grafo.abi import CORPO_GEMM_HC_BF16
    from grafo.descritores import Acesso, Modo, Opcode
    _, n, k = CONTRATOS_GEMM_HC[projecao]
    if gsu is None:
        gsu = _GEMM_HC_GSU.get()
    if type(gsu) is not bool or type(n32) is not bool:
        raise ValueError('gsu/n32 exigem bool literal')
    if silu is not None and (not gsu or projecao != 'down' or saida.dtype != 'bf16' or silu.dtype != 'bf16'
                             or silu.elementos != tokens * n):
        raise ValueError('scaled_silu fundido só na soma GSU do down BF16')
    if n32 and (projecao != 'up' or n % 32):
        raise ValueError('N32 só no up N10240')
    if (entrada.elementos != tokens * k or peso.elementos != n * k or saida.elementos != tokens * n
            or entrada.dtype != 'bf16' or peso.dtype != 'bf16' or saida.dtype not in ('bf16', 'f32')
            or peso.categoria != 'peso' or saida.categoria in ('peso', 'entrada')
            or len({entrada.id, peso.id, saida.id}) != 3):
        raise ValueError('Contrato GEMM HC composto divergente: ' + nome)
    if any(construtor.escritas[saida.id].sobrepostos(0, saida.elementos)):
        raise ValueError('Saída GEMM HC exige writer único, sem reuso de arena')
    tasks = []
    nao_fundido = hc_nao_fundido_gfx950(projecao)
    sk2 = gsu and not nao_fundido and hc_fundido_streamk_gfx950(projecao, tokens)
    nf_partes = nao_fundido and gsu and tokens < HC_STREAMK_M_MIN_GFX950
    if nao_fundido and not nf_partes:
        # gfx950 cabeça/draft: tiles CORPO 2 com PARTES=8 (SPLITK G8 no device). O scaled_silu pedido à soma GSU vira
        # o HC_ATIVAR separado (mesma aritmética do _gated_pointwise).
        extra_p = {'PARTES': HC_SPLITK_G_GFX950}
        for bm in range((tokens + 15) // 16):
            for bn in range((n + 15) // 16):
                cols = min(16, n - bn * 16)
                out = tuple(Acesso(saida.id, Modo.GRAVAR, row * n + bn * 16, cols)
                            for row in range(bm * 16, min(tokens, bm * 16 + 16)))
                tasks.append(construtor.tarefa('%s.tile.%d.%d' % (nome, bm, bn), Opcode.GEMM, cabeca=bm,
                    inicio=bn * 16, quantidade=cols,
                    acessos=(Acesso(entrada.id, Modo.LER, 0, tokens * k), Acesso(peso.id, Modo.LER, 0, n * k)) + out,
                    parametros={'M': tokens, 'N': n, 'K': k, 'CORPO': CORPO_GEMM_HC_BF16, **extra_p}))
        if silu is not None:
            tasks.extend(emitir_residual_hc(construtor, nome + '.scaled_silu', 'ativar', (saida,), silu, tokens=tokens))
        return tuple(tasks)
    silu_separado = None
    if nf_partes:
        # DEF-MI300X: HC não fundido da cabeça/draft (M<16) em fatias split-K paralelas: GEMM_PARCIAL g = K[g*K/8,
        # (g+1)*K/8) (PARTES=8) e SOMAR_PARCIAIS (soma atômica BF16 na ordem g, device gemm_hc_nf). Antes uma tarefa com as
        # 8 fatias em série (~73 µs no CP do draft). O scaled_silu continua o HC_ATIVAR separado.
        silu_separado, silu = silu, None
    if gsu and projecao in GSU_GEMM_HC:
        if nf_partes:
            G = HC_SPLITK_G_GFX950
            if k % G:
                raise ValueError('HC não fundido exige K%8 == 0')
            fatias = tuple((g * k // G, (g + 1) * k // G) for g in range(G))
        elif sk2:  # DEF-HC: HC fundido com M>=16 no gfx950 = partes do Stream-K LSU4 (fatias_sk2_lsu4)
            G = HC_SK2_PARTES_GFX950
            fatias = fatias_sk2_lsu4(k)
        else:
            bloco, G = gsu_gemm_hc()[projecao]
            fatias = fatias_gsu(k, bloco, G)
        mb, nb = (tokens + 15) // 16, (n + 15) // 16
        parciais = construtor.buffer(nome + '.gsu.parciais', (mb * nb * G * 256,), 'f32', 'intermediario')
        if any(construtor.escritas[parciais.id].sobrepostos(0, parciais.elementos)):
            raise ValueError('Parciais GSU HC exigem writer único, sem reuso de arena')
        for bm in range(mb):
            for bn in range(nb):
                cols = min(16, n - bn * 16)
                base = (bm * nb + bn) * G * 256
                for g, (k0, k1) in enumerate(fatias):
                    tasks.append(construtor.tarefa('%s.gsu.%d.%d.p%d' % (nome, bm, bn, g), Opcode.GEMM_PARCIAL,
                        cabeca=bm, inicio=bn * 16, quantidade=cols,
                        acessos=(Acesso(entrada.id, Modo.LER, 0, tokens * k), Acesso(peso.id, Modo.LER, 0, n * k),
                                 Acesso(parciais.id, Modo.GRAVAR, base + g * 256, 256)),
                        parametros={'M': tokens, 'N': n, 'K': k, 'CORPO': CORPO_GEMM_HC_BF16, 'PARTES': G,
                                    'K_INICIO': k0, 'K_QUANTIDADE': k1 - k0}))
                linhas = range(bm * 16, min(tokens, bm * 16 + 16))
                out = tuple(Acesso(saida.id, Modo.GRAVAR, row * n + bn * 16, cols) for row in linhas)
                extra = {}
                if silu is not None:  # R72 fusão: HC_ATIVAR fundido na soma (HC=4), saídas depois das do down
                    out += tuple(Acesso(silu.id, Modo.GRAVAR, row * n + bn * 16, cols) for row in linhas)
                    extra = {'HC': 4}
                tasks.append(construtor.tarefa('%s.gsu.%d.%d.soma' % (nome, bm, bn), Opcode.SOMAR_PARCIAIS,
                    cabeca=bm, inicio=bn * 16, quantidade=cols,
                    acessos=(Acesso(parciais.id, Modo.LER, base, G * 256),) + out,
                    parametros={'M': tokens, 'N': n, 'K': k, 'CORPO': CORPO_GEMM_HC_BF16, 'PARTES': G, **extra}))
        if silu_separado is not None:
            tasks.extend(emitir_residual_hc(construtor, nome + '.scaled_silu', 'ativar', (saida,), silu_separado,
                                            tokens=tokens))
        return tuple(tasks)
    largura = 32 if n32 else 16  # R72 fusão: up N32 (uma wave por tile N16)
    if parciais_soma is not None:
        # F2 up+soma: o A do up (scaled_silu das M linhas) é refeito no prólogo a partir dos parciais GSU do down
        # (todas as fatias de todos os tiles N16 do down, bm=0); a entrada `silu` não é lida pela tarefa.
        if gsu_gemm_hc() is not GSU_GEMM_HC:
            raise ValueError('up+soma F2 só tem geometria gfx942 (down GSU6)')
        bloco_d, G = GSU_GEMM_HC['down']
        nb_d = (CONTRATOS_GEMM_HC['down'][1] + 15) // 16
        if (not n32 or projecao != 'up' or not 1 <= tokens <= UP_SOMA_LINHAS or parciais_soma.dtype != 'f32'
                or parciais_soma.elementos != nb_d * G * 256 or k != CONTRATOS_GEMM_HC['down'][1]):
            raise ValueError('up+soma F2 exige up N32, M<=%d e os parciais do down (bm=0)' % UP_SOMA_LINHAS)
        for bn in range(n // largura):
            out = tuple(Acesso(saida.id, Modo.GRAVAR, row * n + bn * largura, largura) for row in range(tokens))
            tasks.append(construtor.tarefa('%s.tile32s.0.%d' % (nome, bn), Opcode.GEMM, cabeca=0,
                inicio=bn * largura, quantidade=largura,
                acessos=(Acesso(parciais_soma.id, Modo.LER, 0, parciais_soma.elementos),
                         Acesso(peso.id, Modo.LER, 0, n * k)) + out,
                parametros={'M': tokens, 'N': n, 'K': k, 'CORPO': CORPO_GEMM_HC_BF16, 'PARTES': G, 'HC': 4}))
        return tuple(tasks)
    # PORTE-395: no alvo com recorte (gfx1151) os tiles do GEMM HC sem GSU (o up no prefill, M > 16, fora do up+mix)
    # saem em ondas x grid_programa faixas no total dos blocos de 16 linhas; nos CDNA, um tile por `largura` colunas.
    from runtime.recorte_grid import recorte_do_alvo, faixas_recorte, grid_do_recorte, tarefas_por_onda
    mb = (tokens + 15) // 16
    rc = recorte_do_alvo()
    if rc is not None:
        cota = max(1, tarefas_por_onda(grid_do_recorte(), rc['hc_gemm']['ondas']) // mb)
        faixas = faixas_recorte(n, cota, alinhamento=largura)
    else:
        faixas = [(bn * largura, min(largura, n - bn * largura)) for bn in range((n + largura - 1) // largura)]
    for bm in range(mb):
        for c0, cols in faixas:
            bn = c0 // largura
            out = tuple(Acesso(saida.id, Modo.GRAVAR, row * n + c0, cols)
                        for row in range(bm * 16, min(tokens, bm * 16 + 16)))
            tasks.append(construtor.tarefa(('%s.tile32.%d.%d' if n32 else '%s.tile.%d.%d') % (nome, bm, bn), Opcode.GEMM,
                cabeca=bm, inicio=c0, quantidade=cols,
                acessos=(Acesso(entrada.id, Modo.LER, 0, tokens * k),
                         Acesso(peso.id, Modo.LER, 0, n * k)) + out,
                parametros={'M': tokens, 'N': n, 'K': k, 'CORPO': CORPO_GEMM_HC_BF16}))
    return tuple(tasks)


def emitir_residual_hc(construtor, nome, operacao, entradas, saida, *, tokens):
    """Residual HC (misturar/injetar/ativar) em tiles de 512 colunas por linha, ids globais."""
    from grafo.descritores import Acesso, Modo, Opcode
    tasks = []
    for row in range(tokens):
        for offset in range(0, 320 if operacao == 'ativar' else 2560, 512):
            if operacao == 'ativar':
                (x,) = entradas
                acessos = [Acesso(x.id, Modo.LER, row * 320, 320), Acesso(saida.id, Modo.GRAVAR, row * 320, 320)]
                opcode, quantidade = Opcode.HC_ATIVAR, 320
            elif operacao == 'misturar':
                normed, gate = entradas
                acessos = [Acesso(saida.id, Modo.GRAVAR, row * 2560 + offset, 512)]
                for h in range(4):
                    base = (row * 4 + h) * 2560 + offset
                    acessos += [Acesso(normed.id, Modo.LER, base, 512), Acesso(gate.id, Modo.LER, base, 512)]
                opcode, quantidade = Opcode.HC_MISTURAR, 512
            elif operacao == 'injetar':
                hyper, bloco, raw = entradas
                acessos = [Acesso(bloco.id, Modo.LER, row * 2560 + offset, 512),
                           Acesso(raw.id, Modo.LER, row * 4, 4)]
                for h in range(4):
                    base = (row * 4 + h) * 2560 + offset
                    acessos += [Acesso(hyper.id, Modo.LER, base, 512), Acesso(saida.id, Modo.GRAVAR, base, 512)]
                opcode, quantidade = Opcode.HC_INJETAR, 512
            else:
                raise ValueError('Operação HC residual desconhecida')
            tasks.append(construtor.tarefa('%s.r%d.tile%d' % (nome, row, offset), opcode, requisicao=row,
                inicio=offset, quantidade=quantidade, acessos=tuple(acessos), parametros={'HC': 4}))
    return tuple(tasks)


# PORTE-395 §9.qsahc (PORTE-GFX1151-STUBS.md, porte395-integ a37b219b): HC W8A16 da F3 no persistente do gfx1151.
# Normas NORMA CORPO 1 por par (linha, ramo) com resíduo F32 [M][4][2560]; down+inject e up+mistura GEMV W8A16
# CORPO 2 sem split-K (escala no epílogo da própria tarefa), com o peso fundido down|inject de 324 linhas e o up
# permutado (linha r·2560 + d do checkpoint em d·4 + r). Partição medida: down 16 linhas (20 tarefas + 1 do inject),
# up 64 linhas (160 tarefas); no M 4 (verify do MTP) o up vai em 128 linhas (largura_up_hc_395).
CORPO_HC_NORMA_W8A16_395 = 1
CORPO_HC_GEMV_W8A16_395 = 2
HC395_LINHAS_DOWN, HC395_LARGURA_DOWN, HC395_LARGURA_UP = dimensao('HC_POSTO'), 16, 64
# Dimensões do modelo nas formas do HC W8A16: um ramo tem OCULTO colunas, o estado HC_LARGURA (HC_RAMOS ramos) e o
# down HC_POSTO linhas (mais HC_RAMOS do inject).
HC395_OCULTO, HC395_RAMOS, HC395_LARGURA = dimensao('OCULTO'), dimensao('HC_RAMOS'), dimensao('HC_LARGURA')
# Up+mistura do verify M4: 128 linhas -> 80 tarefas, uma rodada no grid persistente 80. Com 64 linhas eram 160
# tarefas e cada CTA fazia duas em série em todos os 97 módulos HC do verify (perfil por tarefa de 06/11: 96 tarefas
# do up no caminho crítico para 48 módulos de cada ramo, 2 por nível).
HC395_LARGURA_UP_M4 = 128
# Fronteiras F32 do HC W8A16 nos módulos do target (resíduo, resíduo pós-PLE, saída do bloco, logits do inject).
NOMES_F32_HC_W8A16_395 = ('hyper_input', 'hyper_input.ple', 'bloco.saida', 'block_inject.raw')
_HC_W8A16_395 = contextvars.ContextVar('hc_w8a16_395', default=False)


@contextlib.contextmanager
def hc_w8a16_395_ativo(ativo=True):
    """Liga, durante a montagem, o HC W8A16 da §9.qsahc nos módulos do target (só o gfx1151 o pede).

    @param ativo: bool literal
    @return: gerenciador de contexto
    @throws ValueError: ativo não bool
    @llmdoc Desligado (padrão), o frame HC é o de antes: os programas dos alvos CDNA não mudam.
    """
    if type(ativo) is not bool:
        raise ValueError('hc_w8a16_395 exige bool literal')
    tok = _HC_W8A16_395.set(ativo)
    try:
        yield
    finally:
        _HC_W8A16_395.reset(tok)


def hc_w8a16_395_atual():
    """Estado do HC W8A16 do gfx1151 na montagem.

    @return: bool
    """
    return _HC_W8A16_395.get()


def _modulo_hc_w8a16_395(c, buf, alvo, m, x, combine, normado_de):
    """Módulo HC W8A16 de um alvo do target: [combine + norma | norma] -> down+inject -> up+mistura.

    @param c: construtor do grafo
    @param buf: buf do frame (alias, nome, forma, categoria, dtype)
    @param alvo: AlvoHC do mix
    @param m: linhas
    @param x: resíduo F32 lido pela norma (X' do combine ou X'' da PLE)
    @param combine: None ou (nome, resíduo anterior, bloco, inject) para fundir com a norma deste módulo
    @param normado_de: True = a norma lê `x` (3 acessos); o combine, se houver, já foi emitido à parte
    @return: (mixed BF16 [m][2560], ids das tarefas do mix)
    @llmdoc O combine sempre vai fundido com a norma seguinte (6 acessos), a única forma do contrato. Com a PLE no
        meio (camada 1), o combine + norma grava o X' e um normado descartado, e a norma 3 acessos lê o X'' da PLE
        (_grafo_hc_48). O mixer final não tem inject (down de 320 linhas).
    """
    base = alvo.alias
    final = alvo.ramo == 'final'
    n_down = HC395_LINHAS_DOWN + (0 if final else HC395_RAMOS)
    peso_norma = buf(base, 'hc_norm.weight', (HC395_LARGURA,), 'peso', 'f32')
    w_down = buf(base, 'input_mix_weight_down+block_inject.weight', (n_down, HC395_LARGURA), 'peso', 'fp8')
    s_down = buf(base, 'input_mix_weight_down+block_inject.weight_scale', (n_down,), 'peso', 'f32')
    w_up = buf(base, 'input_mix_weight_up.weight', (HC395_LARGURA, HC395_LINHAS_DOWN), 'peso', 'fp8')
    s_up = buf(base, 'input_mix_weight_up.weight_scale', (HC395_LARGURA,), 'peso', 'f32')
    normado = buf(base, 'hc_norm.saida', (m, HC395_LARGURA))
    silu = buf(base, 'scaled_silu.saida', (m, HC395_LINHAS_DOWN))
    mixed = buf(base, 'mix.saida', (m, HC395_OCULTO))
    inject = None if final else buf(base, 'block_inject.raw', (m, HC395_RAMOS))
    t0 = len(c.tarefas)
    if combine is not None and not normado_de:
        nome, residuo, bloco, raw = combine
        emitir_combine_norma_hc_w8a16_395(c, nome + '+' + base + '.hc_norm', residuo, bloco, raw, x, peso_norma,
                                          normado, tokens=m)
    else:
        emitir_norma_hc_w8a16_395(c, base + '.hc_norm', x, peso_norma, normado, tokens=m)
    emitir_mix_hc_w8a16_395(c, base, normado, w_down, s_down, silu, inject, w_up, s_up, mixed, tokens=m)
    return mixed, [t0, len(c.tarefas) - 1]


def emitir_norma_hc_w8a16_395(c, nome, residuo, peso, normado, *, tokens):
    """Norma HC W8A16 (NORMA CORPO 1, 3 acessos): uma tarefa por par i = linha·4 + ramo.

    @param c: construtor do grafo
    @param nome: prefixo do nome das tarefas
    @param residuo: resíduo F32 [M][10240]
    @param peso: peso da norma F32 [10240] (aplicado como 1 + w)
    @param normado: normado BF16 [M][10240]
    @param tokens: M
    @return: list de ids
    @throws ValueError: dtype fora do contrato (a forma distingue-se da norma HC BF16 pelo F32 do a0)
    """
    from grafo.descritores import Acesso as A, Modo, Opcode
    if residuo.dtype != 'f32' or peso.dtype != 'f32' or normado.dtype != 'bf16':
        raise ValueError('Norma HC W8A16: resíduo e peso F32, normado BF16')
    return [c.tarefa('%s.%d' % (nome, i), Opcode.NORMA, inicio=i, quantidade=1,
                     acessos=(A(residuo.id, Modo.LER, i * HC395_OCULTO, HC395_OCULTO),
                              A(peso.id, Modo.LER, 0, HC395_LARGURA),
                              A(normado.id, Modo.GRAVAR, i * HC395_OCULTO, HC395_OCULTO)),
                     parametros={'M': tokens, 'CORPO': CORPO_HC_NORMA_W8A16_395}).id
            for i in range(HC395_RAMOS * tokens)]


def emitir_combine_norma_hc_w8a16_395(c, nome, residuo, bloco, inject, residuo_novo, peso, normado, *, tokens):
    """Combine + norma HC W8A16 (NORMA CORPO 1, 6 acessos): uma tarefa por par i = linha·4 + ramo.

    @param c: construtor do grafo
    @param nome: prefixo do nome das tarefas
    @param residuo: resíduo F32 [M][10240] do módulo anterior
    @param bloco: saída do bloco F32 [M][2560] (o_proj da QSA, Y do MoE)
    @param inject: logits do inject F32 [M][4]
    @param residuo_novo: resíduo novo F32 [M][10240], noutro buffer
    @param peso: peso da norma seguinte F32 [10240]
    @param normado: normado seguinte BF16 [M][10240]
    @param tokens: M
    @return: list de ids
    @throws ValueError: dtype fora do contrato ou resíduo novo no mesmo buffer
    """
    from grafo.descritores import Acesso as A, Modo, Opcode
    if (any(x.dtype != 'f32' for x in (residuo, bloco, inject, residuo_novo, peso)) or normado.dtype != 'bf16'
            or residuo_novo.id == residuo.id):
        raise ValueError('Combine + norma HC W8A16: F32 nas entradas, resíduo novo noutro buffer, normado BF16')
    return [c.tarefa('%s.%d' % (nome, i), Opcode.NORMA, inicio=i, quantidade=1,
                     acessos=(A(residuo.id, Modo.LER, i * HC395_OCULTO, HC395_OCULTO),
                              A(bloco.id, Modo.LER, 0, tokens * HC395_OCULTO),
                              A(inject.id, Modo.LER, 0, tokens * HC395_RAMOS),
                              A(residuo_novo.id, Modo.GRAVAR, i * HC395_OCULTO, HC395_OCULTO),
                              A(peso.id, Modo.LER, 0, HC395_LARGURA),
                              A(normado.id, Modo.GRAVAR, i * HC395_OCULTO, HC395_OCULTO)),
                     parametros={'M': tokens, 'CORPO': CORPO_HC_NORMA_W8A16_395}).id
            for i in range(HC395_RAMOS * tokens)]


def largura_up_hc_395(m):
    """Linhas de peso por tarefa do up+mistura HC W8A16 (GEMV CORPO 2, 10240 × 320) pelo M.

    @param m: linhas de ativação (1..64)
    @return: HC395_LARGURA_UP_M4 (128) no M 4; HC395_LARGURA_UP (64) nos demais
    @llmdoc Bits iguais em qualquer largura múltipla de 4: no M ≤ 4 (qh_cima_valu) cada grupo de 4 linhas d·4 + r é
        de uma wave só, com a mesma cadeia de fmaf, a mesma soma_wave32 e o mesmo epílogo, e o início e o fim da
        tarefa só decidem qual wave faz o grupo e se o grupo seguinte é pedido antes; no M > 4 (WMMA) as colunas de
        um tile não dependem umas das outras. Só o M 4 muda: os demais programas (draft M1, re-draft M1..3, prefill
        M16..64) ficam byte a byte como antes.
    """
    return HC395_LARGURA_UP_M4 if m == 4 else HC395_LARGURA_UP


def emitir_mix_hc_w8a16_395(c, nome, normado, w_down, s_down, silu, inject, w_up, s_up, mixed, *, tokens):
    """Down+inject e up+mistura HC W8A16 (GEMV CORPO 2 da §9.qsahc).

    @param c: construtor do grafo
    @param nome: prefixo do nome das tarefas (alias do módulo HC)
    @param normado: normado BF16 [M][10240]
    @param w_down: peso INT8 [324][10240] (down|inject) ou [320][10240] (mixer final, sem inject), binding FP8
    @param s_down: escala F32 [324] ou [320]
    @param silu: silu BF16 [M][320]
    @param inject: logits do inject F32 [M][4] (None no mixer final)
    @param w_up: peso INT8 [10240][320] permutado (d·4 + r), binding FP8
    @param s_up: escala F32 [10240], na mesma ordem
    @param mixed: misturado BF16 [M][2560] (x do bloco)
    @param tokens: M
    @return: dict com ids de 'down', 'inject' e 'up'
    @throws ValueError: pesos fora das formas do contrato
    @llmdoc Saídas por linha r: down a[3+r] BF16 silu (r·320 + início, q); inject a[3+r] F32 (r·4, 4); up a3 normado
        BF16 inteiro e a[4+r] misturado BF16 (r·2560 + início/4, q/4). As linhas < 320 e as 320..323 ficam em tarefas
        separadas. A largura do up sai de largura_up_hc_395 (128 linhas no M 4, 64 nos demais).
    """
    from grafo.descritores import Acesso as A, Modo
    from runtime.qsa_composto_u4_mi300 import _faixas_395, gemv_w8a16_395
    m, W = tokens, Modo.GRAVAR
    n_down = HC395_LINHAS_DOWN + (0 if inject is None else HC395_RAMOS)
    if (w_down.forma != (n_down, HC395_LARGURA) or s_down.forma != (n_down,)
            or w_up.forma != (HC395_LARGURA, HC395_LINHAS_DOWN)
            or s_up.forma != (HC395_LARGURA,) or w_down.dtype != 'fp8' or w_up.dtype != 'fp8'
            or silu.dtype != 'bf16' or mixed.dtype != 'bf16' or (inject is not None and inject.dtype != 'f32')):
        raise ValueError('HC W8A16: down|inject [324|320][10240] e up [10240][320] FP8, silu/misturado BF16')
    r = {'down': gemv_w8a16_395(c, nome + '.w8a16.down', normado, w_down, s_down,
                                lambda c0, q: [A(silu.id, W, i * HC395_LINHAS_DOWN + c0, q) for i in range(m)],
                                m=m, n=n_down, k=HC395_LARGURA, corpo=CORPO_HC_GEMV_W8A16_395,
                                faixas=_faixas_395(HC395_LINHAS_DOWN, HC395_LARGURA_DOWN))}
    r['inject'] = [] if inject is None else gemv_w8a16_395(
        c, nome + '.w8a16.inject', normado, w_down, s_down,
        lambda c0, q: [A(inject.id, W, i * HC395_RAMOS, HC395_RAMOS) for i in range(m)],
        m=m, n=n_down, k=HC395_LARGURA, corpo=CORPO_HC_GEMV_W8A16_395, faixas=[(HC395_LINHAS_DOWN, HC395_RAMOS)])
    r['up'] = gemv_w8a16_395(c, nome + '.w8a16.up', silu, w_up, s_up,
                             lambda c0, q: [A(mixed.id, W, i * HC395_OCULTO + c0 // HC395_RAMOS, q // HC395_RAMOS)
                                            for i in range(m)],
                             m=m, n=HC395_LARGURA, k=HC395_LINHAS_DOWN, corpo=CORPO_HC_GEMV_W8A16_395,
                             faixas=_faixas_395(HC395_LARGURA, largura_up_hc_395(m)),
                             extra=(A(normado.id, Modo.LER, 0, m * HC395_LARGURA),))
    return r


def _segmentos_hc(alvos):
    """Fronteiras de bloco: segmento s = injetar(módulo s-1) + mix(módulo s) + inject GEMM(s)."""
    segs = []
    for i, alvo in enumerate(alvos):
        anterior = alvos[i - 1] if i and alvos[i - 1].modelo == alvo.modelo else None
        segs.append({'modelo': alvo.modelo, 'combine': anterior, 'mix': alvo})
    return segs


def grafo_hc_48(*, gemm_hc_gsu=None, **kw):
    """Lista HC U2 (ver _grafo_hc_48). gemm_hc_gsu=True/False fixa o opt-in R72 durante a montagem (inclusive
    produtores aninhados); None segue o contexto gemm_hc_gsu_ativo (padrão desligado)."""
    if gemm_hc_gsu is None:
        return _grafo_hc_48(**kw)
    with gemm_hc_gsu_ativo(gemm_hc_gsu):
        return _grafo_hc_48(**kw)


def _grafo_hc_48(*, tokens, draft=True, segmento=None, validar_estrutura=True, produtor_bloco=None,
                metadados_extra=None, transformador_entrada=None, aliases_entrada=(), produtor_entrada=None,
                consumidor_final=None, combine_inicial=True, mix_final=True, selecao_final=None):
    """Lista HC U2 com bindings globais.

    segmento=None: o passo inteiro encadeado (X' de cada módulo alimenta o próximo,
    sem passar pelo Original); saídas dos blocos são entradas readonly.
    segmento=s: só a fronteira s (o child do encaixe serving U2); entradas vindas
    do segmento anterior/parent são readonly no child.
    produtor_bloco(c, alvo, mixed, buf, tokens) (U3): emite o bloco do módulo no
    mesma lista e devolve o buffer M x 2560 BF16 escrito (`<alias>.bloco.saida`),
    ou None para manter o bloco externo (entrada readonly, como em U2).
    transformador_entrada(c, alvo, x, buf, tokens) (U3b-PLE): para os aliases em
    aliases_entrada, emite antes do mix a transformação do residual (PLE da
    camada 1: X'' = X + PLE(X)) e devolve `<alias>.hyper_input.ple`; o mix e o
    combine seguinte usam X'' (como o DecoderLayer ATOM), também por segmento.
    produtor_entrada(c, alvo, buf, tokens) (U6): emite, antes do primeiro mix de
    cada modelo (target/draft), as tarefas que escrevem o X0 `<alias>.hyper_input`
    (M x 10240 BF16) e devolve True; o X0 passa a ser intermediário. None/False
    mantém o X0 como entrada readonly (U2/U3). Com segmento, só é chamado se a
    faixa contém a primeira fronteira do modelo.
    consumidor_final(c, alvo, mixed, buf, tokens) (U6): emite, depois do mixer
    final de cada modelo, as tarefas que consomem `mix.saida` (lm_head/argmax/MTP);
    com segmento, só se a faixa contém o mixer final.
    (R33: o gancho PLE do U3b chamava-se produtor_entrada; renomeado para
    transformador_entrada no merge para não colidir com o gancho X0 do U6.)
    segmento=(inicio, fim) (U3b): faixa contígua [inicio, fim) de fronteiras (um lançamento
    de uma partição do passo); só o primeiro combine lê do parent.
    segmento=[s0, ..., s1] (lista; encaixe serving R32): grupo explícito de segmentos
    consecutivos do mesmo modelo num child; os blocos internos vêm de produtor_bloco e os
    pontos entre segmentos ficam intermediários (sem passar pelo parent). R33: a tupla é
    sempre (inicio, fim); o grupo do encaixe é passado como lista.
    combine_inicial=False: o primeiro segmento do grupo começa no mix (X entrada
    readonly vinda do parent, ex.: depois do PLE da camada 1); mix_final=False: o
    último segmento só emite o combine (X' é a saída do child). Defaults = U2.
    selecao_final(c, alvo, x, buf, tokens) (R53): antes do mixer final de cada modelo, emite a seleção
    das linhas que o caller Original entrega ao mixer (draft FIRST T4: linha âncora por request,
    `index_select(ret, last_token_indices)`) e devolve (x_sel, linhas); o mixer final e o
    consumidor_final rodam nessas linhas (forma do Original, D-R32-1). None/falso: mixer nas M linhas.
    R72 (opt-in pelo contexto gemm_hc_gsu_ativo/grafo_hc_48(gemm_hc_gsu=True); exige core --gemm-hc-gsu):
    GEMM HC down/inject com uma tarefa por fatia GSU e a soma em tarefa própria; desligado = lista/SHA de antes.
    """
    from grafo.descritores import Construtor, Grafo, Opcode
    from grafo.validacao import validar
    if type(tokens) is not int or tokens not in tokens_hc_admitidos():
        raise ValueError('HC U2 admite T1-8/12/16/20/24/28/32 (domínio da árvore NORMA CORPO=1); gfx1151 até 64')
    alvos = alvos_hc_48(draft=draft)
    segs = _segmentos_hc(alvos)
    if type(segmento) is tuple:
        if (len(segmento) != 2 or any(type(v) is not int for v in segmento)
                or not 0 <= segmento[0] < segmento[1] <= len(segs)):
            raise ValueError('Faixa de segmentos HC inexistente')
        escolhidos = range(*segmento)
    elif type(segmento) is list:
        escolhidos = tuple(segmento)
        if (not escolhidos or any(type(s) is not int or not 0 <= s < len(segs) for s in escolhidos)
                or escolhidos != tuple(range(escolhidos[0], escolhidos[0] + len(escolhidos)))
                or len({segs[s]['modelo'] for s in escolhidos}) != 1
                or any(segs[s]['combine'] is None for s in escolhidos[1:])):
            raise ValueError('Grupo HC exige segmentos consecutivos do mesmo modelo')
    elif segmento is not None and (type(segmento) is not int or not 0 <= segmento < len(segs)):
        raise ValueError('Segmento HC inexistente')
    else:
        escolhidos = range(len(segs)) if segmento is None else (segmento,)
    if type(combine_inicial) is not bool or type(mix_final) is not bool:
        raise ValueError('Fronteiras parciais do grupo HC exigem bool literal')
    if (not combine_inicial or not mix_final) and segmento is None:
        raise ValueError('Fronteira parcial exige segmento/grupo explícito')
    if not mix_final and segs[escolhidos[-1]]['combine'] is None:
        raise ValueError('Grupo só-combine exige combine no último segmento')
    if not combine_inicial and not mix_final and len(escolhidos) == 1:
        raise ValueError('Grupo HC vazio: sem combine inicial nem mix final')
    c = Construtor()
    m = tokens
    bufs = {}
    w8 = _HC_W8A16_395.get()  # PORTE-395: HC W8A16 (§9.qsahc) nos módulos do target

    def buf(alias, nome, forma, categoria='intermediario', dtype='bf16'):
        chave = alias + '.' + nome
        if w8 and not alias.startswith('draft::') and nome in NOMES_F32_HC_W8A16_395:
            dtype = 'f32'
        if chave not in bufs:
            bufs[chave] = c.buffer(chave, forma, dtype, categoria)
        return bufs[chave]

    def hyper(alvo, primeiro):
        # X do módulo: produzido pelo injetar anterior (mesma lista) ou pelo parent.
        return buf(alvo.alias, 'hyper_input', (m, HC395_LARGURA), 'entrada' if primeiro else 'intermediario')

    aliases_entrada = frozenset(aliases_entrada)
    if aliases_entrada and transformador_entrada is None:
        raise ValueError('aliases_entrada exige transformador_entrada')
    entradas_internas = set()

    def residual(alvo, externo):
        # Residual do combine: X'' (pós-PLE) quando o módulo tem transformação de entrada.
        if alvo.alias in aliases_entrada:
            return buf(alvo.alias, 'hyper_input.ple', (m, HC395_LARGURA), 'entrada' if externo else 'intermediario')
        return hyper(alvo, externo)

    modulos, segmentos = [], []
    for idx, s in enumerate(escolhidos):
        seg = segs[s]
        inicio_seg = len(c.tarefas)
        externo = segmento is not None and s == escolhidos[0]
        so_mix = idx == 0 and not combine_inicial
        combine_pendente = None
        if seg['combine'] is not None and not so_mix:
            a = seg['combine']
            x = residual(a, externo)
            raw = buf(a.alias, 'block_inject.raw', (m, HC395_RAMOS), 'entrada' if externo else 'intermediario')
            bloco = buf(a.alias, 'bloco.saida', (m, HC395_OCULTO), 'entrada')
            saida = hyper(seg['mix'], False)
            # R72: com o opt-in, o combine vai junto da norma do mix deste segmento quando ela lê exatamente o X'.
            fundir = ((_HC_COMBINE_NORMA.get() or (w8 and a.modelo == 'target'))
                      and not (idx == len(escolhidos) - 1 and not mix_final)
                      and seg['mix'].alias not in aliases_entrada
                      and not (seg['mix'].ramo == 'final' and selecao_final is not None))
            if w8 and a.modelo == 'target' and not fundir:
                if seg['mix'].alias not in aliases_entrada:
                    raise ValueError('HC W8A16 (§9.qsahc): combine sem a norma seguinte não tem forma no contrato')
                # PLE no meio (camada 1): combine + norma grava o X' e um normado descartado; a norma 3 acessos do
                # mix lê o X'' da PLE.
                emitir_combine_norma_hc_w8a16_395(
                    c, a.alias + '.combine_inject+' + seg['mix'].alias + '.hc_norm_antes_ple', x, bloco, raw, saida,
                    buf(seg['mix'].alias, 'hc_norm.weight', (HC395_LARGURA,), 'peso', 'f32'),
                    buf(seg['mix'].alias, 'hc_norm.saida_antes_ple', (m, HC395_LARGURA)), tokens=m)
            elif fundir:
                combine_pendente = (a.alias + '.combine_inject', x, bloco, raw, saida)
            else:
                emitir_residual_hc(c, a.alias + '.combine_inject', 'injetar', (x, bloco, raw), saida, tokens=m)
        if idx == len(escolhidos) - 1 and not mix_final:
            segmentos.append({'segmento': s, 'modelo': seg['modelo'], 'mix': None,
                              'combine': seg['combine'].alias, 'tarefas': [inicio_seg, len(c.tarefas) - 1]})
            continue
        alvo = seg['mix']
        if seg['combine'] is None and produtor_entrada is not None:
            # U6: X0 escrito na própria lista (embedding target ou prologue draft).
            if produtor_entrada(c, alvo, buf, m):
                entradas_internas.add(alvo.modelo)
        x = hyper(alvo, (seg['combine'] is None and alvo.modelo not in entradas_internas) or so_mix)
        if alvo.alias in aliases_entrada:
            x = transformador_entrada(c, alvo, x, buf, m)
            if x is not residual(alvo, False):
                raise ValueError('transformador_entrada deve devolver <alias>.hyper_input.ple')
        base = alvo.alias
        m = tokens
        if alvo.ramo == 'final' and selecao_final is not None:
            sel = selecao_final(c, alvo, x, buf, tokens)
            if sel:
                x, m = sel
                if (type(m) is not int or m not in TOKENS_HC_U2 or m > tokens
                        or x.nome != base + '.hyper_input.ancora' or x.forma != (m, HC395_LARGURA)):
                    raise ValueError('Seleção do mixer final deve devolver <alias>.hyper_input.ancora (S x HC_LARGURA)')
        if w8 and alvo.modelo == 'target':
            if combine_pendente is not None and (x is not combine_pendente[4] or m != tokens):
                raise ValueError('HC W8A16: a norma não lê o X\' do combine')
            mixed, (t0, t_mix) = _modulo_hc_w8a16_395(
                c, buf, alvo, m, x, None if combine_pendente is None else combine_pendente[:4],
                normado_de=combine_pendente is None)
        else:
            w = {n: buf(base, 'hc_norm.weight', (10240,), 'peso') if n == 'norma' else
                 buf(base, CONTRATOS_GEMM_HC[n][0] + '.weight', (CONTRATOS_GEMM_HC[n][1], CONTRATOS_GEMM_HC[n][2]),
                     'peso')
                 for n in ('norma', 'down', 'up') + (() if alvo.ramo == 'final' else ('inject',))}
            normed = buf(base, 'hc_norm.saida', (m, 10240))
            down = buf(base, 'input_mix_weight_down.saida', (m, 320))
            silu = buf(base, 'scaled_silu.saida', (m, 320))
            up = buf(base, 'input_mix_weight_up.saida', (m, 10240))
            mixed = buf(base, 'mix.saida', (m, 2560))
            p = plano_norma(tokens=m)
            t0 = len(c.tarefas)
            if combine_pendente is not None:
                nome_cb, xc, bloco_c, raw_c, saida_c = combine_pendente
                if x is not saida_c or m != tokens:
                    raise ValueError('combine+norma R72: a norma não lê o X\' do combine')
                emitir_combine_norma_hc(c, nome_cb + '+' + base + '.hc_norm', xc, bloco_c, raw_c, saida_c, w['norma'],
                                        normed, tokens=m)
            else:
                # C5: no target (fora da cabeça) o Original normaliza pelo _hc_combine_norm_kernel (COMBINE=0).
                emitir_norma_hc(p, c, x, w['norma'], normed, prefixo=base + '.hc_norm.',
                                combine_original=alvo.modelo == 'target' and alvo.ramo != 'final')
            # PORTE-HC-RESTO: cabeça (mixer final) e draft usam mix()/combine() do Original (não fundidos no gfx950).
            with hc_nao_fundido_ativo(alvo.ramo == 'final' or alvo.modelo == 'draft'):
                emitir_down_silu_up_mix(c, (base + '.input_mix_weight_down', base + '.scaled_silu',
                                            base + '.input_mix_weight_up'), base + '.mix_gated_mean',
                                        normed, w['down'], down, silu, w['up'], up, mixed, tokens=m)
                if alvo.ramo != 'final':
                    raw = buf(base, 'block_inject.raw', (m, 4))
                    emitir_gemm_hc(c, base + '.block_inject_weight', 'inject', normed, w['inject'], raw, tokens=m)
            t_mix = len(c.tarefas) - 1
        bloco_info = None
        if produtor_bloco is not None and alvo.ramo != 'final':
            bloco_info = produtor_bloco(c, alvo, mixed, buf, m)
        if consumidor_final is not None and alvo.ramo == 'final':
            bloco_info = consumidor_final(c, alvo, mixed, buf, m)
        modulos.append({'segmento': s, 'alias': alvo.alias, 'modelo': alvo.modelo, 'ramo': alvo.ramo,
                        'camada_logica': alvo.metadata()['camada_logica'], 'hyper_input': x.id,
                        'mix_saida': mixed.id, 'tarefas_mix': [t0, t_mix], 'bloco': bloco_info,
                        **({'linhas_mix': m} if m != tokens else {})})
        m = tokens
        segmentos.append({'segmento': s, 'modelo': seg['modelo'], 'mix': alvo.alias,
                          'combine': None if seg['combine'] is None else seg['combine'].alias,
                          'tarefas': [inicio_seg, len(c.tarefas) - 1]})
    c.tarefa('fim', Opcode.FIM, dependencias=tuple(range(len(c.tarefas))))
    meta = {'prova': 'hc-48-u2', 'lote': tokens, 'segmento': segmento, 'draft': draft,
            **({'gemm_hc_gsu': True} if _GEMM_HC_GSU.get() else {}),
            **({'hc_fusao': True} if _HC_FUSAO.get() else {}),
            **({'hc_deps_precisas': True} if _HC_DEPS_PRECISAS.get() else {}),
            **({'hc_up_soma': True} if _HC_UP_SOMA.get() else {}),
            **({'hc_up_misturar': True} if _HC_UP_MISTURAR.get() else {}),
            **({'hc_combine_norma': True} if _HC_COMBINE_NORMA.get() else {}),
            'modulos': modulos, 'segmentos': segmentos, 'limites': LIMITES_U2}
    if type(segmento) is list or not combine_inicial or not mix_final:
        meta.update(segmento=list(escolhidos), combine_inicial=combine_inicial, mix_final=mix_final)
    meta.update(metadados_extra or {})
    graph = Grafo(c.buffers, c.tarefas, meta, tuple(c.grupos_cooperativos))
    if type(validar_estrutura) is not bool:
        raise ValueError('validar_estrutura exige bool literal')
    if validar_estrutura:
        validar(graph)  # Auditoria independente do construtor (fecho transitivo).
    return graph


def conferir_lista_hc(graph):
    """Auditoria linear independente: writer único por faixa e RAW direto cobrindo cada leitura."""
    from grafo.descritores import Modo
    escritas = {}
    for t in graph.tarefas:
        for a in t.acessos:
            if a.modo == Modo.LER_GRAVAR:
                raise ValueError('HC U2 recusa leitura-escrita no mesmo acesso')
            if a.modo & Modo.GRAVAR:
                if graph.buffers[a.buffer].categoria in ('peso', 'entrada'):
                    raise ValueError('Escrita em buffer readonly: ' + t.nome)
                escritas.setdefault(a.buffer, []).append((a.inicio, a.fim, t.id))
    for faixas in escritas.values():
        faixas.sort()
        for (a0, a1, _), (b0, b1, _) in zip(faixas, faixas[1:]):
            if b0 < a1:
                raise ValueError('Writer duplo por faixa')
    import bisect
    starts = {b: [f[0] for f in fx] for b, fx in escritas.items()}
    arestas_raw = 0
    for t in graph.tarefas:
        deps = set(t.dependencias)
        for a in t.acessos:
            if not a.modo & Modo.LER or graph.buffers[a.buffer].categoria in ('peso', 'entrada'):
                continue
            fx = escritas.get(a.buffer, [])
            i = max(0, bisect.bisect_right(starts.get(a.buffer, []), a.inicio) - 1)
            cursor = a.inicio
            while i < len(fx) and fx[i][0] < a.fim:
                s0, s1, w = fx[i]
                i += 1
                if s1 <= a.inicio:
                    continue
                if s0 > cursor or w not in deps:
                    raise ValueError('Leitura sem writer predecessor direto: ' + t.nome)
                cursor = max(cursor, s1)
                arestas_raw += 1
            if cursor < a.fim:
                raise ValueError('Leitura sem produtor: ' + t.nome)
    return {'writers': sum(len(f) for f in escritas.values()), 'leituras_raw': arestas_raw}


# Método/operador do módulo HyperConnection que cada operador HC residual encaixa.
METODOS_RESIDUAIS_HC = {'misturar': 'mix', 'injetar': 'combine', 'ativar': 'scaled_silu'}


def alias_frame_hc(h):
    """Alias FRAME do operador HC por módulo (norma, projeção ou residual).

    @param h: binder HC com `projecao` ('norma', chave de CONTRATOS_GEMM_HC ou de METODOS_RESIDUAIS_HC) e `alvo`
    @return: alias do módulo seguido do nome do operador (ex.: 'model.layers.0.attn_hyper_connection.hc_norm')
    @throws KeyError: projeção fora dos contratos HC
    @llmdoc Chave dos hooks HC no encaixe composto (runtime/forward_composto_mi300.py).
    """
    nome = 'hc_norm' if h.projecao == 'norma' else (
        CONTRATOS_GEMM_HC[h.projecao][0] if h.projecao in CONTRATOS_GEMM_HC else
        METODOS_RESIDUAIS_HC[h.projecao])
    return h.alvo.alias + '.' + nome
