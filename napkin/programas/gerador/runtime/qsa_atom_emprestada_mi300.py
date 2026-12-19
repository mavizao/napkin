"""Helpers QSA sobre o ATOM pinado: carga local das projeções QSA, buckets do seletor e CodeType literal.

Responsabilidades:
- `contrato_frame_projecao_qsa`, `planejar_peso_projecao_qsa`, `carregar_peso_projecao_qsa`: contrato, índice e carga
  local (loader Original, TP1) do peso BF16 de uma projeção QSA para reproduzir um frame salvo;
- `largura_selector`: buckets HOST do seletor QSA do ATOM;
- `conferir_forward_original50`: pilha mark_trace literal do LinearBase do ATOM;
- `_codigo`: CodeType único de uma função dentro de um CodeType pai.

@package napkin.programas.gerador.runtime
@llmdoc O ATOM e o pin vêm do backend ativo (runtime/alvo_gpu.py); backend sem pin é recusado.
"""
import hashlib
from pathlib import Path
import subprocess
import sys
import types
from runtime.git_sem_perfil_mi300 import instalar as _instalar_git_sem_perfil
from runtime.alvo_gpu import backend as _backend_atom, por_backend as _por_backend, tem_backend_atom as _tem_backend_atom  # backend ATOM do alvo (runtime/alvo_gpu.py)
_instalar_git_sem_perfil()  # git show/rev-parse das admissões sem o tool do rocprof; show por SHA em cache

# PORTE-395: alvo sem backend ATOM (gfx1151, host próprio da F6) não carrega checkout nem pin; o uso é recusado por
# exigir_atom. O gerador do programa estático só usa largura_selector, que não lê o ATOM.
_COM_ATOM = _tem_backend_atom()
ATOM=_backend_atom().atom if _COM_ATOM else None
# Pins por backend: cada commit só entra aqui depois de conferida a semântica dos pontos de encaixe
# QSA naquele checkout (ENCAIXE-ROCM101, 14/10/2026: qsa.py com scorer MFMA/FlyDSL >256 linhas,
# logits só até a última tile visível, PAGE_TABLE_WIDTH em potência de dois e `allow_flydsl`).
# Backend sem pin é recusado; o pin tem de ser o HEAD da tabela do backend (sem herdar o MI300).
PIN=_por_backend({'fp8-mi300-r4':'922b3519628a002ae9dbdd4d30683e17d372ff00',
                  'rocm101':'df4829e74b2a9d6ea98e4fc14e655a3acb749f61'}) if _COM_ATOM else None
if _COM_ATOM and PIN!=_backend_atom().pins['ATOM']:
    raise ValueError('Pin QSA diverge do HEAD ATOM do backend ativo')


def exigir_atom():
    """Checkout ATOM do backend ativo.

    @return: Path do checkout ATOM
    @throws ValueError: alvo sem backend ATOM (gfx1151)
    @llmdoc Ponto único de recusa dos helpers que leem o ATOM pinado num alvo sem ATOM, em vez de um erro de tipo
        sobre None.
    """
    if ATOM is None:
        raise ValueError('Alvo sem backend ATOM (gfx1151): os helpers do ATOM pinado não valem neste alvo')
    return ATOM
FILES=('atom/model_ops/qwen4_exp/qsa_attention.py','atom/model_ops/qwen4_exp/ops/qsa.py')
MiB=1024**2


def contrato_frame_projecao_qsa(metadata,*,limite_bytes):
    """Projeção BF16 real, com W omitido: identidade histórica continua pendente.

    Não substitui o GEMM Original por configuração/solver inferido do shape.
    Este contrato prepara a carga local; CLI/executor usam o loader de frame
    comum e continuam responsáveis pelas duas refs, restores e fences.
    """
    import re
    if (type(metadata)is not dict or metadata.get('schema')!='qsa-divergencia-local-frame-v1'
            or metadata.get('real_request_frame')is not True
            or metadata.get('Native_producao')is not True):
        raise ValueError('Envelope SAMEFRAME Original real exigido')
    if type(metadata.get('stage'))is not str:raise ValueError('Estágio de projeção explícito exigido')
    family=metadata['stage'].removeprefix('projecao:')
    dimensions={'index_qk_proj':(640,2560),'qkv_proj':(13312,2560),'o_proj':(2560,6144)}
    alias=metadata.get('alias');match=re.fullmatch(r'model\.layers\.(\d+)\.self_attn',alias)if type(alias)is str else None
    if family not in dimensions or match is None or int(match[1])not in range(3,48,4):
        raise ValueError('Somente projeções index/qkv/o target QSA12 reais; draft pendente')
    proof=metadata.get('proof',{});n,k=dimensions[family]
    if (proof.get('alias')!=alias or proof.get('stage')!='projecao:'+family
            or proof.get('peso_original')!=family+'.weight'
            or proof.get('real_request_frame')is not True
            or proof.get('native_saida_replay_real')is not True
            or proof.get('tolerancias')!=[.0002,.00002]):
        raise ValueError('Identidade/tolerâncias da projeção SAMEFRAME exigidas')
    specs=metadata.get('tensores',{});required={'inputs/x','native/out','native/status',
        'Original0/out','Original1/out','status_esperado'}
    if set(specs)not in (required,required|{'status_snapshot'}):
        raise ValueError('Catálogo local BF16 sem pools/W integral exigido')
    shape=specs['inputs/x'].get('shape')
    if (type(shape)is not list or len(shape)!=2 or any(type(v)is not int for v in shape)
            or not 1<=shape[0]<=131072 or shape[1]!=k):
        raise ValueError('Input [M,K] real dentro da ABI de projeção exigido')
    m=shape[0]
    expected_x=dict(shape=[m,k],stride=[k,1],dtype='torch.bfloat16',bytes=2*m*k)
    expected_y=dict(shape=[m,n],stride=[n,1],dtype='torch.bfloat16',bytes=2*m*n)
    status=dict(shape=[m],stride=[1],dtype='torch.int32',bytes=4*m)
    if (specs['inputs/x']!=expected_x or any(specs[s]!=expected_y
            for s in ('native/out','Original0/out','Original1/out'))
            or any(specs[s]!=status for s in required if 'status'in s)
            or 'status_snapshot'in specs and specs['status_snapshot']!=status):
        raise ValueError('Shape/stride/dtype/bytes BF16/status divergentes')
    omitted=metadata.get('peso_denso_checkpoint_omitido',{})
    if (set(omitted)!={'inputs/w'} or any(omitted['inputs/w'].get(key)!=value for key,value in
            dict(shape=[n,k],stride=[k,1],dtype='torch.bfloat16',bytes=2*n*k,alias=alias).items())):
        raise ValueError('Descritor W Original [N,K] BF16 omitido exigido')
    amount=sum(s['bytes']for s in specs.values())
    if amount!=metadata.get('tensor_bytes'):raise ValueError('Bytes do frame não conferem')
    if type(limite_bytes)is not int or limite_bytes<=0:raise ValueError('Cap local explícito inteiro exigido')
    # W + BEFORE W; fonte temporária e rearranjo Original coexistem para QKV.
    # O executor adiciona seu payload concrete AA/AN ao mesmo cap.
    fonte_max=2*12288*k if family=='qkv_proj'else 2*n*k
    carga_pico=2*n*k+fonte_max*(2 if family=='qkv_proj'else 1)
    arena_backend=16*MiB # Mesmo pool auxiliar do executor QSA existente.
    executor_payload=2*m*k+6*m*n*2+3*m*4
    known=carga_pico+2*n*k+amount+executor_payload+arena_backend
    if known>limite_bytes:raise MemoryError('Payload local concreto excede cap antes de carregar W')
    prefix='model.language_model.layers.'+match[1]+'.self_attn.'
    names=[(prefix+s+'.weight',shard,rows,k)for s,shard,rows in
        (('q_proj','q',12288),('k_proj','k',512),('v_proj','v',512))]if family=='qkv_proj'else[
            (prefix+('indexer.index_qk_proj'if family=='index_qk_proj'else'o_proj')+'.weight',None,n,k)]
    return dict(schema='qsa-projecao-bf16-checkpoint-local-v1',familia=family,alias=alias,
        M=m,N=n,K=k,operacao='projecao',policy=0,shuffled=False,rtol=.0002,atol=.00002,
        tensor_bytes=amount,peso_bytes=2*n*k,carga_pico_conhecido_bytes=carga_pico,
        executor_payload_bytes=executor_payload,arena_backend_bytes=arena_backend,
        limite_tensores_privados_bytes=limite_bytes,conhecido_com_before_bytes=known,
        fontes_peso=[dict(nome=s,shard_id=i,shape=[rows,cols],dtype='BF16',bytes=2*rows*cols)
            for s,i,rows,cols in names],
        receptor_classe={'index_qk_proj':'ReplicatedLinear','qkv_proj':'QKVGParallelLinear',
            'o_proj':'RowParallelLinear'}[family],
        receptor_historico_selado=False,peso_historico_selado=False,
        dispatch_historico_observacional=metadata.get('dispatch_Original_BF16',[]),
        igualdade_W_historico_comprovada=False,workspace_Original_bytes=None,
        GPU_executada=False,producao_admitida=False)


def planejar_peso_projecao_qsa(contrato,leitor):
    """Somente índice e headers dos nomes selecionados, nunca payload global."""
    if type(contrato)is not dict or contrato.get('schema')!='qsa-projecao-bf16-checkpoint-local-v1':
        raise ValueError('Contrato local de projeção exigido')
    parts=[]
    for item in contrato['fontes_peso']:
        d=leitor.descritor(item['nome'])
        if list(d.forma)!=item['shape']or d.dtype!=item['dtype']or d.nbytes!=item['bytes']:
            raise ValueError('Checkpoint selecionado não é W BF16 bruto admitido')
        parts.append(dict(item,arquivo=str(d.arquivo),offset=d.offset,
            identidade=dict(leitor.arquivos[d.arquivo])))
    return dict(contrato=contrato,indice_sha256=leitor.indice_sha256,partes=parts,
        payload_global_lido=False,peso_historico_selado=False,GPU_executada=False)


def carregar_peso_projecao_qsa(torch,plano,leitor,retidos):
    """Construtor e weight_loader Original, TP1 existente e rearranjo só GPU.

    Não inicializa grupos nem cria runner. O executor proprietário mantém
    TP1/stream/lease até fence e teardown; alocações parciais ficam retidas.
    """
    from atom.model_ops import linear as original
    from aiter.dist.parallel_state import get_tp_group
    c=plano['contrato']
    if planejar_peso_projecao_qsa(c,leitor)!=plano:
        raise ValueError('Índice/header do peso selecionado mudou após PRE')
    if (not torch.distributed.is_initialized()or get_tp_group().world_size!=1
            or get_tp_group().rank_in_group!=0 or torch.cuda.is_current_stream_capturing()):
        raise ValueError('Loader privado exige TP1 proprietário existente e fora capture')
    path=exigir_atom()/'atom/model_ops/linear.py';raw=path.read_bytes()
    if raw!=subprocess.check_output(['git','show',PIN+':atom/model_ops/linear.py'],cwd=ATOM):
        raise ValueError('Loader Original922 alterado')
    tree=compile(raw,str(path),'exec',dont_inherit=True)
    cls=getattr(original,c['receptor_classe'])
    for class_name,names in (('LinearBase',('weight_loader_process',)),
            (c['receptor_classe'],('weight_loader',)+
             (('_deinterleave',)if c['familia']=='qkv_proj'else()))):
        for name in names:
            fn=getattr(getattr(original,class_name),name)
            if fn.__code__!=_codigo(_codigo(tree,class_name),name)or fn.__globals__ is not vars(original):
                raise ValueError('Weight_loader/rearranjo Original exigido')
    state=dict(plano=plano,leitor=leitor,parciais=[]);retidos.append(state)
    with torch.inference_mode(),torch.device('cuda:0'):
        # Nenhum receptor sintético: mesmos construtores ATOM usados pelo QSA.
        layer=(cls(c['K'],256,24,2,bias=False,quant_config=None,prefix=c['alias']+'.qkv_proj')
            if c['familia']=='qkv_proj'else
            cls(c['K'],c['N'],bias=False,quant_config=None,prefix=c['alias']+'.indexer.index_qk_proj')
            if c['familia']=='index_qk_proj'else cls(c['K'],c['N'],bias=False,quant_config=None,
                reduce_results=False,prefix=c['alias']+'.o_proj'))
        state['layer']=layer
        leaf,sources=conferir_forward_original50(layer)
        qt=leaf.__globals__['QuantType']
        if (layer.quant_type.value!=qt.No.value or layer.params_dtype!=torch.bfloat16
                or layer.tp_size!=1 or layer.tp_rank!=0 or layer.bias is not None
                or layer.native_a8_group_rows is not None or layer.is_output_padded
                or layer.weight_scale is not None or tuple(layer.weight.shape)!=(c['N'],c['K'])):
            raise ValueError('Construtor não produziu receptor BF16 No TP1 original')
        state['fontes_Original']=sources;state['partes_sha256']=[]
        for item in plano['partes']:
            d=leitor.descritor(item['nome'])
            source=torch.empty(d.forma,dtype=torch.bfloat16,device='cuda:0')
            state['parciais'].append(source);cursor=0;digest=hashlib.sha256()
            for inicio,block in leitor.blocos(d.nome):
                host=leitor.torch(d.nome,block);state['bloco_host']=host
                if inicio!=cursor or host.dtype!=torch.bfloat16:raise ValueError('Transporte BF16 local fora da faixa')
                digest.update(memoryview(block).cast('B')) # Bytes lidos, sem indexação numérica CPU.
                source.view(-1).narrow(0,inicio,host.numel()).copy_(host,non_blocking=False)
                cursor+=host.numel()
            if cursor!=d.elementos:raise ValueError('Peso local incompleto')
            if item['shard_id']is None:layer.weight_loader(layer.weight,source)
            else:layer.weight_loader(layer.weight,source,item['shard_id'])
            # O loader foi enfileirado no mesmo stream; fence antes de liberar fonte.
            from .auditoria_qwen_atom_mi300 import _aguardar_evento
            done=torch.cuda.Event();done.record(torch.cuda.current_stream());state['evento']=done
            _aguardar_evento(done,120)
            state['partes_sha256'].append(dict(nome=d.nome,sha256=digest.hexdigest()))
            state['parciais'].clear();state.pop('bloco_host',None);del source,host,block
        from .auditoria_cuda_lotes import finitude_em_lotes
        from .qsa_cache_bf16_atom_mi300 import conferir_span,imagem
        conferir_span(layer.weight)
        if not finitude_em_lotes((layer.weight,),1024**2):
            raise FloatingPointError('Peso local BF16 contém NaN/Inf')
        state['before_weight']=layer.weight.detach().clone()
        state['weight']=layer.weight
        state['imagem_weight']=imagem(layer.weight)
        state['stream_id']=int(torch.cuda.current_stream().cuda_stream)
        done=torch.cuda.Event();done.record(torch.cuda.current_stream());state['evento']=done
        _aguardar_evento(done,120)
        state.update(peso_historico_selado=False,igualdade_W_historico_comprovada=False,
            readonly_local_fotografado=True,readonly_local_apos_execucao_comprovado=False)
        return layer,state


def largura_selector(colunas, pagina, *, max_seq_len=None, budget=2048, ratio=4):
    """Mesmos buckets HOST do ATOM922, sem ler comprimentos GPU."""
    if budget != 2048 or ratio != 4 or type(budget) is not int or type(ratio) is not int:
        raise ValueError('Substituição admite somente budget2048/ratio4 originais')
    if any(type(x) is not int or x <= 0 for x in (colunas, pagina)):
        raise ValueError('Capacidade paginada positiva exigida')
    groups = colunas * pagina
    block_topk = min(budget // ratio, groups)
    if max_seq_len is not None:
        if type(max_seq_len) is not int or not 0 <= max_seq_len <= 131072:
            raise ValueError('max_seq_len original HOST entre 0 e 131072 exigido')
        reachable = (max_seq_len + ratio - 1) // ratio
        bucket = 1 << (max(reachable, 1) - 1).bit_length()
        groups = max(1, min(groups, bucket))
        block_topk = max(1, min(block_topk, bucket))
    return groups, block_topk * ratio + ratio - 1


def _fontes_linear_original50():
    """Fontes e CodeTypes do LinearBase do ATOM pinado (linear, decorators, graph_marker).

    @return: (dict caminho relativo -> SHA-256, dict nome -> CodeType compilado)
    @throws ValueError: HEAD do ATOM fora do pin ou fonte diferente do `git show` do pin
    @llmdoc Lê e confere os três arquivos a cada chamada; os checks de receptor e closures ficam por alias.
    """
    nomes=(('linear', 'atom/model_ops/linear.py'),
           ('decorators', 'atom/utils/decorators.py'),
           ('graph_marker', 'atom/utils/graph_marker.py'))
    root=Path(exigir_atom());pin=PIN
    if subprocess.check_output(['git', 'rev-parse', 'HEAD'],cwd=root,text=True).strip()!=pin:
        raise ValueError('ATOM922 original exigido')
    fontes,codigos={},{}
    for nome,relativo in nomes:
        path=root/relativo;raw=path.read_bytes()
        if raw!=subprocess.check_output(['git', 'show',pin+':'+relativo],cwd=root):
            raise ValueError('Source original mudou: '+relativo)
        codigos[nome]=compile(raw,str(path),'exec',dont_inherit=True)
        fontes[relativo]=hashlib.sha256(raw).hexdigest()
    return fontes,codigos


def conferir_forward_original50(layer):
    """Admite somente a pilha mark_trace auto literal do LinearBase922.

    O callable externo permanece o oracle; não executa decorators nem Torch.
    Retorna o leaf para consultar o namespace original de tipos/quantização.
    """
    fontes, codigos = _fontes_linear_original50()
    namespaces = {}
    for nome, relativo in (('linear', 'atom/model_ops/linear.py'),
                           ('decorators', 'atom/utils/decorators.py'),
                           ('graph_marker', 'atom/utils/graph_marker.py')):
        path = ATOM / relativo
        mod = sys.modules.get(relativo[:-3].replace('/', '.'))
        if mod is None or Path(getattr(mod, '__file__', '')).resolve() != path:
            raise ValueError('Namespace original ausente: ' + relativo)
        namespaces[nome] = vars(mod)
    ln, dn, gn = (namespaces[n] for n in ('linear', 'decorators', 'graph_marker'))
    checks = {}

    def funcao(fn, codigo, ns, nome):
        ok = (type(fn) is types.FunctionType and fn.__code__ == codigo
              and fn.__globals__ is ns and fn.__kwdefaults__ is None)
        checks[nome] = ok
        return ok

    def celulas(fn):
        if type(fn) is not types.FunctionType:
            return {}
        return dict(zip(fn.__code__.co_freevars,
                        (c.cell_contents for c in (fn.__closure__ or ()))))

    fn = layer.forward
    checks['bound_self'] = type(fn) is types.MethodType and fn.__self__ is layer
    outer = fn.__func__ if checks['bound_self'] else None
    base = ln.get('LinearBase')
    checks['class_forward'] = (base is not None and outer is getattr(base, 'forward', None)
                               and outer is getattr(type(layer), 'forward', None))
    leaf = getattr(outer, '__wrapped__', None)
    funcao(leaf, _codigo(_codigo(codigos['linear'], 'LinearBase'), 'forward'), ln, 'leaf_code_namespace')
    checks['leaf_defaults'] = (type(leaf) is types.FunctionType
                              and leaf.__defaults__ == (None, ln['dtypes'].bf16, None)
                              and leaf.__closure__ is None)
    funcao(outer, _codigo(_codigo(codigos['decorators'], '_decorate_mark_trace_auto'), 'wrapped'), dn, 'auto_code_namespace')
    cells = celulas(outer)
    checks['auto_cells'] = set(cells) == {'compiled_wrapped', 'record_wrapped'}
    compiled, record = cells.get('compiled_wrapped'), cells.get('record_wrapped')
    funcao(compiled, _codigo(_codigo(codigos['decorators'], '_decorate_mark_trace_torch_compile'), 'wrapped'), dn, 'compiled_code_namespace')
    funcao(record, _codigo(_codigo(codigos['decorators'], '_decorate_record_function'), '_wrapped'), dn, 'record_code_namespace')
    cc, rc = celulas(compiled), celulas(record)
    checks['compiled_cells'] = (set(cc) == {'func', 'is_graph_marker_enabled', 'owner_name', 'prefix', 'skip_first_arg'}
        and cc.get('func') is leaf and cc.get('is_graph_marker_enabled') is gn.get('is_graph_marker_enabled')
        and cc.get('owner_name') == 'LinearBase' and cc.get('prefix') is None
        and cc.get('skip_first_arg') is True)
    checks['record_cells'] = set(rc) == {'func', 'prefix'} and rc.get('func') is leaf and rc.get('prefix') is None
    checks['wrapper_metadata'] = all(type(w) is types.FunctionType and w.__defaults__ is None
        and getattr(w, '__wrapped__', None) is leaf for w in (outer, compiled, record))
    checks['mark_trace_flags'] = (getattr(outer, '__mark_trace_wrapped__', None) is True
                                and getattr(compiled, '__mark_trace_wrapped__', None) is True)
    for nome in ('_is_torch_compiling', '_resolve_record_span_name', '_graph_marker_first_tensor'):
        funcao(dn.get(nome), _codigo(codigos['decorators'], nome), dn, nome)
    for nome in ('is_graph_marker_enabled', 'graph_marker'):
        funcao(gn.get(nome), _codigo(codigos['graph_marker'], nome), gn, nome)
    checks['graph_marker_binding'] = dn.get('graph_marker') is gn.get('graph_marker')
    checks['torch_namespace'] = (ln.get('torch') is sys.modules.get('torch')
        and dn.get('torch') is ln.get('torch') and gn.get('torch') is ln.get('torch')
        and ln.get('torch') is not None)
    falhas = [nome for nome, ok in checks.items() if not ok]
    if falhas:
        raise ValueError('LinearBase.forward mark_trace original exigido: ' + ', '.join(falhas))
    return leaf, fontes


def _codigo(root,name):
    found=[c for c in root.co_consts if isinstance(c,types.CodeType) and c.co_name==name]
    if len(found)!=1:raise ValueError('CodeType original não único: '+name)
    return found[0]


