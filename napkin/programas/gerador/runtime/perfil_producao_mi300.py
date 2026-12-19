"""Perfil de produção do plano (lista) por alvo: fonte ÚNICA para o harness R63, o serving e os testes.

Cada opção do plano de produção do gfx942 (argv P20 do A/B R63, INTEG-P20 f99815bc) está na tabela OPCOES com as
formas em que entra. No gfx950 uma opção sem porte ou que não mantém os bits fica em EXCLUSOES com o motivo;
nunca uma omissão silenciosa. O harness (`scripts/provar_micro_oracle_gdn_mi300.py --perfil-producao FORMA`) lê a
lista daqui, mostra as exclusões em voz alta e marca no preparo/recibo se a medição é de produção ou não. O
serving lê `opcoes_plano_gdn` (ProdutorBlocoGDN.OPCOES_PLANO e o plano FLA do gfx950) e `hc_r72`.

Só CPU, sem dependências; nenhum estado mutável.

PORTE-395 (gfx1151): o programa estático do 395 parte das mesmas opções do gfx942 (o desenho mais afinado), menos as
que dependem de ordem Original, de corpo largo do MI300, do DAG ReplaySSM do gfx942 (a GDN do 395 é a recorrência
integrada da §9.gdnrec) ou de forma de tarefa que o recorte pelo grid 80 substitui
(EXCLUSOES['gfx1151'], com o motivo), mais as opções que só o 395 liga (ADICOES: o MoE por expert distinto, lição 18).

@package napkin.programas.gerador.runtime
@llmdoc As tabelas do gfx942 e do gfx950 não mudam com a entrada do gfx1151: opcoes/argv/exclusoes desses alvos são as
    de antes (ADICOES só tem o gfx1151).
"""

ALVOS = ('gfx942', 'gfx950', 'gfx1151')
FORMAS = ('target-b1', 'target-b2', 'draft')  # t1c0 | t2c0/t4c0 | d1f/d1m/d2f/d2m/d4f/d4m
_T = ('target-b1', 'target-b2')
_TD = _T + ('draft',)

# (argv da opção, formas). Ordem = a do argv P20. Origem gfx942: recibos r63p20ck1 t1c0, r63p20c3ap t2c0 e r63p20c3
# d1f/d1m/d2f/d2m (evidencias/runtime/plano-p20-gfx950/argv-p20-gfx942.json congela o argv com os SHAs).
OPCOES = (
    (('--cadeia-gdn-densa-ordem-hipblaslt',), _T),
    (('--cadeia-gdn-atualizar-t4-fundido',), _T),
    (('--cadeia-qsa-atencao-split',), _TD),
    (('--cadeia-qsa-seletor-tarefas',), _TD),
    (('--cadeia-qsa-score-intercalado',), _TD),
    (('--cadeia-qsa-indexer-primeiro',), _TD),
    (('--cadeia-qsa-qkv-apos-indexer',), _T),
    (('--cadeia-qsa-pooling-unico',), _T),
    (('--cadeia-qsa-gate-fundido',), _TD),
    (('--cadeia-qsa-seletor-partes', '4'), _TD),
    (('--cadeia-conv-estado-paralelo',), _T),
    (('--cadeia-gdn-g2',), _T),
    (('--cadeia-moe-r78',), _TD),
    (('--cadeia-moe-agrupado',), _TD),
    (('--cadeia-gdn-conv-prep-fundido',), _T),
    (('--cadeia-qsa-fusoes',), _TD),
    (('--cadeia-prologo-draft',), ('draft',)),
    (('--cadeia-cabeca-draft',), ('draft',)),
    (('--cadeia-cabeca-faixa',), ('draft',)),
    (('--cadeia-cabeca-target',), _T),
    (('--cadeia-cabeca-target-faixa',), _T),
    (('--cadeia-cabeca-faixa-p4',), _TD),
    (('--cadeia-cabeca-poda',), ('draft',)),
    (('--cadeia-cabeca-poda2',), ('draft',)),
    (('--cadeia-gemm-hc-gsu',), _TD),
    (('--cadeia-hc-fusao',), _TD),
    (('--cadeia-hc-deps-precisas',), _TD),
    (('--cadeia-hc-combine-norma',), _TD),
    (('--cadeia-moe-fusoes',), _TD),
    (('--cadeia-moe-m4',), _TD),
    (('--cadeia-moe-onda',), _TD),
    (('--cadeia-moe-onda12',), _TD),
    (('--cadeia-moe-conferencia',), _TD),
    (('--cadeia-moe-equilibrio',), _TD),
    (('--cadeia-hc-up-misturar',), _TD),
    (('--cadeia-p4-conv-epilogo',), _T),
    (('--cadeia-gdn-densa-larga',), _T),
    (('--cadeia-moe-rotear-partes', '5'), ('target-b2',)),
    (('--cadeia-gdn-fatias',), _T),
    (('--cadeia-pacote-ple',), _T),
    (('--cadeia-gdn-estado-morto',), _T),
)

_REPLAYSSM = ('ReplaySSM do gfx942: no gfx950 a GDN é a recorrência FLA X15 sem records/checkpoint (D-MI350-4); o '
              'plano FLA recusa a opção (prova_encadeada_mi300._aplicar_gdn_fla, gdn_composto_u3_mi300.plano_gdn_u3)')
_REC_395 = ('DAG ReplaySSM do gfx942: a GDN do 395 é a recorrência integrada com estado ReplaySSM exato '
            '(CONV-QK -> COLUNAS -> PORTA, checkpoint + registros FP32, PORTE-GFX1151-STUBS.md §9.gdnrec); o plano do '
            'gfx1151 recusa a opção (gdn_composto_u3_mi300.plano_gdn_u3)')

# Opção da produção gfx942 fora do alvo: {alvo: {flag: motivo}}. Mostrada em voz alta pelo harness.
EXCLUSOES = {
    'gfx942': {},
    'gfx950': {
        '--cadeia-gdn-atualizar-t4-fundido': _REPLAYSSM + ' (update T4 fundido de records)',
        '--cadeia-gdn-g2': _REPLAYSSM + ' (G2: update+gate+publisher de records)',
        '--cadeia-gdn-conv-prep-fundido': _REPLAYSSM + ' (G1: conv + GDN_PREPARAR fundidos; o FLA não tem '
                                          'GDN_PREPARAR por cabeça, os gates são uma tarefa CORPO 5)',
        '--cadeia-p4-conv-epilogo': _REPLAYSSM + ' (exige o G1)',
        '--cadeia-gdn-fatias': _REPLAYSSM + ' (fatias do update de records)',
        '--cadeia-gdn-estado-morto': _REPLAYSSM + ' (exige as fatias; sem COPIAR/recorrencia.estado no FLA)',
    },
    'gfx1151': {
        '--cadeia-gdn-densa-ordem-hipblaslt': 'ordem de redução do hipBLASLt Original: o contrato do 395 é por '
                                              'tolerância, sem paridade de bits (decisão 3 do PLANO-PORTE-395)',
        '--cadeia-gdn-densa-larga': 'tarefa larga de 32 colunas do corpo P1 do MI300, presa à ordem Original; no 395 o '
                                    'in_proj W8A16 sai nas larguras da §9.gdnrec (runtime/recorte_grid.py)',
        '--cadeia-p4-conv-epilogo': 'conv QK no epílogo da tarefa de 32 colunas do in_proj (corpo P1): no 395 a conv '
                                    'QK é a forma CONV-QK da recorrência (§9.gdnrec)',
        '--cadeia-conv-estado-paralelo': _REC_395 + ' (R73: conv por faixa de 256 canais e publisher por cabeça; a '
                                         'conv do 395 é uma CONV-QK por cabeça K e a do v vai nas COLUNAS)',
        '--cadeia-gdn-atualizar-t4-fundido': _REC_395 + ' (update T4 fundido de records)',
        '--cadeia-gdn-g2': _REC_395 + ' (G2: update+gate+publisher de records)',
        '--cadeia-gdn-conv-prep-fundido': _REC_395 + ' (G1: conv + GDN_PREPARAR fundidos do ReplaySSM)',
        '--cadeia-gdn-fatias': _REC_395 + ' (fatias do update de records)',
        '--cadeia-gdn-estado-morto': _REC_395 + ' (exige as fatias; sem COPIAR/recorrencia.estado)',
    },
}

# Opções que só o alvo liga (além das da tabela OPCOES), por forma: {alvo: ((argv, formas), ...)}.
# gfx1151: MoE por expert distinto (PROF-MOE-2 reuso; docs/PORTE-395-LICOES-MI300.md lição 18: no regime de banda ler
# cada expert uma vez vale ~2,25 GB por passo [E]); a geometria (slots, tiles) vem do recorte pelo grid.
ADICOES = {'gfx942': (), 'gfx950': (), 'gfx1151': ((('--cadeia-moe-reuso',), _TD),)}

# Diferença de implementação (mesma opção, porte próprio) — informativo, mostrado junto do perfil.
PORTES = {
    'gfx950': {
        '--cadeia-conv-estado-paralelo': 'CONV-FAIXA-FLA: conv FLA X15 (CORPO 6 iso5) por faixa de 512 canais com '
                                         'pool/saída em faixas virtuais (no gfx942 é a conv R73 do ReplaySSM)',
    },
}

# Ajustes do A/B P20 fora do argv de flags (calibração/env). Registrados, não aplicados pela tabela.
AJUSTES_FORA_DO_ARGV = {
    'gfx942': ('calibração p8p20ck1 (HC_PLANO=folga, LEQUE_POR=8, partida/prioridade/sem_pre/viva_cedo, custos ple_*)',
               'MK_PLANO_DRAFT=partida+cauda nos drafts', 'NORMA_PLANO=pub no t2c0'),
}

# Tabela de custos por classe do plano estático do SERVING nas formas de lote 2 (target M>4, draft M>1)
# (cadeia_producao_serving_mi300.custos_da_forma). gfx942: custos-t2c0 (medidos no B2 do MI300). gfx950: custos-t1c0
# em todas as formas. OBVIOS-CDNA4 (15/10/2026, A/B de produção, bits iguais): com a tabela t2c0 do MI300 o plano do
# serving gfx950 fica +0,33 ms no t2c0 (22,86 × 22,52 ms) e +4% no d2f (1,026 × 0,985 ms); nenhuma outra parte da
# especificação do serving (leque 8, folga HC, partida, sem_pre, prioridades PLE/NORMA pub) explica a perda.
TABELA_CUSTOS_LOTE2 = {'gfx942': 't2c0', 'gfx950': 't1c0', 'gfx1151': 't1c0'}  # gfx1151: não consultada (custos próprios)

# Módulo alternativo (core_b2alt, 4 CTAs/CU) por forma. gfx942: target-b2 no grid 1216 (B2W2/P20), que cobre o target
# M8 (t2c0) e o M16 (t4c0, FRENTE-A-T4C0: −1,48 ms no harness, bits iguais). gfx950: nenhum.
# OBVIOS-CDNA4 (15/10/2026): sobre despacho-gfx950 df04e60f o t2c0 no alt (grid 1024) dá +0,15 ms (22,70 × 22,55 ms,
# bits iguais): as esperas no CP caem ~1 ms, mas os corpos sobem ~1,1 ms (in_proj sem `k32_tiles_alds`, que não cabe
# na LDS de 40 KB por CTA a 4/CU; FLA +3,6 µs por nó; cabeça +113 µs). Drafts no alt: a poda-2 de produção exige a
# arena LDS-UNICA (--cabeca-layout + --b-ativ), incompatível com o alt; sem ela o host recusa ("Poda-2 faixa U6").
MODULO_ALT = {'gfx942': {'target-b2': 'core_b2alt, 4 CTAs/CU'}, 'gfx950': {}, 'gfx1151': {}}


def tabela_custos(alvo, lote2):
    """'t1c0' | 't2c0': arquivo de custos do plano do serving para o alvo (lote2 = forma de lote 2)."""
    _conferir(alvo)
    return TABELA_CUSTOS_LOTE2[alvo] if lote2 else 't1c0'


# Chaves do plano estático de produção por alvo e modelo (harness R63 e serving pela mesma fonte:
# cadeia_producao_serving_mi300.entradas_plano_da_forma). gfx950 target: `estagios_gdn` (FASE2-LACO; exige o core com
# estagios_gdn no registro de produção, runtime/cores_producao.json). Drafts não têm camada GDN (a opção não teria
# efeito).
# gfx950 draft: `plano_draft` 'partida+cauda' (REVISITAR-NEGATIVOS, 16/10/2026: era o plano dos drafts do MI300 P20 e
# nunca fora medido no gfx950; contra i7-f53, 3 rodadas, D-MI350-11 sem descartes, bits iguais pelas 2 regras: d1f
# −1,19%, d1m −1,56%, d2f −0,91%, d2m −0,36%; o target fica byte a byte igual). Só plano (quem executa e quando).
# gfx950 target e draft: `leque_por` 4 (RESGATE-LEQUE, item 5 da RESGATE-CLASSE, 17/10/2026: contadores de grupo do
# LEQUE-LARGO de até 4 produtoras em vez de 8, lido por cadeia_producao_serving_mi300.leque_producao; só plano, mesmos
# corpos e bits. A/B 7×3 contra a ref 415ba158, bits iguais pelas 2 regras nas 7 formas: o trecho do LEQUE (soma das
# pontes produtora→consumidora dos grupos) encurta em todas, t1c0 −28 / t2c0 −37 / t4c0 −46 µs; passo t1c0 −0,052,
# t2c0 −0,039, t4c0 −0,116 ms, d1f −0,42%, d1m −0,37%, d2f/d2m ±0,06%). gfx942 target e draft: `leque_por` 4 (L7,
# Lote 1 gfx942: o mesmo item, ainda sem A/B na MI300; o A/B-L do L11 mede 4 contra 8 sobre o P20).
PLANO_ALVO = {'gfx942': {'target': {'leque_por': 4}, 'draft': {'leque_por': 4}}, 'gfx950': {'target': {'estagios_gdn': True, 'leque_por': 4},
                                       'draft': {'plano_draft': 'partida+cauda', 'leque_por': 4}},
              # gfx1151: leque de 4 produtoras por contador, como nos dois CDNA (só plano) [E: não medido no 395].
              'gfx1151': {'target': {'leque_por': 4}, 'draft': {'leque_por': 4}}}


def plano_alvo(alvo, modelo):
    """{chave: valor} do plano estático de produção do alvo para o modelo ('target' | 'draft')."""
    _conferir(alvo)
    if modelo not in ('target', 'draft'):
        raise ValueError('Perfil de produção: modelo %r fora de target/draft' % (modelo,))
    return dict(PLANO_ALVO[alvo].get(modelo, {}))


# D-MI300-29: a configuração de compilação do core de produção por alvo é o registro runtime/cores_producao.json (as
# chaves que o compilacao.json do core grava: flags, capabilities, ABI), lido por registro_core. native/<alvo> foi
# gerado dessa configuração e o compilador a grava no compilacao.json; não há flag de compilação a escolher. A trava
# (runtime/pacote_producao_mi350.py) e o harness R63 comparam o core com o registro do seu nome (`core` do
# compilacao.json: gfx942 core|core_b2alt, gfx950 core|classe8|classe16). Chaves False e ausentes são equivalentes.


def registro_core(alvo, core):
    """Registro de produção do core (runtime/cores_producao.json, runtime/alvo_gpu.registro_core).

    @param alvo: 'gfx942' | 'gfx950'
    @param core: nome do core em runtime/alvo_gpu.CORES_POR_ALVO[alvo]
    @return: dict
    @throws ValueError: alvo/core fora da tabela
    """
    _conferir(alvo)
    from runtime.alvo_gpu import registro_core as reg
    return reg(alvo, core)


def conferir_core(alvo, compilacao):
    """Diferenças entre um core (dict do compilacao.json; None = ausente) e o registro de produção do core que ele diz
    ser (`core`); [] = core de produção do alvo.

    @param alvo: alvo esperado
    @param compilacao: dict ou None
    @return: list de str
    """
    _conferir(alvo)
    if compilacao is None:
        return ['compilacao.json ausente']
    from runtime.alvo_gpu import CORES_POR_ALVO
    core = compilacao.get('core')
    if compilacao.get('alvo') != alvo or core not in CORES_POR_ALVO[alvo]:
        return ['core %r/%r fora dos cores de produção do %s (anterior à separação D-MI300-29?)'
                % (compilacao.get('alvo'), core, alvo)]
    tem, quer = flags_compilacao(compilacao), flags_compilacao(registro_core(alvo, core))
    return (['falta %s' % k for k in sorted(set(quer) - set(tem))] + ['sobra %s' % k for k in sorted(set(tem) - set(quer))]
            + ['%s=%r (registro %r)' % (k, tem[k], quer[k]) for k in sorted(set(tem) & set(quer)) if tem[k] != quer[k]])


# Chaves bool/int do compilacao.json que são estado ou metadados da compilação, não flags (e as `*_bytes`, ABI).
METADADOS_COMPILACAO = frozenset({
    'schema', 'planejamento', 'concluido', 'fonte_pin_verificada', 'gpu_executada', 'runtime_hip_carregado',
    'hardware_validado', 'biblioteca_compilada', 'dll_compilada', 'modulo_compilado', 'timeout_comando_segundos',
    'maquina_HOST_elf'})


def flags_compilacao(compilacao):
    """Flags (chave -> True | int) de um compilacao.json; False e ausente = desligada; strings/dicts/listas são
    metadados (capabilities e SHAs de fonte ficam cobertos pelo SHA do binário)."""
    return {k: v for k, v in compilacao.items()
            if type(v) in (bool, int) and v is not False and k not in METADADOS_COMPILACAO and not k.endswith('_bytes')}


def core_flags(alvo):
    """Flags do core de todas as formas do alvo (registro de produção)."""
    return flags_compilacao(registro_core(alvo, 'core'))


# KERNEL-POR-FORMA (docs/entregas/porte-gfx950-relatorios/KERNEL-POR-FORMA.md): core por classe de forma, por alvo. O
# kernel de uma classe é compilado do mesmo fonte pelo core `classeN` (MK_CLASSE_FORMA) e só tem o código que as
# formas dela executam no laço; os bits são os do core de todas as formas (A/B por bits). Chave: (modelo, M) da cadeia
# (descricao do harness R63: tipo 'grupo-draft'/'draft' = draft; M = linhas do forward: target 4/8/16 = B1/B2/B4 com MTP3;
# draft 4/8 = grupo de B1/B2). Forma fora da tabela: core de todas as formas (classe 0). Só entra aqui classe medida
# com ganho no A/B do child (D-P5-17); a escolha é por forma (D-MI350-9), não opt-in.
# gfx950: B4 (target M16) na classe 16 (A/B 5 rodadas contra i7-i13p: t4c0 −0,124 ms); bits iguais pelas 2 regras. A
# classe 8 (target M <= 8) foi medida sem ganho fora do ruído (t1c0/t2c0 −0,03 ms) e não entra: B1/B2 target ficam no
# core de todas as formas. INTEG15 (D-MI350-9): a classe 1 dos drafts saiu. No serving o core de classe é módulo
# alternativo e exige --latch-externo; com ele a classe 1 reprovou no A/B da SERVING-AVULSOS2 (d1m +0,65%, 3/3 acima),
# então os drafts ficam no core de todas as formas, como já rodavam no serving.
# INTEG17: o target M8 (t2c0/B2) na classe 8, cujo kernel é o único com o gate/up M8 pareado com o ativar no epílogo
# (MOE-ATIVAR-B2; MK_CLASSE_FORMA == 8 em native/gfx950/moe_composto_device.h; a emissão pareada segue esta tabela, ver
# runtime/moe_composto_u5_mi300.gate_up_par_forma). No kernel de todas as formas a fusão piorava o t1c0 e o d1f/d1m.
# INTEG18: o draft M8 (grupo do B2, passada FIRST: d2f; CTA-AJUDANTE: o d2m é a passada MID, M = 2, e fica no base,
# como no serving) também no kernel da classe 8, com o gate/up pareado
# (MOE-ATIVAR-B2 mediu d2f −1,1% com a fusão); no serving ele vai para o mesmo módulo alternativo do target M8
# (binder_rocm101_mi350.modulos_alt_da_classe / cadeia_producao_serving_mi300.alt_da_captura, por (modelo, M)).
# INTEG18: a classe 16 também tem o out_proj do segmento GDN repartido (GDN-OUTPROJ; cadeia_estatica_mi300.
# out_repartido_forma), que segue esta tabela.
# CTA-AJUDANTE B.2 (INTEG19, D-P5-17): o draft MID do B2 (M = 2) também na classe 8 (d2m −0,33% com bits iguais).
CORE_POR_FORMA = {'gfx942': {}, 'gfx950': {('target', 16): 16, ('target', 8): 8, ('draft', 8): 8, ('draft', 2): 8},
                  'gfx1151': {}}


def classe_forma(alvo, tipo, m):
    """Classe do kernel (MK_CLASSE_FORMA) da forma (tipo da cadeia, M); 0 = core de todas as formas."""
    _conferir(alvo)
    modelo = 'draft' if tipo in ('draft', 'grupo-draft') else 'target'
    return CORE_POR_FORMA[alvo].get((modelo, int(m)), 0) if m is not None else 0


def m_da_cadeia(d):
    """CTA-AJUDANTE: M real da passada da cadeia descrita por `d` (descricao do harness R63), a chave que o serving usa
    (cadeia_producao_serving_mi300.alt_da_captura, por (modelo, M) da captura). No grupo do draft o `M` é o da geometria
    (4·B) e o `m` é o da passada: FIRST m = 4·B, MID m = B (o draft MID do B2 roda com M = 2). Sem `m`: o `M`."""
    if d.get('tipo') in ('draft', 'grupo-draft') and d.get('m') is not None:
        return d['m']
    return d.get('M')


def classe_da_cadeia(alvo, d):
    """Classe do kernel da cadeia do preparo (descricao `d`): (modelo, M real da passada), como no serving."""
    return classe_forma(alvo, d.get('tipo'), m_da_cadeia(d))


# Formas do harness R63 -> (modelo, M da passada) da cadeia (a mesma chave de CORE_POR_FORMA e do serving).
# CTA-AJUDANTE: d1m/d2m são as passadas MID (m = B = 1/2), não o M da geometria (4/8); antes o d2m caía na classe 8
# no harness e no base no serving (AB-FRAMES-SERVING §4).
# DRAFTS R15 F1-0: d4f/d4m são o draft do B4 (FIRST M16 e MID M4), o 1º draft que o serving do B4 mais paga.
FORMAS_R63 = {'t1c0': ('target', 4), 't2c0': ('target', 8), 't4c0': ('target', 16),
              'd1f': ('draft', 4), 'd1m': ('draft', 1), 'd2f': ('draft', 8), 'd2m': ('draft', 2),
              'd4f': ('draft', 16), 'd4m': ('draft', 4)}


def classe_forma_r63(alvo, forma):
    """Classe do kernel de uma forma do harness R63 (t1c0, t4c0, d2f...): o core que o preparo da forma carrega."""
    modelo, m = FORMAS_R63[forma]
    return classe_forma(alvo, modelo, m)


def classes_forma(alvo):
    """Classes de kernel do alvo além do core de todas as formas (0)."""
    _conferir(alvo)
    return sorted(set(CORE_POR_FORMA[alvo].values()))


def core_flags_classe(alvo, classe):
    """Flags do core da classe de forma (registro `classe<N>`; 0 = core de todas as formas).

    @param alvo: alvo
    @param classe: classe de CORE_POR_FORMA[alvo] ou 0
    @return: dict
    @throws ValueError: classe fora de CORE_POR_FORMA[alvo]
    @llmdoc SERVING-AVULSOS2: o core de classe é carregado como módulo alternativo da sessão do serving (o latch DEF-A3
        efetivo é o do módulo base), então o registro da classe tem `latch_externo`.
    """
    if not classe:
        return core_flags(alvo)
    if classe not in classes_forma(alvo):
        raise ValueError('Perfil de produção: classe de forma %r fora de CORE_POR_FORMA[%r]' % (classe, alvo))
    return flags_compilacao(registro_core(alvo, 'classe%d' % classe))


def conferir_core_classe(alvo, compilacao, classe):
    """[] se o core (compilacao.json) é o da classe da forma; senão a diferença (texto)."""
    tem = (compilacao or {}).get('classe_forma', 0) or 0
    return [] if tem == classe else ['classe_forma %r (a forma usa a classe %r)' % (tem, classe)]


def diferencas_core(alvo, compilacao, classe=0):
    """Diferenças entre as flags do core (dict do compilacao.json) e o perfil do alvo: {faltam, sobram, valor}.
    Vazio = core com a configuração de produção completa. `classe` = classe de
    forma do core (KERNEL-POR-FORMA; 0 = todas as formas)."""
    _conferir(alvo)
    tem = flags_compilacao(compilacao)
    quer = core_flags_classe(alvo, classe)
    d = {'faltam': sorted(set(quer) - set(tem)), 'sobram': sorted(set(tem) - set(quer)),
         'valor': {k: [quer[k], tem[k]] for k in sorted(set(quer) & set(tem)) if quer[k] != tem[k]}}
    return {k: v for k, v in d.items() if v}

# Opções de cadeia que não são escolha de plano (carga, identidade do preparo, calibração, modo de medição).
INFRA = frozenset({
    '--cadeia-tipo', '--cadeia-camada', '--cadeia-camadas', '--cadeia-nivel', '--cadeia-passada',
    '--cadeia-grafo-sha256', '--cadeia-planos-moe-sha256', '--cadeia-planos-qsa-sha256', '--cadeia-workers-dir',
    '--cadeia-engine-args-receipt', '--cadeia-engine-args-sha256', '--cadeia-calibracao', '--cadeia-somente-tempo',
    '--cadeia-externos', '--cadeia-qsa-contexto', '--cadeia-perfil-tarefas',
    # MEDICAO-RAPIDA (06fee9f8): lista gravada pelo preparo e carregada pelo child (identidade = --cadeia-grafo-sha256).
    '--cadeia-grafo-pickle',
})

# Opções do argv P20 que o serving lê pela tabela (chave do plano GDN / contexto R72).
_PLANO_GDN = {'--cadeia-gdn-densa-ordem-hipblaslt': 'densa_ordem_hipblaslt',
              '--cadeia-gdn-atualizar-t4-fundido': 'atualizar_t4_fundido',
              '--cadeia-conv-estado-paralelo': 'conv_estado_paralelo',
              '--cadeia-gdn-conv-prep-fundido': 'conv_prep_fundido', '--cadeia-gdn-g2': 'gdn_g2'}
_HC_R72 = {'--cadeia-gemm-hc-gsu': 'gemm_hc_gsu', '--cadeia-hc-fusao': 'hc_fusao',
           '--cadeia-hc-deps-precisas': 'hc_deps_precisas', '--cadeia-hc-combine-norma': 'hc_combine_norma'}


def _conferir(alvo, forma=None):
    """Recusa alvo/forma fora de ALVOS/FORMAS."""
    if alvo not in ALVOS or forma is not None and forma not in FORMAS:
        raise ValueError('Perfil de produção: alvo %r/forma %r fora de %s/%s' % (alvo, forma, ALVOS, FORMAS))


def opcoes(alvo, forma):
    """Opções (tuplas de argv) do perfil de produção de `alvo` na `forma`, na ordem da tabela."""
    _conferir(alvo, forma)
    fora = EXCLUSOES[alvo]
    return [o for o, formas in OPCOES + ADICOES[alvo] if forma in formas and o[0] not in fora]


def argv(alvo, forma):
    """argv das opções de plano do perfil (alvo, forma), achatado."""
    return [x for o in opcoes(alvo, forma) for x in o]


def exclusoes(alvo, forma):
    """{flag: motivo} das opções da produção gfx942 nesta forma que o alvo deixa fora."""
    _conferir(alvo, forma)
    return {o[0]: EXCLUSOES[alvo][o[0]] for o, formas in OPCOES if forma in formas and o[0] in EXCLUSOES[alvo]}


def forma_da_cadeia(tipo, requests):
    """Forma do perfil da cadeia do harness: draft, target-b1 (1 request) ou target-b2."""
    if tipo in ('draft', 'grupo-draft'):
        return 'draft'
    return 'target-b1' if requests == 1 else 'target-b2'


def opcoes_do_argv(argv_execucao):
    """Opções de plano (`--cadeia-*` fora de INFRA) do argv, como tuplas (flag[, valor])."""
    r, i = [], 0
    while i < len(argv_execucao):
        x = argv_execucao[i]
        valor = (argv_execucao[i + 1] if i + 1 < len(argv_execucao) and not str(argv_execucao[i + 1]).startswith('--')
                 else None)
        if str(x).startswith('--cadeia-'):
            if x not in INFRA:
                r.append((x,) if valor is None else (x, str(valor)))
            i += 1 if valor is None else 2
        else:
            i += 1
    return r


def classificar(argv_execucao, alvo, forma):
    """Medição de produção sse as opções de plano do argv são exatamente as do perfil (alvo, forma)."""
    tem, quer = set(opcoes_do_argv(argv_execucao)), set(opcoes(alvo, forma))
    faltam, sobram = sorted(quer - tem), sorted(tem - quer)
    return {'alvo': alvo, 'forma': forma, 'producao': not faltam and not sobram,
            'medicao': 'producao' if not faltam and not sobram else 'nao-producao',
            'faltam': [list(o) for o in faltam], 'sobram': [list(o) for o in sobram],
            'exclusoes': exclusoes(alvo, forma), 'portes': dict(PORTES.get(alvo, {})),
            'ajustes_fora_do_argv': list(AJUSTES_FORA_DO_ARGV.get(alvo, ()))}


def anunciar(alvo, forma):
    """Texto em voz alta do perfil: número de opções, exclusões com motivo e portes próprios do alvo."""
    linhas = ['PERFIL DE PRODUÇÃO %s/%s: %d opções de plano' % (alvo, forma, len(opcoes(alvo, forma)))]
    for flag, motivo in exclusoes(alvo, forma).items():
        linhas.append('  EXCLUÍDA no %s: %s — %s' % (alvo, flag, motivo))
    for flag, nota in PORTES.get(alvo, {}).items():
        if any(o[0] == flag for o in opcoes(alvo, forma)):
            linhas.append('  PORTE %s: %s — %s' % (alvo, flag, nota))
    return '\n'.join(linhas)


def opcoes_plano_gdn(alvo):
    """Chaves do plano GDN (plano_gdn_u3) da produção do alvo (serving: ProdutorBlocoGDN)."""
    _conferir(alvo)
    tem = {o[0] for o, formas in OPCOES if 'target-b1' in formas and o[0] not in EXCLUSOES[alvo]}
    return {k: True for f, k in _PLANO_GDN.items() if f in tem}


def hc_r72(alvo):
    """Contexto R72 do HC da produção do alvo (serving: HC_R72_PRODUCAO)."""
    _conferir(alvo)
    tem = {o[0] for o, formas in OPCOES if 'target-b1' in formas and o[0] not in EXCLUSOES[alvo]}
    return {k: True for f, k in _HC_R72.items() if f in tem}


if __name__ == '__main__':
    # KERNEL-POR-FORMA: `python -m runtime.perfil_producao_mi300 classe ALVO FORMA_R63` -> classe do core (0 = todas).
    import sys
    if len(sys.argv) != 4 or sys.argv[1] != 'classe':
        sys.exit('uso: python -m runtime.perfil_producao_mi300 classe ALVO FORMA_R63')
    print(classe_forma_r63(sys.argv[2], sys.argv[3]))
