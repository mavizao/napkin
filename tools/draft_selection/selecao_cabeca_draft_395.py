"""Seleção reproduzível de IDs para a cabeça draft do porte gfx1151.

Responsabilidades:
- conferir universo lógico e obrigatórios do tokenizer real, sem abrir pesos;
- contar corpus independente e selecionar por frequência estratificada;
- emitir diagnóstico explícito quando faltarem candidatos, sem prefixo/frequência fictícia.

@package megakernel.runtime
@llmdoc Ferramenta de preparo CPU, fora do serving. Não lança modelo/GPU, não altera
    tokenizer e não compacta pesos. Saídas exigem diretório novo; alvo permanece full.
"""
import argparse
from collections import Counter, deque
from fractions import Fraction
import hashlib
import json
from pathlib import Path
import struct
import unicodedata

ESTRATOS = ('codigo_pt', 'codigo_en', 'conversa_pt', 'conversa_en',
            'tecnico_pt', 'tecnico_en', 'repeticao')
COTAS = dict(zip(ESTRATOS, (4096, 4096, 4096, 4096, 6144, 6144, 1024)))
CAPACIDADE = 65536
VERSAO = 'draft-frequencia-estratificada-v1'


def resumo_bytes(dados):
    """Calcula identidade de bytes.

    @param dados: bytes imutáveis
    @return: SHA-256 hexadecimal
    @throws TypeError: entrada incompatível
    @llmdoc Nunca lê pesos para calcular identidade desta seleção.
    """
    return hashlib.sha256(dados).hexdigest()


def serializar(objeto):
    """Serializa metadados canônicos em português.

    @param objeto: estrutura JSON
    @return: bytes UTF-8 com LF final
    @throws TypeError: valor não serializável
    @llmdoc Chaves ordenadas e separadores fixos tornam o hash reproduzível.
    """
    return (json.dumps(objeto, ensure_ascii=False, sort_keys=True,
                       separators=(',', ':'), allow_nan=False) + '\n').encode('utf-8')


def vocabulario_real(caminho):
    """Confere o vocabulário deste checkpoint sem instanciar o modelo.

    @param caminho: tokenizer.json existente
    @return: tupla (universo, obrigatorios, hash do arquivo)
    @throws ValueError: universo, bytelevel ou especiais incompatíveis
    @llmdoc A validação física V=248320 não basta: 243 linhas não possuem token.
    """
    dados = Path(caminho).read_bytes()
    tokenizador = json.loads(dados)
    modelo = tokenizador['model']
    base = modelo['vocab']
    adicionados = tokenizador['added_tokens']
    if modelo['type'] != 'BPE' or modelo['byte_fallback'] is not False:
        raise ValueError('tokenizador fora do contrato BPE ByteLevel')
    if len(base) != 248044 or set(base.values()) != set(range(248044)):
        raise ValueError('vocabulário base divergente')
    mapa = {item['id']: item for item in adicionados}
    if len(adicionados) != 33 or set(mapa) != set(range(248044, 248077)):
        raise ValueError('tokens adicionados divergentes')
    esperados = ('<|endoftext|>', '<|im_start|>', '<|im_end|>',
                 '<|object_ref_start|>', '<|object_ref_end|>', '<|box_start|>', '<|box_end|>',
                 '<|quad_start|>', '<|quad_end|>', '<|vision_start|>', '<|vision_end|>',
                 '<|vision_pad|>', '<|image_pad|>', '<|video_pad|>', '<tool_call>', '</tool_call>',
                 '<|fim_prefix|>', '<|fim_middle|>', '<|fim_suffix|>', '<|fim_pad|>',
                 '<|repo_name|>', '<|file_sep|>', '<tool_response>', '</tool_response>',
                 '<think>', '</think>', '<|audio_start|>', '<|audio_end|>', '<tts_pad>',
                 '<tts_text_bos>', '<tts_text_eod>', '<tts_text_bos_single>', '<|audio_pad|>')
    for identificador, texto in enumerate(esperados, 248044):
        if mapa[identificador]['content'] != texto:
            raise ValueError('conteúdo de token adicionado divergente')
        if mapa[identificador]['special'] != (identificador <= 248057 or identificador >= 248070):
            raise ValueError('flag special divergente')
    bytes_visiveis = list(range(33, 127)) + list(range(161, 173)) + list(range(174, 256))
    caracteres = bytes_visiveis.copy()
    for valor in range(256):
        if valor not in bytes_visiveis:
            caracteres.append(256 + len(caracteres) - len(bytes_visiveis))
    if {base.get(chr(valor)) for valor in caracteres} != set(range(256)):
        raise ValueError('alfabeto de 256 bytes divergente')
    universo = set(base.values()) | set(mapa)
    obrigatorios = set(range(256)) | set(mapa)
    return universo, obrigatorios, resumo_bytes(dados)


def contar_corpus(corpus, codificar):
    """Conta somente os documentos de calibração explicitamente manifestados.

    @param corpus: objeto com documentos, exclusões e separação declarada
    @param codificar: função texto para sequência de IDs do tokenizer original
    @return: contagens, frequências documentais e recibos por documento
    @throws ValueError: proveniência ausente, duplicata, estrato vazio ou limite excedido
    @llmdoc Recorte máximo4096 tokens; máximo256 documentos por estrato em ordem de hash.
        Documento UTF-8 limitado a64KiB. Não lê arquivos apontados em metadados de origem.
    """
    if corpus.get('uso') != 'calibracao_selecao' or corpus.get('separado_do_aceite') is not True:
        raise ValueError('corpus não declara separação de aceite')
    documentos = corpus['documentos']
    vistos = set()
    identificadores = set()
    preparados = []
    for documento in documentos:
        for chave in ('id', 'texto', 'estrato', 'origem', 'licenca', 'sintetico'):
            if chave not in documento:
                raise ValueError('documento sem proveniência: ' + chave)
        if documento['estrato'] not in ESTRATOS or not documento['origem']:
            raise ValueError('estrato/origem inválido')
        if type(documento['sintetico']) is not bool:
            raise ValueError('documento sem classificação sintética explícita')
        bruto = documento['texto'].encode('utf-8')
        if not bruto or len(bruto) > 65536:
            raise ValueError('documento vazio ou acima de64KiB')
        identidade = resumo_bytes(unicodedata.normalize('NFC', documento['texto']).encode('utf-8'))
        if identidade in vistos or documento['id'] in identificadores:
            raise ValueError('documento duplicado/conflito de classificação')
        vistos.add(identidade)
        identificadores.add(documento['id'])
        preparados.append((resumo_bytes(bruto), documento))
    contagens = {estrato: Counter() for estrato in ESTRATOS}
    frequencias_documentais = {estrato: Counter() for estrato in ESTRATOS}
    quantidades = Counter()
    recibos = []
    for identidade, documento in sorted(preparados, key=lambda item: (item[0], item[1]['id'])):
        estrato = documento['estrato']
        quantidades[estrato] += 1
        recibo = {chave: valor for chave, valor in documento.items() if chave != 'texto'}
        recibo['sha256_texto'] = identidade
        if quantidades[estrato] > 256:
            recibo['excluido'] = 'limite256_documentos'
        else:
            ids = list(codificar(documento['texto']))
            recorte = ids[:4096]
            contagens[estrato].update(recorte)
            frequencias_documentais[estrato].update(set(recorte))
            recibo.update(tokens_completos=len(ids), tokens_contados=len(recorte),
                          recortado=len(ids) > len(recorte))
        recibos.append(recibo)
    if any(not contagens[estrato] for estrato in ESTRATOS):
        raise ValueError('corpus com estrato vazio')
    return contagens, frequencias_documentais, recibos


def selecionar(contagens, frequencias_documentais, universo, obrigatorios, *,
               capacidade=CAPACIDADE, cotas=None):
    """Seleciona frequência estratificada sem preencher candidatos inexistentes.

    @param contagens: Counter por estrato
    @param frequencias_documentais: número de documentos por ID/estrato
    @param universo: IDs lógicos válidos
    @param obrigatorios: especiais/marcadores e bytes verificados
    @param capacidade: cardinalidade final (`65536` nos pacotes publicados; `32768` opcional)
    @param cotas: aquisição por estrato; alternativa somente nas provas unitárias
    @return: (IDs ordenados ou None, diagnóstico completo)
    @throws ValueError: ID inválido, contagem inválida ou orçamento incompatível
    @llmdoc Reserva usa média exata de frequências relativas; falha explícita se faltar suporte.
    """
    cotas = COTAS if cotas is None else cotas
    if set(contagens) != set(cotas) or set(frequencias_documentais) != set(cotas):
        raise ValueError('estratos incompatíveis')
    if not obrigatorios <= universo or capacidade < len(obrigatorios) + sum(cotas.values()):
        raise ValueError('orçamento/obrigatórios incompatíveis')
    if any(type(quantidade) is not int or quantidade < 0 for quantidade in cotas.values()):
        raise ValueError('cota inválida')
    candidatos = set()
    for estrato, frequencias in contagens.items():
        if not frequencias or any(type(valor) is not int or valor <= 0 for valor in frequencias.values()):
            raise ValueError('frequência vazia ou inválida')
        if not set(frequencias) <= universo:
            raise ValueError('corpus contém ID sem token válido')
        candidatos.update(frequencias)
    candidatos -= obrigatorios
    selecionados = set(obrigatorios)
    posicoes = dict.fromkeys(cotas, 0)
    adquiridos = Counter()
    rankings = {estrato: sorted(set(contagens[estrato]) - obrigatorios,
                                key=lambda identificador: (-contagens[estrato][identificador],
                                    -frequencias_documentais[estrato][identificador], identificador))
                for estrato in cotas}
    for _ in range(max(cotas.values(), default=0)):
        for estrato in cotas:
            if adquiridos[estrato] >= cotas[estrato]:
                continue
            ranking = rankings[estrato]
            while posicoes[estrato] < len(ranking) and ranking[posicoes[estrato]] in selecionados:
                posicoes[estrato] += 1
            if posicoes[estrato] < len(ranking):
                selecionados.add(ranking[posicoes[estrato]])
                adquiridos[estrato] += 1
                posicoes[estrato] += 1
    totais = {estrato: sum(contagens[estrato].values()) for estrato in cotas}
    def chave_reserva(identificador):
        """Ordena reserva sem arredondamento dependente da plataforma.

        @param identificador: ID original observado
        @return: tupla com escore racional negativo, documentos negativos e ID
        @throws ZeroDivisionError: contagem total inválida, recusada anteriormente
        @llmdoc Divisor comum número de estratos não altera o ranking.
        """
        escore = sum((Fraction(contagens[estrato][identificador], totais[estrato])
                      for estrato in cotas), Fraction())
        documentos = sum(frequencias_documentais[estrato][identificador] for estrato in cotas)
        return -escore, -documentos, identificador
    reserva = sorted(candidatos - selecionados, key=chave_reserva)
    faltam = capacidade - len(selecionados)
    selecionados.update(reserva[:faltam])
    cobertura = {}
    for estrato in cotas:
        frequencias = contagens[estrato]
        ausentes = sorted(set(frequencias) - selecionados,
                          key=lambda identificador: (-frequencias[identificador], identificador))
        cobertura[estrato] = {'tokens': totais[estrato], 'tipos': len(frequencias),
            'ocorrencias_cobertas': sum(valor for identificador, valor in frequencias.items()
                                       if identificador in selecionados),
            'tipos_cobertos': len(set(frequencias) & selecionados),
            'ocorrencias_lexicais': sum(valor for identificador, valor in frequencias.items()
                                        if identificador not in obrigatorios),
            'ocorrencias_lexicais_cobertas': sum(valor for identificador, valor in frequencias.items()
                if identificador in selecionados and identificador not in obrigatorios),
            'ausentes_primeiros100': ausentes[:100]}
    diagnostico = {'versao': VERSAO, 'capacidade': capacidade, 'obrigatorios': len(obrigatorios),
        'candidatos_lexicais_positivos': len(candidatos), 'selecionados_diagnostico': len(selecionados),
        'faltantes': capacidade - len(selecionados), 'cotas': cotas,
        'adquiridos_por_estrato': dict(adquiridos),
        'deficits_cotas': {estrato: cotas[estrato] - adquiridos[estrato] for estrato in cotas},
        'cobertura': cobertura, 'apto': len(selecionados) == capacidade}
    return (sorted(selecionados) if diagnostico['apto'] else None), diagnostico


CLASSES_RESERVA = ('codigo_heuristico', 'latinos_heuristicos',
                   'outros_Unicode_heuristicos', 'fragmentos_formatos_heuristicos')
PESOS_RESERVA = (4096, 9216, 4096, 1021)


def bytes_token(token, inverso):
    """Converte símbolos ByteLevel aos bytes originais, sem decode com substituição.

    @param token: string de token BPE
    @param inverso: mapa caractere ByteLevel para byte
    @return: bytes originais do token
    @throws ValueError: símbolo fora do alfabeto ByteLevel
    @llmdoc Fragmentos UTF-8 inválidos isoladamente continuam sendo candidatos válidos.
    """
    try:
        return bytes(inverso[caractere] for caractere in token)
    except KeyError as erro:
        raise ValueError('token BPE fora do alfabeto ByteLevel') from erro


def classe_estrutural(bruto):
    """Classifica por heurística publicada, sem alegar idioma ou frequência real.

    @param bruto: bytes do token
    @return: nome da classe estrutural
    @throws ValueError: token vazio
    @llmdoc Prioridade: fragmento UTF-8; operadores/indentação; letras latinas;
        outros Unicode; formatos ASCII remanescentes. Não é classificação semântica.
    """
    if not bruto:
        raise ValueError('token BPE vazio')
    try:
        texto = bruto.decode('utf-8', errors='strict')
    except UnicodeDecodeError:
        return CLASSES_RESERVA[3]
    operadores = ('->', '::', '==', '!=', '<=', '>=', '&&', '||', '/*', '*/', '//',
                  '</', '/>', '\\n', '\\t', '\\u', '${', '```', '"', "'", '(', ')',
                  '{', '}', '[', ']', ';', '=')
    if (all(ord(caractere) < 128 and not caractere.isalnum() for caractere in texto)
            or any(operador in texto for operador in operadores)):
        return CLASSES_RESERVA[0]
    letras = [caractere for caractere in texto if unicodedata.category(caractere).startswith('L')]
    if letras and all('LATIN' in unicodedata.name(caractere, '') for caractere in letras):
        if all(ord(caractere) < 128 or 'LATIN' in unicodedata.name(caractere, '')
               or unicodedata.category(caractere).startswith('M') for caractere in texto):
            return CLASSES_RESERVA[1]
    if any(ord(caractere) >= 128 for caractere in texto):
        return CLASSES_RESERVA[2]
    return CLASSES_RESERVA[3]


def faixa_comprimento(quantidade):
    """Agrupa comprimentos em bytes sem equiparar bytes a caracteres Unicode.

    @param quantidade: comprimento positivo
    @return: limite superior de faixa4/8/16/32 ou64 para acima32
    @throws ValueError: comprimento não positivo
    @llmdoc Faixas recebem aquisição circular para evitar concentração por tamanho.
    """
    if quantidade <= 0:
        raise ValueError('comprimento não positivo')
    return next((limite for limite in (4, 8, 16, 32) if quantidade <= limite), 64)


def iterar_diversidade(candidatos):
    """Intercala comprimentos e baldes de bytes/bigramas determinísticos.

    @param candidatos: tuplas (ID, bytes, rank BPE)
    @return: iterador de IDs sem repetição
    @throws ValueError: token vazio
    @llmdoc Balde=(faixa,primeiro byte,último byte,assinatura bigramas módulo16).
        Baldes usam SHA-256 da chave, não primeiros IDs; dentro do balde rank BPE
        é prior explícito, nunca frequência observada, com ID como último desempate.
    """
    baldes = {}
    for identificador, bruto, prioridade in candidatos:
        bigramas = sorted(set(bruto[indice:indice + 2] for indice in range(len(bruto) - 1)))
        assinatura = hashlib.sha256(b''.join(bigramas)).digest()[0] % 16
        chave = (faixa_comprimento(len(bruto)), bruto[0], bruto[-1], assinatura)
        baldes.setdefault(chave, []).append((prioridade, identificador))
    faixas = {}
    for chave in sorted(baldes, key=lambda item: hashlib.sha256(bytes(item)).digest()):
        fila = deque(identificador for _, identificador in sorted(baldes[chave]))
        faixas.setdefault(chave[0], deque()).append(fila)
    comprimentos = deque(sorted(faixas))
    while comprimentos:
        comprimento = comprimentos.popleft()
        baldes_faixa = faixas[comprimento]
        fila = baldes_faixa.popleft()
        yield fila.popleft()
        if fila:
            baldes_faixa.append(fila)
        if baldes_faixa:
            comprimentos.append(comprimento)


def completar_estrutural(tokenizador, observados, obrigatorios, *, capacidade=CAPACIDADE):
    """Completa suporte insuficiente com reserva explicitamente não observada no corpus.

    @param tokenizador: JSON original do tokenizer
    @param observados: IDs efetivamente vistos na calibração
    @param obrigatorios: IDs obrigatórios verificados
    @param capacidade: cardinalidade exigida
    @return: IDs ordenados e recibo da reserva heurística
    @throws ValueError: capacidade/universo insuficiente ou formato BPE divergente
    @llmdoc V2 conserva todos os observados quando V1 não enche. Reserva tem frequência
        zero NO CORPUS, não frequência global zero; pesos4096/9216/4096/1021 são política.
    """
    base = tokenizador['model']['vocab']
    selecionados = set(observados) | set(obrigatorios)
    restante = capacidade - len(selecionados)
    if restante < 0:
        raise ValueError('reserva estrutural só completa suporte insuficiente')
    bytes_visiveis = list(range(33, 127)) + list(range(161, 173)) + list(range(174, 256))
    caracteres = bytes_visiveis.copy()
    demais = [valor for valor in range(256) if valor not in bytes_visiveis]
    inverso = {chr(caractere): valor for caractere, valor in zip(
        caracteres + list(range(256, 256 + len(demais))), bytes_visiveis + demais)}
    ranks = {}
    merges = tokenizador['model']['merges']
    for prioridade, par in enumerate(merges):
        partes = par.split(' ') if isinstance(par, str) else par
        if len(partes) != 2:
            raise ValueError('merge BPE inválido')
        token = partes[0] + partes[1]
        if token in base:
            ranks.setdefault(base[token], prioridade)
    candidatos = {classe: [] for classe in CLASSES_RESERVA}
    for token, identificador in base.items():
        if identificador in selecionados:
            continue
        bruto = bytes_token(token, inverso)
        classe = classe_estrutural(bruto)
        candidatos[classe].append((identificador, bruto, ranks.get(identificador, len(merges) + identificador)))
    soma_pesos = sum(PESOS_RESERVA)
    cotas = {classe: restante * peso // soma_pesos
             for classe, peso in zip(CLASSES_RESERVA, PESOS_RESERVA)}
    sobras = restante - sum(cotas.values())
    ordem_sobras = sorted(range(len(CLASSES_RESERVA)),
        key=lambda indice: (-(restante * PESOS_RESERVA[indice] % soma_pesos), indice))
    for indice in ordem_sobras[:sobras]:
        cotas[CLASSES_RESERVA[indice]] += 1
    iteradores = {classe: iter(iterar_diversidade(candidatos[classe])) for classe in CLASSES_RESERVA}
    adquiridos = Counter()
    esgotados = set()
    ids_reserva = []
    for _ in range(max(cotas.values(), default=0)):
        for classe in CLASSES_RESERVA:
            if adquiridos[classe] >= cotas[classe] or classe in esgotados:
                continue
            identificador = next(iteradores[classe], None)
            if identificador is None:
                esgotados.add(classe)
            else:
                ids_reserva.append(identificador)
                adquiridos[classe] += 1
    deficits = {classe: cotas[classe] - adquiridos[classe] for classe in CLASSES_RESERVA}
    redistribuidos = Counter()
    while len(ids_reserva) < restante:
        avancou = False
        for classe in CLASSES_RESERVA:
            if len(ids_reserva) == restante:
                break
            if classe in esgotados:
                continue
            identificador = next(iteradores[classe], None)
            if identificador is None:
                esgotados.add(classe)
            else:
                ids_reserva.append(identificador)
                adquiridos[classe] += 1
                redistribuidos[classe] += 1
                avancou = True
        if not avancou:
            raise ValueError('universo insuficiente para reserva estrutural explícita')
    selecionados.update(ids_reserva)
    if len(selecionados) != capacidade or set(ids_reserva) & (observados | obrigatorios):
        raise ValueError('capacidade/deduplicação da reserva inválida')
    recibo = {'versao': 'draft-frequencia-reserva-estrutural-v2',
        'classificacao': 'heuristica_nao_semantica', 'frequencia_reserva': 'zero_NO_CORPUS',
        'pesos_reserva': dict(zip(CLASSES_RESERVA, PESOS_RESERVA)), 'cotas_reserva': cotas,
        'candidatos_por_classe': {classe: len(candidatos[classe]) for classe in CLASSES_RESERVA},
        'adquiridos_por_classe': dict(adquiridos), 'deficits_antes_redistribuicao': deficits,
        'redistribuidos': dict(redistribuidos), 'IDs_reserva': sorted(ids_reserva),
        'observados_conservados': len(observados - obrigatorios),
        'prior_BPE': 'rank_da_primeira_regra_merge_que_forma_token;ausente=len_merges+ID',
        'diversidade': 'comprimento_bytes4_8_16_32_acima32;primeiro_ultimo_byte;SHA256_bigrama_mod16;intercalacao_circular',
        'ordem_classes': list(CLASSES_RESERVA)}
    return sorted(selecionados), recibo


def principal():
    """Executa preparo limitado, mantendo diagnóstico mesmo sem seleção suficiente.

    @return: código0 com seleção completa;2 se faltarem candidatos
    @throws OSError: entrada ausente ou diretório de saída já existente
    @throws ValueError: corpus/tokenizador incompatível
    @llmdoc Importa somente biblioteca tokenizers instalada; não executa código do checkpoint.
    """
    argumentos = argparse.ArgumentParser(description='Seleciona IDs draft com corpus separado, sem GPU.')
    argumentos.add_argument('--tokenizador', type=Path, required=True,
                            help='Caminho do arquivo tokenizer.json do checkpoint')
    argumentos.add_argument('--corpus', type=Path, required=True,
                            help='Caminho do arquivo JSON de calibração (uso=calibracao_selecao, separado_do_aceite=true)')
    argumentos.add_argument('--saida', type=Path, required=True,
                            help='Diretório novo para ids.i32le, ids.txt e manifesto.json')
    argumentos.add_argument('--capacidade', type=int, default=CAPACIDADE,
                            help='Cardinalidade final de IDs selecionados (padrão 65536 = 262.144 bytes; 32768 = 131.072 bytes)')
    argumentos.add_argument('--reserva-estrutural', action='store_true',
                            help='V2 explícita: completa suporte com reserva heurística de frequência zero no corpus (somente em déficit V1)')
    opcoes = argumentos.parse_args()
    universo, obrigatorios, identidade_tokenizador = vocabulario_real(opcoes.tokenizador)
    capacidade = opcoes.capacidade
    if capacidade < len(obrigatorios) + sum(COTAS.values()) or capacidade > len(universo):
        raise ValueError(f'capacidade fora do intervalo permitido [{len(obrigatorios) + sum(COTAS.values())}, {len(universo)}]: {capacidade}')
    dados_corpus = opcoes.corpus.read_bytes()
    corpus = json.loads(dados_corpus)
    from tokenizers import Tokenizer, __version__ as versao_tokenizers
    tokenizador = Tokenizer.from_file(str(opcoes.tokenizador))
    contagens, frequencias_documentais, recibos = contar_corpus(
        corpus, lambda texto: tokenizador.encode(texto, add_special_tokens=False).ids)
    ids, diagnostico = selecionar(contagens, frequencias_documentais, universo, obrigatorios,
                                  capacidade=capacidade)
    if opcoes.reserva_estrutural:
        if ids is not None:
            raise ValueError('V2 estrutural requer déficit V1 explícito; use V1 quando suporte basta')
        observados = set().union(*(set(contagem) for contagem in contagens.values()))
        ids, reserva = completar_estrutural(json.loads(opcoes.tokenizador.read_bytes()), observados, obrigatorios,
                                            capacidade=capacidade)
        diagnostico.update(versao=reserva['versao'], reserva_estrutural=reserva,
                           faltantes_V1=diagnostico['faltantes'], faltantes=0, apto=True,
                           selecionados_diagnostico=len(ids))
    politica = {'versao': diagnostico['versao'], 'ordem_estratos': list(ESTRATOS), 'cotas': COTAS,
        'capacidade': capacidade, 'limite_bytes_documento': 65536, 'limite_tokens_documento': 4096,
        'limite_documentos_estrato': 256, 'deduplicacao': ['sha256_bruto', 'sha256_NFC'],
        'desempates_estrato': ['frequencia_decrescente', 'documentos_decrescente', 'ID_crescente'],
        'reserva': 'soma_exata_frequencias_relativas_peso_igual_documentos_ID',
        'faltantes': 'erro_sem_publicar_IDs'}
    if opcoes.reserva_estrutural:
        politica.update(reserva_estrutural=True, pesos_reserva=dict(zip(CLASSES_RESERVA, PESOS_RESERVA)),
            universo_reserva='tokens_BPE_validos_nao_observados_NO_CORPUS',
            prioridade='todas_ocorrencias_observadas_conservadas;heuristica_bytes_comprimentos_balde_SHA256;rank_BPE_intrabalde;ID',
            redistribuicao='circular_ordem_classes_sem_fallback_oculto')
    diagnostico.update(sha256_tokenizador=identidade_tokenizador,
        sha256_politica=resumo_bytes(serializar(politica)), politica=politica,
        sha256_gerador=resumo_bytes(Path(__file__).read_bytes()),
        IDs_obrigatorios=sorted(obrigatorios),
        sha256_corpus=resumo_bytes(dados_corpus), versao_tokenizers=versao_tokenizers,
        vocabulario_logico=len(universo), linhas_fisicas=248320, documentos=recibos,
        origem_corpus=opcoes.corpus.name, tokenizador=opcoes.tokenizador.name, alvo='draft',
        cabeca_alvo_completa=True, referencia_draft_completa=True,
        contagens={estrato: {str(identificador): quantidade for identificador, quantidade
                            in sorted(contagem.items())} for estrato, contagem in contagens.items()})
    opcoes.saida.mkdir(parents=True, exist_ok=False)
    if ids is not None:
        binario = struct.pack(f'<{capacidade}i', *ids)
        texto = ''.join(str(identificador) + '\n' for identificador in ids).encode('ascii')
        (opcoes.saida / 'ids.i32le').write_bytes(binario)
        (opcoes.saida / 'ids.txt').write_bytes(texto)
        diagnostico.update(sha256_ids=resumo_bytes(binario), sha256_texto_ids=resumo_bytes(texto))
    (opcoes.saida / 'manifesto.json').write_bytes(serializar(diagnostico))
    print(json.dumps({chave: diagnostico[chave] for chave in
                      ('apto', 'candidatos_lexicais_positivos', 'faltantes')}, sort_keys=True))
    return 0 if ids is not None else 2


if __name__ == '__main__':
    raise SystemExit(principal())
