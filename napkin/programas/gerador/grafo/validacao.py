"""Auditoria estrutural independente do construtor: lista de tarefas, faixas e produtores.

Responsabilidades:
- conferir ids, nomes, faixas, modos e imutabilidade dos acessos do Grafo;
- recusar conflito (RAW/WAR/WAW sobreposto) sem caminho de dependência e leitura sem produtor;
- conferir os grupos cooperativos marcados (MembroGrupo) como o host do gfx1151 (contratos_w8a16::conferir_grupos),
  inclusive a instância derivada das arestas diretas, e isentar só os pares do mesmo grupo.

@package napkin.programas.gerador.grafo
@llmdoc `validar` é a rota de produção (aresta direta e, se faltar, fecho por blocos); `validar_bitsets` é a
    referência O(n²/8) com o mesmo veredito. É prova de ordenação do descritor, não da matemática na GPU.
"""
from .descritores import Modo
import heapq


def _coberto(inicio, fim, faixas):
    """Se as faixas cobrem [inicio, fim) sem lacuna.

    @param inicio: início da faixa lida
    @param fim: fim (exclusivo) da faixa lida
    @param faixas: lista de (inicio, fim) dos produtores
    @return: bool True se a união das faixas cobre [inicio, fim)
    @llmdoc Usada só nos buffers não inicializados (temporários): leitura sem produtor é recusada.
    """
    cursor = inicio
    for a, b in sorted(faixas):
        if a > cursor:
            break
        cursor = max(cursor, b)
        if cursor >= fim:
            return True
    return cursor >= fim


def validar_bitsets(grafo):
    """REFERÊNCIA (algoritmo original, memória O(n²/8)): o mesmo veredito de `validar`.

    Rejeita leitura sem produtor e conflitos sem caminho de dependência.
    Usa fecho transitivo em bitsets e outra passagem sobre acessos. É uma prova
    de ordenação do descritor, não uma prova de implementação matemática GPU.

    @param grafo: Grafo
    @return: dict com contagens (tarefas, buffers, arestas) e as provas (aciclico, acessos_ordenados,
        leituras_cobertas)
    @throws ValueError: ids/nomes inválidos, ciclo, faixa/modo inválido, escrita em imutável, conflito sem
        dependência, leitura sem produtor ou mais de um nó final
    @llmdoc Não confere os grupos cooperativos (não chama _grupos); usada só nos testes de equivalência com
        `validar`.
    """
    if [b.id for b in grafo.buffers] != list(range(len(grafo.buffers))):
        raise ValueError("Ids de buffers inválidos.")
    if len({b.nome for b in grafo.buffers}) != len(grafo.buffers):
        raise ValueError("Nomes de buffers duplicados.")
    ordem, filhos = grafo.ordem_topologica()
    ancestrais = [0] * len(grafo.tarefas)
    por_buffer = [[] for _ in grafo.buffers]
    for id_tarefa in ordem:
        t = grafo.tarefas[id_tarefa]
        if t.flops < 0:
            raise ValueError("FLOPs negativos.")
        for dep in t.dependencias:
            ancestrais[t.id] |= ancestrais[dep] | (1 << dep)
        for indice, a in enumerate(t.acessos):
            if not 0 <= a.buffer < len(grafo.buffers):
                raise ValueError("Buffer inexistente.")
            b = grafo.buffers[a.buffer]
            if a.modo not in (Modo.LER, Modo.GRAVAR, Modo.LER_GRAVAR) or not 0 <= a.inicio < a.fim <= b.elementos:
                raise ValueError(f"Faixa/modo inválido: {t.nome} / {b.nome}")
            if not 0 <= a.volume <= a.quantidade:
                raise ValueError("Volume transferido fora da faixa conservadora.")
            if b.categoria in ("peso", "entrada") and a.modo & Modo.GRAVAR:
                raise ValueError(f"Escrita em buffer imutável: {b.nome}")
            if b.categoria not in ("peso", "entrada"):
                por_buffer[a.buffer].append((t.id, indice, a))
    # Varredura por endereço, independente da estrutura usada pelo construtor.
    for b, registros in zip(grafo.buffers, por_buffer):
        expiracoes, leitores, escritores, coberturas = [], {}, {}, {}
        for chave, registro in enumerate(sorted(registros, key=lambda item: item[2].inicio)):
            id_tarefa, indice, a = registro
            while expiracoes and expiracoes[0][0] <= a.inicio:
                _, antigo = heapq.heappop(expiracoes)
                leitores.pop(antigo, None)
                escritores.pop(antigo, None)
            candidatos = escritores.copy()
            if a.modo & Modo.GRAVAR:
                candidatos.update(leitores)
            for outro_id, outro_indice, outro in candidatos.values():
                if outro_id == id_tarefa:
                    continue
                antes = bool((ancestrais[id_tarefa] >> outro_id) & 1)
                depois = bool((ancestrais[outro_id] >> id_tarefa) & 1)
                if not antes and not depois:
                    raise ValueError(f"Conflito sem dependência: {grafo.tarefas[outro_id].nome} / {grafo.tarefas[id_tarefa].nome} / {b.nome}")
                intersecao = (max(a.inicio, outro.inicio), min(a.fim, outro.fim))
                if antes and a.modo & Modo.LER and outro.modo & Modo.GRAVAR:
                    coberturas.setdefault((id_tarefa, indice), []).append(intersecao)
                if depois and outro.modo & Modo.LER and a.modo & Modo.GRAVAR:
                    coberturas.setdefault((outro_id, outro_indice), []).append(intersecao)
            if a.modo & Modo.LER:
                leitores[chave] = registro
            if a.modo & Modo.GRAVAR:
                escritores[chave] = registro
            heapq.heappush(expiracoes, (a.fim, chave))
        if not b.inicializado:
            for id_tarefa, indice, a in registros:
                if a.modo & Modo.LER and not _coberto(a.inicio, a.fim, coberturas.get((id_tarefa, indice), [])):
                    raise ValueError(f"Leitura sem produtor: {grafo.tarefas[id_tarefa].nome} / {b.nome}")
    finais = [i for i, lista in enumerate(filhos) if not lista]
    if len(finais) != 1 or grafo.tarefas[finais[0]].nome != "fim":
        raise ValueError("Todas as tarefas devem alcançar um único nó fim.")
    return {"tarefas": len(grafo.tarefas), "buffers": len(grafo.buffers),
            "arestas": sum(len(t.dependencias) for t in grafo.tarefas), "aciclico": True,
            "acessos_ordenados": True, "leituras_cobertas": True}


def _grupos(grafo):
    """Índice dos grupos cooperativos marcados, conferidos como contratos_w8a16::conferir_grupos do host.

    @param grafo: Grafo com grupos_cooperativos (MembroGrupo)
    @return: dict (tarefa, buffer) -> índice do grupo; vazio sem grupos
    @throws ValueError: membro fora do grafo ou sem gravação no buffer, instância diferente da derivada pelo host,
        totais divergentes, itens sobrepostos, vazios ou com lacuna, grupo que não cobre o total, ou tarefa em dois
        grupos do mesmo buffer
    @llmdoc O grupo é (chave, buffer, instancia); os itens dos membros, ordenados, cobrem [0, total) sem sobreposição.
        Um par de tarefas distintas do mesmo grupo não conflita no buffer do grupo; os demais pares, inclusive os de
        instâncias diferentes do mesmo (chave, buffer), seguem a regra comum (o leitor posterior depende de cada
        membro que sobrepõe a leitura). O MKG1 não carrega a instância: o host a deriva das arestas diretas entre
        membros da mesma (chave, buffer) (_instancias_host); a partição marcada tem de ser essa.
    """
    indice, grupos, por_classe = {}, {}, {}
    for m in grafo.grupos_cooperativos:
        if not (0 <= m.tarefa < len(grafo.tarefas) and 0 <= m.buffer < len(grafo.buffers)) or not any(
                a.buffer == m.buffer and a.modo & Modo.GRAVAR for a in grafo.tarefas[m.tarefa].acessos):
            raise ValueError("Membro de grupo cooperativo sem gravação no buffer do grupo.")
        grupos.setdefault((m.chave, m.buffer, m.instancia), []).append(m)
        por_classe.setdefault((m.chave, m.buffer), []).append(m)
    for i, (chave, membros) in enumerate(sorted(grupos.items())):
        cursor = 0
        for m in sorted(membros, key=lambda x: x.item_inicio):
            if m.total != membros[0].total:
                raise ValueError("Grupo cooperativo com totais divergentes.")
            if m.item_inicio != cursor or m.item_fim <= m.item_inicio:
                raise ValueError("Grupo cooperativo com itens sobrepostos, vazios ou com lacuna.")
            cursor = m.item_fim
            if (m.tarefa, m.buffer) in indice:
                raise ValueError("Tarefa em dois grupos cooperativos do mesmo buffer.")
            indice[(m.tarefa, m.buffer)] = i
        if cursor != membros[0].total:
            raise ValueError("Grupo cooperativo não cobre todos os itens.")
    for membros in por_classe.values():
        derivada = _instancias_host(grafo, membros)
        pares = {(m.instancia, derivada[m.tarefa]) for m in membros}
        if len({i for i, _ in pares}) != len(pares) or len({d for _, d in pares}) != len(pares):
            raise ValueError("Instância do grupo cooperativo diverge da derivada pelas arestas diretas (host).")
    return indice


def _instancias_host(grafo, membros):
    """Instância de cada membro de uma (chave, buffer) como contratos_w8a16::derivar_instancias do host.

    @param grafo: Grafo
    @param membros: MembroGrupo da mesma (chave, buffer)
    @return: dict tarefa -> instância derivada (0 sem aresta direta para outro membro; senão 1 + a maior instância
        dos membros de que a tarefa depende diretamente)
    @llmdoc Ids topológicos: em ordem de tarefa, toda dependência direta entre membros já tem a instância calculada.
    """
    ids = sorted({m.tarefa for m in membros})
    nivel = {}
    for t in ids:
        ds = [nivel[d] for d in grafo.tarefas[t].dependencias if d in nivel]
        nivel[t] = 1 + max(ds) if ds else 0
    return nivel


def _varrer_acessos(grafo, por_buffer, consultar, *, vereditos=True, grupo=None):
    """A varredura por endereço de `validar_bitsets`, com o teste de ancestralidade delegado:
    consultar(id_tarefa, outro_id) -> (antes, depois). Mesma ordem de consultas e de erros.
    vereditos=False: só enumera as consultas (sem coberturas nem erros).

    @param grafo: Grafo
    @param por_buffer: por buffer, lista de (id_tarefa, índice do acesso, Acesso) dos buffers mutáveis
    @param consultar: função (id_tarefa, outro_id) -> (antes, depois)
    @param vereditos: False = só enumera as consultas
    @param grupo: índice de _grupos; pares do mesmo grupo cooperativo no buffer não são consultados
    @return: None
    @throws ValueError: conflito sem dependência ou leitura sem produtor (só com vereditos)
    @llmdoc Usada pelos passos 1 e 3 do fecho por blocos de `validar`.
    """
    grupo = grupo or {}
    for b, registros in zip(grafo.buffers, por_buffer):
        expiracoes, leitores, escritores, coberturas = [], {}, {}, {}
        for chave, registro in enumerate(sorted(registros, key=lambda item: item[2].inicio)):
            id_tarefa, indice, a = registro
            while expiracoes and expiracoes[0][0] <= a.inicio:
                _, antigo = heapq.heappop(expiracoes)
                leitores.pop(antigo, None)
                escritores.pop(antigo, None)
            candidatos = escritores.copy()
            if a.modo & Modo.GRAVAR:
                candidatos.update(leitores)
            for outro_id, outro_indice, outro in candidatos.values():
                if outro_id == id_tarefa or (grupo and grupo.get((outro_id, b.id), -1) == grupo.get(
                        (id_tarefa, b.id), -2)):
                    continue
                antes, depois = consultar(id_tarefa, outro_id)
                if not vereditos:
                    continue
                if not antes and not depois:
                    raise ValueError(f"Conflito sem dependência: {grafo.tarefas[outro_id].nome} / {grafo.tarefas[id_tarefa].nome} / {b.nome}")
                intersecao = (max(a.inicio, outro.inicio), min(a.fim, outro.fim))
                if antes and a.modo & Modo.LER and outro.modo & Modo.GRAVAR:
                    coberturas.setdefault((id_tarefa, indice), []).append(intersecao)
                if depois and outro.modo & Modo.LER and a.modo & Modo.GRAVAR:
                    coberturas.setdefault((outro_id, outro_indice), []).append(intersecao)
            if a.modo & Modo.LER:
                leitores[chave] = registro
            if a.modo & Modo.GRAVAR:
                escritores[chave] = registro
            heapq.heappush(expiracoes, (a.fim, chave))
        if vereditos and not b.inicializado:
            for id_tarefa, indice, a in registros:
                if a.modo & Modo.LER and not _coberto(a.inicio, a.fim, coberturas.get((id_tarefa, indice), [])):
                    raise ValueError(f"Leitura sem produtor: {grafo.tarefas[id_tarefa].nome} / {b.nome}")


class _SemArestaDireta(Exception):
    """Par conflitante sem aresta direta: a ancestralidade exige o fecho (caminho geral).

    @llmdoc Levantada por _varrer_direto e capturada por `validar`, que cai no fecho por blocos.
    """


def _varrer_direto(grafo, por_buffer, pos, grupo=None):
    """R42: a varredura de `_varrer_acessos` com a ancestralidade respondida pela aresta direta.

    Uma aresta direta implica ancestralidade, então toda resposta dada aqui é a mesma do fecho.
    Num grafo do `Construtor` todo par conflitante (faixas sobrepostas com escrita) tem aresta
    direta do posterior ao anterior; quando falta (grafo manual/mutado), levanta _SemArestaDireta
    e `validar` refaz tudo pelo fecho por blocos. Antes desse ponto as respostas, a ordem e a
    primeira mensagem de erro são as da varredura original (os vereditos anteriores não mudam).

    @param grafo: Grafo
    @param por_buffer: por buffer, lista de (id_tarefa, índice do acesso, Acesso) dos buffers mutáveis
    @param pos: posição topológica de cada tarefa
    @param grupo: índice de _grupos; pares do mesmo grupo cooperativo no buffer não conflitam
    @return: None
    @throws _SemArestaDireta: par conflitante sem aresta direta
    @throws ValueError: leitura sem produtor
    @llmdoc Dependências com mais de 16 ids viram frozenset (cache por tarefa) para o teste de pertença.
    """
    tarefas = grafo.tarefas
    grandes = {}

    def conj(i):
        """Dependências da tarefa i como frozenset (cache).

        @param i: id da tarefa
        @return: frozenset das dependências diretas
        """
        s = grandes.get(i)
        if s is None:
            s = grandes[i] = frozenset(tarefas[i].dependencias)
        return s
    ler, gravar = int(Modo.LER), int(Modo.GRAVAR)
    heappush, heappop = heapq.heappush, heapq.heappop
    for b, registros in zip(grafo.buffers, por_buffer):
        if not registros:
            continue
        cobrir = not b.inicializado  # as coberturas só decidem em buffer não inicializado
        expiracoes, leitores, escritores, coberturas = [], {}, {}, {}
        for chave, registro in enumerate(sorted(registros, key=lambda item: item[2].inicio)):
            id_tarefa, indice, a = registro
            inicio, modo = a.inicio, int(a.modo)
            fim = inicio + a.quantidade
            while expiracoes and expiracoes[0][0] <= inicio:
                _, antigo = heappop(expiracoes)
                leitores.pop(antigo, None)
                escritores.pop(antigo, None)
            grava = modo & gravar
            if escritores or (grava and leitores):
                pt = pos[id_tarefa]
                dt = tarefas[id_tarefa].dependencias
                if len(dt) > 16:
                    dt = conj(id_tarefa)
                lendo = cobrir and modo & ler
                # Mesma ordem de `escritores.copy(); update(leitores)`: escritores, depois leitores novos.
                candidatos = list(escritores.values())
                if grava:
                    candidatos += [r for k, r in leitores.items() if k not in escritores]
                for outro_id, outro_indice, outro in candidatos:
                    if outro_id == id_tarefa or (grupo and grupo.get((outro_id, b.id), -1) == grupo.get(
                            (id_tarefa, b.id), -2)):
                        continue
                    if pos[outro_id] < pt:  # só `antes` é possível
                        if outro_id not in dt:
                            raise _SemArestaDireta
                        if lendo and outro.modo & gravar:
                            o_inicio = outro.inicio
                            coberturas.setdefault((id_tarefa, indice), []).append(
                                (inicio if inicio > o_inicio else o_inicio, min(fim, o_inicio + outro.quantidade)))
                    else:  # só `depois` é possível
                        do = tarefas[outro_id].dependencias
                        if id_tarefa not in (do if len(do) <= 16 else conj(outro_id)):
                            raise _SemArestaDireta
                        if cobrir and grava and outro.modo & ler:
                            o_inicio = outro.inicio
                            coberturas.setdefault((outro_id, outro_indice), []).append(
                                (inicio if inicio > o_inicio else o_inicio, min(fim, o_inicio + outro.quantidade)))
            if modo & ler:
                leitores[chave] = registro
            if grava:
                escritores[chave] = registro
            heappush(expiracoes, (fim, chave))
        if cobrir:
            for id_tarefa, indice, a in registros:
                if a.modo & ler and not _coberto(a.inicio, a.fim, coberturas.get((id_tarefa, indice), [])):
                    raise ValueError(f"Leitura sem produtor: {grafo.tarefas[id_tarefa].nome} / {b.nome}")


def validar(grafo, *, limite_bytes_bloco=1 << 30):
    """Rejeita leitura sem produtor e conflitos sem caminho de dependência.

    Mesmo veredito, mesmas consultas e mesma primeira mensagem de erro de `validar_bitsets`
    (o fecho transitivo em bitsets de n tarefas custava n²/16 bytes: ~35 GB num grupo de
    nível 4/5 B8T4 do encaixe, R39), com memória limitada:
      1. a varredura por endereço registra cada par a consultar (posições topológicas
         menor/maior: um ancestral sempre vem antes na ordem topológica);
      2. o fecho é calculado por blocos de posições de origem (bits [lo, hi) de cada
         tarefa posterior a lo; ~limite_bytes_bloco por bloco) e responde os pares do bloco;
      3. a varredura é repetida com as respostas, na mesma ordem, aplicando as coberturas
         e levantando o primeiro conflito/leitura sem produtor exatamente como antes.
    R42: antes disso, uma única varredura responde cada par pela aresta direta (que implica
    ancestralidade); os passos 1–3 só rodam se algum par conflitante não tiver aresta direta.
    É uma prova de ordenação do descritor, não uma prova de implementação matemática GPU.

    @param grafo: Grafo (com ou sem grupos cooperativos)
    @param limite_bytes_bloco: memória aproximada do fecho por bloco
    @return: dict como o de `validar_bitsets`
    @throws ValueError: as recusas de `validar_bitsets` e as de _grupos
    @llmdoc Os grupos cooperativos (_grupos) isentam só os pares do mesmo grupo nas duas varreduras.
    """
    from array import array
    if [b.id for b in grafo.buffers] != list(range(len(grafo.buffers))):
        raise ValueError("Ids de buffers inválidos.")
    if len({b.nome for b in grafo.buffers}) != len(grafo.buffers):
        raise ValueError("Nomes de buffers duplicados.")
    ordem, filhos = grafo.ordem_topologica()
    n = len(grafo.tarefas)
    pos = [0] * n
    for p, t in enumerate(ordem):
        pos[t] = p
    por_buffer = [[] for _ in grafo.buffers]
    for id_tarefa in ordem:
        t = grafo.tarefas[id_tarefa]
        if t.flops < 0:
            raise ValueError("FLOPs negativos.")
        for indice, a in enumerate(t.acessos):
            if not 0 <= a.buffer < len(grafo.buffers):
                raise ValueError("Buffer inexistente.")
            b = grafo.buffers[a.buffer]
            if a.modo not in (Modo.LER, Modo.GRAVAR, Modo.LER_GRAVAR) or not 0 <= a.inicio < a.fim <= b.elementos:
                raise ValueError(f"Faixa/modo inválido: {t.nome} / {b.nome}")
            if not 0 <= a.volume <= a.quantidade:
                raise ValueError("Volume transferido fora da faixa conservadora.")
            if b.categoria in ("peso", "entrada") and a.modo & Modo.GRAVAR:
                raise ValueError(f"Escrita em buffer imutável: {b.nome}")
            if b.categoria not in ("peso", "entrada"):
                por_buffer[a.buffer].append((t.id, indice, a))
    grupo = _grupos(grafo)  # PORTE-395: grupos cooperativos marcados (vazio fora do gfx1151)
    # R42: caminho rápido (aresta direta); o fecho por blocos só roda se algum par não tiver aresta.
    try:
        _varrer_direto(grafo, por_buffer, pos, grupo)
    except _SemArestaDireta:
        pass
    else:
        return _resumo_validado(grafo, filhos)
    # 1. Pares a consultar (posição do possível ancestral, posição do descendente).
    baixos, altos = array('I'), array('I')

    def registrar(id_tarefa, outro_id):
        """Registra o par a consultar no fecho (passo 1).

        @param id_tarefa: tarefa do acesso corrente
        @param outro_id: tarefa do acesso ativo sobreposto
        @return: (None, None) (sem veredito no passo 1)
        """
        pt, po = pos[id_tarefa], pos[outro_id]
        baixos.append(min(pt, po))
        altos.append(max(pt, po))
        return None, None
    _varrer_acessos(grafo, por_buffer, registrar, vereditos=False, grupo=grupo)
    # 2. Fecho por blocos de origem.
    resposta = bytearray(len(baixos))
    if len(baixos):
        bloco = max(64, min(n, (8 * limite_bytes_bloco) // max(1, n)))
        por_bloco = {}
        for k, lo in enumerate(baixos):
            por_bloco.setdefault(lo // bloco, []).append(k)
        deps_pos = [None] * n
        for p, t in enumerate(ordem):
            deps_pos[p] = [pos[d] for d in grafo.tarefas[t].dependencias]
        for c in sorted(por_bloco):
            lo, hi = c * bloco, min(n, (c + 1) * bloco)
            consultas = por_bloco[c]
            ultimo = max(altos[k] for k in consultas)
            anc = {}
            for p in range(lo + 1, ultimo + 1):
                v = 0
                for d in deps_pos[p]:
                    if d >= lo:
                        v |= anc.get(d, 0)
                        if d < hi:
                            v |= 1 << (d - lo)
                if v:
                    anc[p] = v
            for k in consultas:
                resposta[k] = (anc.get(altos[k], 0) >> (baixos[k] - lo)) & 1
            del anc
        del por_bloco, deps_pos
    # 3. Mesma varredura com os vereditos, na mesma ordem.
    cursor = iter(range(len(resposta)))

    def consultar(id_tarefa, outro_id):
        """Resposta do fecho para o próximo par, na ordem do passo 1 (passo 3).

        @param id_tarefa: tarefa do acesso corrente
        @param outro_id: tarefa do acesso ativo sobreposto
        @return: (antes, depois) pela posição topológica
        """
        r = bool(resposta[next(cursor)])
        return (r, False) if pos[outro_id] < pos[id_tarefa] else (False, r)
    _varrer_acessos(grafo, por_buffer, consultar, grupo=grupo)
    return _resumo_validado(grafo, filhos)


def _resumo_validado(grafo, filhos):
    """Confere o nó final único e monta o resumo de `validar`.

    @param grafo: Grafo
    @param filhos: filhos de cada tarefa (de ordem_topologica)
    @return: dict com contagens e provas
    @throws ValueError: mais de um nó sem filhos ou o final não se chama fim
    """
    finais = [i for i, lista in enumerate(filhos) if not lista]
    if len(finais) != 1 or grafo.tarefas[finais[0]].nome != "fim":
        raise ValueError("Todas as tarefas devem alcançar um único nó fim.")
    return {"tarefas": len(grafo.tarefas), "buffers": len(grafo.buffers),
            "arestas": sum(len(t.dependencias) for t in grafo.tarefas), "aciclico": True,
            "acessos_ordenados": True, "leituras_cobertas": True}
