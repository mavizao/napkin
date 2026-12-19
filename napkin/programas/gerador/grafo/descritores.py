"""Contrato independente de backend para tarefas, acessos e buffers lógicos.

Faixas são medidas em elementos, em layout lógico contíguo. Caches paginados
exigem tradução pela tabela de páginas; gather/expert exigem resolução dinâmica.
O volume transferido pode ser menor que a faixa conservadora de dependência.

Responsabilidades:
- tipos do descritor: Opcode, Modo, Buffer, Acesso, Tarefa, MembroGrupo e Grafo (com to_dict/from_dict);
- Construtor: buffers por nome, tarefas com RAW/WAR/WAW inferidos pelas faixas e grupos cooperativos marcados;
- atalhos ler/gravar/atualizar de um Acesso ao buffer inteiro ou a uma faixa.

@package napkin.programas.gerador.grafo
@llmdoc O MKG1 (grafo.abi) serializa tarefas, dependências, acessos e parâmetros; os grupos cooperativos não vão
    no MKG1 (o host do gfx1151 os deriva da tarefa e das arestas diretas).
"""
from dataclasses import asdict, dataclass, field
from enum import IntEnum
from functools import cached_property
import heapq
import json
from math import prod

from .intervalos import Intervalos


class Opcode(IntEnum):
    """Opcodes do descritor (mesmos valores de grafo_abi.h).

    @llmdoc Valor gravado na palavra 1 da tarefa do MKG1.
    """
    EMBEDDING = 1
    NORMA = 2
    GEMM = 3
    HC_ATIVAR = 4
    HC_MISTURAR = 5
    HC_INJETAR = 6
    PLE_HASH = 7
    PLE_GATHER = 8
    PLE_GATE = 9
    CONVOLUCAO = 10
    PLE_RESIDUAL = 11
    GDN_PREPARAR = 12
    GDN_ATUALIZAR = 13
    GDN_GATE = 14
    QSA_PREPARAR = 15
    QSA_CACHE = 16
    QSA_COMPRIMIR = 17
    QSA_PONTUAR = 18
    QSA_SELECIONAR = 19
    QSA_ATENDER = 20
    MOE_ROTEAR = 21
    MLP_ATIVAR = 22
    MOE_REDUZIR = 23
    GEMM_PARCIAL = 24
    SOMAR_PARCIAIS = 25
    ARGMAX_PARCIAL = 26
    ARGMAX = 27
    PUBLICAR_ESTADO = 28
    FIM = 29
    SOMAR = 30
    COPIAR = 31
    PUBLICAR_COMPRIMENTO = 32
    GDN_RECONSTRUIR = 33


class Modo(IntEnum):
    """Modo de acesso: bit 1 = ler, bit 2 = gravar.

    @llmdoc LER_GRAVAR é o modo dos estados versionados.
    """
    LER = 1
    GRAVAR = 2
    LER_GRAVAR = 3


TAMANHO_DTYPE = {"f32": 4, "bf16": 2, "fp8": 1, "i32": 4, "i64": 8}


@dataclass(frozen=True)
class Buffer:
    """Buffer lógico do grafo.

    @llmdoc categoria: temporario, entrada, estado ou peso (entrada e peso são imutáveis no passo); resolucao e
        origem descrevem a tradução do endereço (direta, paginada, gather) e a fonte do peso.
    """
    id: int
    nome: str
    forma: tuple[int, ...]
    dtype: str = "f32"
    categoria: str = "temporario"
    resolucao: str = "direta"
    origem: str = ""

    @cached_property
    def elementos(self):  # R42: forma imutável; calculado uma vez (era prod() a cada leitura/gravação)
        """Elementos do buffer.

        @return: int produto da forma
        """
        return prod(self.forma)

    @property
    def bytes(self):
        """Tamanho em bytes.

        @return: int elementos × tamanho do dtype
        """
        return self.elementos * TAMANHO_DTYPE[self.dtype]

    @property
    def inicializado(self):
        """Se o buffer já tem valor no começo do passo.

        @return: bool True para entrada, estado e peso
        @llmdoc Leitura de buffer não inicializado exige produtor no grafo (grafo.validacao).
        """
        return self.categoria in ("entrada", "estado", "peso")


@dataclass(frozen=True)
class Acesso:
    """Acesso de uma tarefa a uma faixa [inicio, inicio + quantidade) de um buffer.

    @llmdoc transferidos: volume real quando menor que a faixa conservadora de dependência.
    """
    buffer: int
    modo: Modo
    inicio: int
    quantidade: int
    transferidos: int | None = None

    @property
    def fim(self):
        """Fim (exclusivo) da faixa.

        @return: int inicio + quantidade
        """
        return self.inicio + self.quantidade

    @property
    def volume(self):
        """Elementos transferidos.

        @return: int transferidos, ou a quantidade quando não informado
        """
        return self.quantidade if self.transferidos is None else self.transferidos

    def sobrepoe(self, outro):
        """Se as faixas dos dois acessos se sobrepõem no mesmo buffer.

        @param outro: Acesso
        @return: bool
        """
        return self.buffer == outro.buffer and self.inicio < outro.fim and outro.inicio < self.fim


@dataclass(frozen=True)
class MembroGrupo:
    """Membro de um grupo cooperativo: espelho de contratos_w8a16::MembroGrupo do host do gfx1151.

    @llmdoc Tarefa que grava (ou lê e grava, nos estados) um span sobreposto ao das outras tarefas da mesma classe
        e, no device, só os itens [item_inicio, item_fim) de total. chave = (opcode << 8) | CORPO; o grupo é
        (chave, buffer, instancia). A admissão do host deriva os mesmos campos da tarefa do MKG1 (opcode, CORPO, início
        e quantidade); o MKG1 não carrega a marcação. `instancia` (0 = a única) separa grupos da mesma classe que
        gravam o mesmo estado em sequência, ordenados por dependência: as passadas do draft a16 sobre o KV do MTP
        (STUBS §9.draft). O host deriva a mesma partição das arestas diretas entre membros da mesma (chave, buffer)
        (contratos_w8a16::derivar_instancias); grafo.validacao._grupos confere que a instância marcada é essa.
    """
    tarefa: int
    buffer: int
    chave: int
    item_inicio: int
    item_fim: int
    total: int
    instancia: int = 0


@dataclass(frozen=True)
class Tarefa:
    """Tarefa do grafo: opcode, faixa de itens, dependências diretas, acessos e parâmetros.

    @llmdoc id = índice na lista de tarefas; dependências com id menor nos grafos do Construtor.
    """
    id: int
    nome: str
    opcode: Opcode
    camada: int = -1
    requisicao: int = -1
    cabeca: int = -1
    inicio: int = 0
    quantidade: int = 0
    dependencias: tuple[int, ...] = ()
    acessos: tuple[Acesso, ...] = ()
    parametros: dict[str, int] = field(default_factory=dict)
    flops: int = 0


@dataclass
class Grafo:
    """Grafo de tarefas com os buffers, os metadados e os grupos cooperativos marcados.

    @llmdoc grupos_cooperativos: tupla de MembroGrupo (vazia fora do gfx1151), conferida por grafo.validacao.
    """
    buffers: list[Buffer]
    tarefas: list[Tarefa]
    metadados: dict
    grupos_cooperativos: tuple = ()

    def to_dict(self):
        """Representação legível que preserva os ids e o contrato de acessos.

        @return: dict versão 1; 'grupos_cooperativos' só quando há membros (grafo sem grupo sai igual ao de antes), cada
            membro sem a `instancia` quando ela é 0 (grupos únicos saem iguais aos de antes)
        @llmdoc Ida e volta com from_dict preservam o grafo.
        """
        r = {"versao": 1, "metadados": json.loads(json.dumps(self.metadados)),
             "buffers": [asdict(b) for b in self.buffers],
             "tarefas": [asdict(t) for t in self.tarefas]}
        if self.grupos_cooperativos:
            r["grupos_cooperativos"] = [{k: v for k, v in asdict(m).items() if k != "instancia" or v}
                                        for m in self.grupos_cooperativos]
        return r

    @classmethod
    def from_dict(cls, objeto):
        """Grafo a partir do dict de to_dict.

        @param objeto: dict versão 1
        @return: Grafo
        @throws ValueError: versão desconhecida
        @llmdoc Membro sem 'instancia' volta com instancia 0.
        """
        if objeto["versao"] != 1:
            raise ValueError("Versão de grafo desconhecida.")
        buffers = [Buffer(**(item | {"forma": tuple(item["forma"])})) for item in objeto["buffers"]]
        tarefas = []
        for item in objeto["tarefas"]:
            acessos = tuple(Acesso(**(a | {"modo": Modo(a["modo"])})) for a in item["acessos"])
            tarefas.append(Tarefa(**(item | {"opcode": Opcode(item["opcode"]), "acessos": acessos,
                                            "dependencias": tuple(item["dependencias"])})))
        grupos = tuple(MembroGrupo(**m) for m in objeto.get("grupos_cooperativos", ()))
        return cls(buffers, tarefas, objeto["metadados"], grupos)

    def ordem_topologica(self):
        """Kahn com ids estáveis; rejeita ciclos sem supor ordem de criação.

        @return: (ordem, filhos): lista de ids na ordem topológica e, por tarefa, a lista de filhos
        @throws ValueError: ids não contíguos, dependência duplicada ou inválida, ou ciclo
        @llmdoc Com toda dependência de id menor, a ordem é 0..n-1 sem a fila (R42).
        """
        if [t.id for t in self.tarefas] != list(range(len(self.tarefas))):
            raise ValueError("Ids de tarefas devem ser contíguos e corresponder ao índice.")
        n = len(self.tarefas)
        pendentes, filhos = [], [[] for _ in self.tarefas]
        crescente = True  # todas as dependências com id menor
        for t in self.tarefas:
            deps, i = t.dependencias, t.id
            if len(deps) > 1 and len(deps) != len(set(deps)):
                raise ValueError(f"Dependência duplicada: {t.nome}")
            pendentes.append(len(deps))
            for dep in deps:
                if not 0 <= dep < n or dep == i:
                    raise ValueError(f"Dependência inválida: {t.nome}")
                filhos[dep].append(i)
                if dep > i:
                    crescente = False
        if crescente:
            # R42: com toda dependência de id menor, Kahn com heap de ids devolve 0..n-1 (o menor
            # pendente sempre está pronto): a mesma ordem, sem a fila.
            return list(range(n)), filhos
        prontos = [i for i, n in enumerate(pendentes) if not n]
        heapq.heapify(prontos)
        ordem = []
        while prontos:
            atual = heapq.heappop(prontos)
            ordem.append(atual)
            for filho in filhos[atual]:
                pendentes[filho] -= 1
                if not pendentes[filho]:
                    heapq.heappush(prontos, filho)
        if len(ordem) != len(self.tarefas):
            raise ValueError("Ciclo no grafo de tarefas.")
        return ordem, filhos


_GRAVAR = int(Modo.GRAVAR)  # caminho quente do construtor (IntEnum custa por operação)


class Construtor:
    """Infere RAW/WAR/WAW pelas faixas; não reutiliza armazenamento temporário.

    Entradas/pesos/estado já existem no começo do passo. Temporários recebem
    nomes e alocações lógicas distintos; reutilização física é trabalho futuro.

    @llmdoc historico (todos os acessos) e escritas (só gravações) são índices de intervalos por buffer.
    """
    def __init__(self):
        """Construtor vazio.

        @return: None
        """
        self.buffers, self.tarefas = [], []
        self.nomes, self.historico = {}, {}
        self.escritas = {}
        self.grupos_cooperativos = []

    def marcar_grupo_cooperativo(self, ids, itens, total, instancia=0):
        """Marca um grupo cooperativo e tira as arestas internas que as faixas sobrepostas induziram.

        @param ids: ids das tarefas do grupo (mesma classe opcode/CORPO)
        @param itens: (item_inicio, item_fim) de cada tarefa, na ordem de ids
        @param total: itens do grupo
        @param instancia: 0 = grupo único da classe no buffer; > 0 = instância de um grupo repetido sobre o mesmo estado
            (passadas do draft a16), ver MembroGrupo
        @return: None
        @throws ValueError: grupo vazio, classes divergentes ou itens que não cobrem [0, total) sem sobreposição
        @llmdoc Cada buffer mutável gravado pelos membros vira um grupo (chave, buffer, instancia) com um MembroGrupo
            por tarefa, como contratos_w8a16::membro do host. As arestas internas saem; as de fora ficam, e leitores
            posteriores dependem de todos os membros (o histórico de escritas não muda). grafo.validacao aceita a
            sobreposição só entre membros marcados do mesmo grupo.
        """
        from dataclasses import replace
        ids, itens = list(ids), list(itens)
        if not ids or len(itens) != len(ids):
            raise ValueError("Grupo cooperativo vazio ou com itens divergentes dos membros.")
        if type(instancia) is not int or instancia < 0:
            raise ValueError("Instância do grupo cooperativo exige int >= 0.")
        classes = {(int(self.tarefas[i].opcode), self.tarefas[i].parametros.get("CORPO")) for i in ids}
        if len(classes) != 1 or None in {c for _, c in classes}:
            raise ValueError("Grupo cooperativo exige uma única classe (opcode, CORPO).")
        op, corpo = classes.pop()
        cursor = 0
        for ini, fim in sorted(itens):
            if ini != cursor or fim <= ini:
                raise ValueError("Grupo cooperativo com itens sobrepostos, vazios ou com lacuna.")
            cursor = fim
        if cursor != total:
            raise ValueError("Grupo cooperativo não cobre todos os itens.")
        membros = set(ids)
        for i, (ini, fim) in zip(ids, itens):
            t = self.tarefas[i]
            self.tarefas[i] = replace(t, dependencias=tuple(d for d in t.dependencias if d not in membros))
            vistos = set()
            for a in t.acessos:
                if (int(a.modo) & _GRAVAR and a.buffer not in vistos
                        and self.buffers[a.buffer].categoria not in ("peso", "entrada")):
                    vistos.add(a.buffer)
                    self.grupos_cooperativos.append(MembroGrupo(i, a.buffer, (op << 8) | corpo, ini, fim, total,
                                                                instancia))

    def buffer(self, nome, forma, dtype="f32", categoria="temporario", resolucao="direta", origem=""):
        """Buffer pelo nome: cria ou devolve o existente com o mesmo contrato.

        @param nome: nome único do buffer
        @param forma: forma (elementos > 0 em cada eixo)
        @param dtype: chave de TAMANHO_DTYPE
        @param categoria: temporario, entrada, estado ou peso
        @param resolucao: tradução do endereço
        @param origem: fonte do peso
        @return: Buffer
        @throws ValueError: contrato divergente do existente ou forma/dtype inválido
        """
        if nome in self.nomes:
            existente = self.buffers[self.nomes[nome]]
            if (existente.forma, existente.dtype, existente.categoria, existente.resolucao, existente.origem) != (
                    tuple(forma), dtype, categoria, resolucao, origem):
                raise ValueError(f"Contrato divergente para buffer {nome}.")
            return existente
        if dtype not in TAMANHO_DTYPE or any(n <= 0 for n in forma):
            raise ValueError("Forma/dtype inválido.")
        b = Buffer(len(self.buffers), nome, tuple(forma), dtype, categoria, resolucao, origem)
        self.nomes[nome] = b.id
        self.buffers.append(b)
        self.historico[b.id] = Intervalos()
        self.escritas[b.id] = Intervalos()
        return b

    def tarefa(self, nome, opcode, acessos=(), dependencias=(), **atributos):
        """Acrescenta uma tarefa com as dependências inferidas pelas faixas.

        @param nome: nome da tarefa
        @param opcode: Opcode
        @param acessos: Acessos da tarefa
        @param dependencias: dependências explícitas além das inferidas
        @param atributos: demais campos de Tarefa (camada, inicio, quantidade, parametros, flops...)
        @return: Tarefa criada
        @llmdoc Leitura depende dos escritores sobrepostos (RAW); gravação, de todo acesso sobreposto (WAR/WAW).
            Entradas e pesos não entram no histórico.
        """
        acessos = tuple(acessos)
        deps = set(dependencias)
        buffers, historico, escritas = self.buffers, self.historico, self.escritas
        mutaveis = []
        for a in acessos:
            if buffers[a.buffer].categoria in ("peso", "entrada"):
                continue
            grava = int(a.modo) & _GRAVAR
            inicio = a.inicio
            fim = inicio + a.quantidade
            mutaveis.append((a, grava, inicio, fim))
            # Uma leitura só conflita com escritores anteriores (RAW). Escritas
            # continuam consultando TODO o histórico para conservar WAR/WAW.
            if grava:
                deps.update(anterior for anterior, _ in historico[a.buffer].sobrepostos(inicio, fim))
            else:  # o índice de escritas só tem escritores: (a.modo | acesso.modo) & GRAVAR sempre vale
                deps.update(anterior for anterior, _ in escritas[a.buffer].sobrepostos(inicio, fim))
        t = Tarefa(len(self.tarefas), nome, opcode, dependencias=tuple(sorted(deps)), acessos=acessos, **atributos)
        self.tarefas.append(t)
        for a, grava, inicio, fim in mutaveis:
            valor = (t.id, a)
            historico[a.buffer].adicionar(inicio, fim, valor)
            if grava:
                escritas[a.buffer].adicionar(inicio, fim, valor)
        return t


def ler(b, inicio=0, quantidade=None, transferidos=None):
    """Acesso de leitura.

    @param b: Buffer
    @param inicio: início em elementos
    @param quantidade: elementos (None = até o fim do buffer)
    @param transferidos: volume real (None = a quantidade)
    @return: Acesso LER
    """
    return Acesso(b.id, Modo.LER, inicio, b.elementos-inicio if quantidade is None else quantidade, transferidos)


def gravar(b, inicio=0, quantidade=None):
    """Acesso de gravação.

    @param b: Buffer
    @param inicio: início em elementos
    @param quantidade: elementos (None = até o fim do buffer)
    @return: Acesso GRAVAR
    """
    return Acesso(b.id, Modo.GRAVAR, inicio, b.elementos-inicio if quantidade is None else quantidade)


def atualizar(b, inicio=0, quantidade=None):
    """Acesso de leitura e gravação (estado versionado).

    @param b: Buffer
    @param inicio: início em elementos
    @param quantidade: elementos (None = até o fim do buffer)
    @return: Acesso LER_GRAVAR
    """
    return Acesso(b.id, Modo.LER_GRAVAR, inicio, b.elementos-inicio if quantidade is None else quantidade)
