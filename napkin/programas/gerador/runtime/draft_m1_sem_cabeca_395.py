"""Variante draft M1 completa até HC final, com cabeça externa explícita.

Responsabilidades:
- reutilizar o gerador draft-passo-m1 de referência sem mudar as primitivas;
- retirar exclusivamente as tarefas da cabeça completa e seu argmax;
- expor mistura BF16, resíduo HC F32 e saída I32 para a cabeça podada HIP.

@package napkin.programas.gerador.runtime
@llmdoc Só descritores e exportação MKG1/TSV, sem execução ou estimativa de GPU.
    A referência draft completa e a cabeça target permanecem intocadas. Não
    aplica RMS extra: a saída BF16 do mixer HC é a entrada direta da cabeça.
"""
from dataclasses import replace
from pathlib import Path

MISTURA_DRAFT = 'draft::d1::mtp.hyper_connection_mixer.mix.saida'
RESIDUO_DRAFT = 'draft::d1::mtp.hyper_connection_mixer.hyper_input'
SAIDA_DRAFT = 'draft::d1::mtp.greedy'


def recortar_cabeca_draft_m1(grafo):
    """Remove somente o sufixo de cabeça/argmax do draft M1 completo.

    @param grafo: grafo draft-passo-m1 emitido pelo gerador de referência
    @return: Grafo compacto pré-cabeça, com saída externa I32 reservada
    @throws ValueError: forma errada, cabeça ausente ou dependência/grupo cortado
    @llmdoc Todos os descritores anteriores à cabeça são copiados literalmente,
        mudando apenas ids compactados. A saída greedy é preservada sem writer
        interno: o executor HIP deve publicar o ID original após a cabeça externa
        antes de qualquer leitor/retorno de proposta. Os cinco estados completos
        (quatro caches QSA e trabalho MoE) não são removidos ou reinicializados.
    """
    from grafo.descritores import Grafo, Opcode, Tarefa
    from grafo.validacao import validar
    if (grafo.metadados.get('programa') != 'draft-passo-m1' or
            grafo.metadados.get('alvo') != 'gfx1151'):
        raise ValueError('Recorte sem cabeça exige a referência draft-passo-m1/gfx1151')
    por_nome = {buffer.nome: buffer for buffer in grafo.buffers}
    from modelo.dimensoes_modelo import dimensao
    for nome, forma, tipo in ((MISTURA_DRAFT, (1, dimensao('OCULTO')), 'bf16'),
                              (RESIDUO_DRAFT, (1, dimensao('HC_LARGURA')), 'f32'), (SAIDA_DRAFT, (1,), 'i32')):
        if nome not in por_nome or por_nome[nome].forma != forma or por_nome[nome].dtype != tipo:
            raise ValueError('Fronteira explícita pré-cabeça inválida: ' + nome)
    cabeca = {tarefa.id for tarefa in grafo.tarefas
              if tarefa.nome.startswith('draft::d1::mtp.lm_head.')}
    if not cabeca or not any(grafo.tarefas[i].opcode == Opcode.ARGMAX for i in cabeca):
        raise ValueError('Draft M1 sem sufixo completo de cabeça/argmax para recortar')
    tarefas = [tarefa for tarefa in grafo.tarefas if tarefa.id not in cabeca and tarefa.opcode != Opcode.FIM]
    selecionadas = {tarefa.id for tarefa in tarefas}
    if any(dependencia not in selecionadas for tarefa in tarefas for dependencia in tarefa.dependencias):
        raise ValueError('Cabeça removida é ancestral de tarefa que deveria permanecer')
    for grupo in grafo.grupos_cooperativos:
        membros = {item.tarefa for item in grafo.grupos_cooperativos
                   if (item.chave, item.buffer, item.instancia) == (grupo.chave, grupo.buffer, grupo.instancia)}
        if membros & selecionadas and not membros <= selecionadas:
            raise ValueError('Remoção da cabeça cortaria grupo cooperativo')
    usados = {acesso.buffer for tarefa in tarefas for acesso in tarefa.acessos}
    usados.add(por_nome[SAIDA_DRAFT].id)
    if not {por_nome[MISTURA_DRAFT].id, por_nome[RESIDUO_DRAFT].id} <= usados:
        raise ValueError('Recorte perdeu mixer final ou resíduo HC verdadeiro do draft')
    mapa_buffers = {indice: novo for novo, indice in enumerate(sorted(usados))}
    mapa_tarefas = {tarefa.id: novo for novo, tarefa in enumerate(tarefas)}
    buffers = [replace(grafo.buffers[indice], id=mapa_buffers[indice]) for indice in sorted(usados)]
    novas = [replace(tarefa, id=mapa_tarefas[tarefa.id],
                     dependencias=tuple(mapa_tarefas[indice] for indice in tarefa.dependencias),
                     acessos=tuple(replace(acesso, buffer=mapa_buffers[acesso.buffer]) for acesso in tarefa.acessos))
             for tarefa in tarefas]
    novas.append(Tarefa(len(novas), 'fim', Opcode.FIM, dependencias=tuple(range(len(novas)))))
    grupos = tuple(replace(grupo, tarefa=mapa_tarefas[grupo.tarefa], buffer=mapa_buffers[grupo.buffer])
                   for grupo in grafo.grupos_cooperativos if grupo.tarefa in selecionadas)
    resultado = Grafo(buffers, novas,
                      {**grafo.metadados, 'programa': 'draft-m1-sem-cabeca', 'cabeca_externa': True,
                       'mistura_draft': MISTURA_DRAFT, 'residuo_draft': RESIDUO_DRAFT,
                       'saida_externa': SAIDA_DRAFT}, grupos)
    validar(resultado)
    return resultado


def gerar_draft_m1_sem_cabeca():
    """Emite a variante a partir do gerador único do draft M1 completo.

    @return: Grafo da variante com cabeça externa, sem modificar a referência
    @throws ValueError: recorte ou contrato de um owner recusado
    @llmdoc O gerador produz descritores somente. Nenhum peso, estado, hidden
        alvo ou saída de modelo é calculado pela CPU.
    """
    from runtime.programa_estatico_alvo import gerar_grafo
    grafo, _ = gerar_grafo('gfx1151', 'draft-passo-m1', engram_slots=100000000)
    return recortar_cabeca_draft_m1(grafo)


def gravar_draft_m1_sem_cabeca(grafo, destino):
    """Exporta a variante MKG1/TSV para o roteador estático real do Windows.

    @param grafo: variante emitida por gerar_draft_m1_sem_cabeca
    @param destino: prefixo absoluto fora do repositório, sem extensão
    @return: recibo com arquivos, identidade e ABI explícita das três saídas
    @throws ValueError: grafo errado ou destino dentro do repositório
    @llmdoc O host real monta suas listas por nível/rodízio sem custos. Não há
        plano HEFT ou estimativa de duração nesta exportação.
    """
    import hashlib
    from grafo.abi import serializar
    from runtime.programa_estatico_alvo import gravar_manifesto_395, nome_manifesto_395
    destino = Path(destino).resolve()
    raiz = Path(__file__).resolve().parents[1]
    if raiz == destino or raiz in destino.parents or grafo.metadados.get('programa') != 'draft-m1-sem-cabeca':
        raise ValueError('Variante pré-cabeça ou destino fora do repositório inválido')
    destino.parent.mkdir(parents=True, exist_ok=True)
    caminho = destino.with_suffix('.mkg1')
    dados = serializar(grafo)
    caminho.write_bytes(dados)
    fronteiras = []
    for buffer in grafo.buffers:
        if buffer.nome in (MISTURA_DRAFT, RESIDUO_DRAFT, SAIDA_DRAFT):
            fronteiras.append(dict(nome=nome_manifesto_395(buffer.nome, buffer.categoria),
                                   buffer=buffer.id, tipo=buffer.dtype, forma=list(buffer.forma)))
    return dict(mkg1=str(caminho), mkg1_sha256=hashlib.sha256(dados).hexdigest(),
                tarefas=len(grafo.tarefas), cabeca_externa=True, fronteiras=fronteiras,
                **gravar_manifesto_395(grafo, destino.with_suffix('.tsv')))
