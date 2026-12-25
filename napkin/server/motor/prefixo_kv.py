"""Reaproveitamento do KV do prefixo entre requisições da mesma troca (frente KVPREFIXO), lado do servidor.

Responsabilidades:
- Definir a chave do prefixo: a lista exata dos ids do prompt, comparada inteira; o HOST confere a mesma lista pelo
  FNV-1a de 64 bits dos ids em int32 little-endian (`fnv1a64_ids`, igual a modo_serve.h::fnv1a64_ids), que pode
  continuar do hash já conhecido de um prefixo em vez de recalcular desde o início.
- Calcular as guardas de um prompt (a fronteira, último múltiplo de 2048, e a fina, perto do fim) e o plano de linhas do
  prompt a partir da base (`guarda_prefixo`, `guarda_do_prompt`, `fronteira_na_linha`, `plano_prefill_reaproveitado`),
  pela mesma regra do HOST.
- Espelhar no servidor os nós da árvore de prefixos compartilhada entre vagas (`ArvorePrefixoRadix`), de onde o
  condutor tira a base de uma requisição quando outra vaga ou outro turno já calculou o prefixo.

@package napkin.server.motor
@llmdoc Funções puras e um índice sem E/S. O KV mora nos estados GPU da troca aberta e morre com ela, então quem
        encerra a troca esquece os prefixos (`CondutorLote.esquecer_prefixos`). Toda linha de uma requisição de base 0 ou
        múltipla de 2048 começa num múltiplo de 2048, e a partição em segmentos de 2048 sai igual à da mesma requisição
        recalculada.
"""

from __future__ import annotations

from array import array
from dataclasses import dataclass
from itertools import islice
import struct
import sys

from .visao import MarcaImagem, MarcaRequisicao, ids_da_chave

SUBBLOCO_PREFIXO = 2048
CAUDA_MINIMA = 16
_FNV_BASE = 0xCBF29CE484222325
_FNV_PRIMO = 0x100000001B3
_MASCARA_64 = 0xFFFFFFFFFFFFFFFF
_FNV_PRIMO_2 = (_FNV_PRIMO * _FNV_PRIMO) & _MASCARA_64
_FNV_PRIMO_3 = (_FNV_PRIMO_2 * _FNV_PRIMO) & _MASCARA_64
_FNV_PRIMO_4 = (_FNV_PRIMO_3 * _FNV_PRIMO) & _MASCARA_64
_ARRAY_I32_NATIVO_LE = (array("i").itemsize == 4 and sys.byteorder == "little")


def empacotar_ids_i32(ids: list) -> memoryview | None:
    """Empacota uma sequência pura de inteiros int32 em um `memoryview` compacto para comparação zero-copy.

    @param ids sequência de IDs (ou chave de identidade; devolve None se tiver marcas de imagem ou valor fora de int32).
    @return memoryview | None visão de inteiros de 32 bits em C para `memcmp` sem alocação de fatias, ou None.
    @llmdoc Em Python 3, comparar `ids[:pos] == prefixo` aloca e copia até 262k referências de lista; comparar dois
            `memoryview` do tipo `'i'` executa `memcmp` em C sem copiar nenhum elemento.
    """
    if not ids or not _ARRAY_I32_NATIVO_LE or tem_marcas(ids):
        return None
    try:
        return memoryview(array("i", ids))
    except (TypeError, OverflowError):
        return None


def chave_igual_prefixo(alvo: list, prefixo: list, pos: int,
                        alvo_mv: memoryview | None = None,
                        pref_mv: memoryview | None = None) -> bool:
    """Compara `alvo[:pos] == prefixo[:pos]` sem alocar fatias de lista.

    @param alvo chave ou lista de IDs do prompt novo.
    @param prefixo chave ou lista de IDs do prefixo guardado.
    @param pos quantidade de elementos a comparar (0 <= pos).
    @param alvo_mv `memoryview` opcional de `alvo` (de `empacotar_ids_i32`).
    @param pref_mv `memoryview` opcional de `prefixo` (de `empacotar_ids_i32`).
    @return bool True se os `pos` primeiros elementos forem exatamente iguais.
    @llmdoc Rejeita divergências em O(1) checando início, meio e fim antes da varredura completa; quando ambos têm
            `memoryview` int32, usa `memcmp` em C sem cópia; em chaves com imagens, percorre via `islice` sem alocar
            lista intermediária.
    """
    if pos == 0:
        return True
    if len(alvo) < pos or len(prefixo) < pos:
        return False
    if alvo[pos - 1] != prefixo[pos - 1] or alvo[0] != prefixo[0] or alvo[pos >> 1] != prefixo[pos >> 1]:
        return False
    if alvo_mv is not None and pref_mv is not None:
        return alvo_mv[:pos] == pref_mv[:pos]
    return all(a == b for a, b in zip(islice(alvo, pos), islice(prefixo, pos)))


def _fnv1a64_bytes(dados: bytes, anterior: int | None) -> int:
    """FNV-1a de 64 bits de uma sequência de bytes, desde a base ou continuando um hash conhecido.

    @param dados bytes a misturar.
    @param anterior None para começar da base do FNV, ou o hash dos bytes anteriores.
    @return int hash de 64 bits.
    @throws ValueError `anterior` fora de 64 bits sem sinal.
    @llmdoc Laço comum a `fnv1a64_ids` e ao trecho das imagens de `fnv1a64_prefixo`, desenrolado 4 bytes por iteração.
    """
    if anterior is not None and not 0 <= anterior <= _MASCARA_64:
        raise ValueError("previous FNV-1a hash outside 64 bits: %r" % (anterior,))
    h = _FNV_BASE if anterior is None else anterior
    p = _FNV_PRIMO
    m = _MASCARA_64
    n = len(dados)
    fim_4 = n & ~3
    for a, b, c, d in struct.iter_unpack("<BBBB", memoryview(dados)[:fim_4]):
        h = (((((((((h ^ a) * p) & m) ^ b) * p) & m) ^ c) * p) & m ^ d) * p & m
    for byte in dados[fim_4:]:
        h = ((h ^ byte) * p) & m
    return h


def fnv1a64_ids(ids: list[int], anterior: int | None = None) -> int:
    """FNV-1a de 64 bits dos ids, cada um em int32 little-endian, desde o início ou continuando um hash conhecido.

    @param ids ids do prefixo, na ordem (com `anterior`, só os ids que vêm depois dos já hasheados).
    @param anterior None para começar da base do FNV, ou o `fnv1a64_ids` dos ids que precedem `ids`.
    @return int hash de 64 bits dos ids precedentes (se houver) seguidos de `ids`.
    @throws struct.error id fora de int32; ValueError `anterior` fora de 64 bits sem sinal.
    @llmdoc Mesma conta do HOST (modo_serve.h::fnv1a64_ids): o condutor manda o hash na linha `entrar` e o HOST o
            confere contra o do prefixo guardado; a comparação exata dos ids é do condutor e da árvore Radix. O FNV-1a
            não tem passo de finalização: o estado depois de `ids[:p]` é o próprio hash deles, então
            `fnv1a64_ids(ids[p:q], fnv1a64_ids(ids[:p]))` é igual a `fnv1a64_ids(ids[:q])` bit a bit. Para tokens
            positivos (< 2^24, caso de 100% dos vocabulários), colapsa os bytes altos nulos em potências exatas do
            primo (`P^2`, `P^3`, `P^4` mod 2^64) sem alocar `struct.pack` para a lista inteira; inteiros negativos ou
            fora da faixa rápida caem no empacotamento `<i` preservando `struct.error` e identidade bit a bit.
    """
    if anterior is not None and not 0 <= anterior <= _MASCARA_64:
        raise ValueError("previous FNV-1a hash outside 64 bits: %r" % (anterior,))
    h = _FNV_BASE if anterior is None else anterior
    p = _FNV_PRIMO
    p2 = _FNV_PRIMO_2
    p3 = _FNV_PRIMO_3
    p4 = _FNV_PRIMO_4
    m = _MASCARA_64
    for v in ids:
        if type(v) is int:
            if 0 <= v < 65536:
                if v < 256:
                    h = ((h ^ v) * p4) & m
                else:
                    h = ((((h ^ (v & 255)) * p) & m ^ (v >> 8)) * p3) & m
                continue
            if 0 <= v < 16777216:
                h = ((((((h ^ (v & 255)) * p) & m ^ ((v >> 8) & 255)) * p) & m ^ (v >> 16)) * p2) & m
                continue
        a, b, c, d = struct.pack("<i", v)
        h = (((((((((h ^ a) * p) & m) ^ b) * p) & m) ^ c) * p) & m ^ d) * p & m
    return h


def tem_marcas(chave: list) -> bool:
    """Diz se o trecho de chave é de um prompt com imagens.

    @param chave trecho [0, G) de `visao.chave_identidade` (ou de ids puros).
    @return bool verdadeiro quando a posição 0 é `MarcaRequisicao`.
    @llmdoc A marca da requisição fica sempre na posição 0 de um prompt com imagens, então basta olhar ela.
    """
    return bool(chave) and isinstance(chave[0], MarcaRequisicao)


def fnv1a64_prefixo(chave: list, anterior: int | None = None) -> int:
    """`fnv` do prefixo [0, G) no contrato do residente da V3, a partir da chave de identidade.

    @param chave trecho [0, G) de `visao.chave_identidade`, ou de ids puros.
    @param anterior com ids puros, o hash dos ids que precedem a chave (continuação de `fnv1a64_ids`); com imagens,
           tem de ser None.
    @return int hash de 64 bits.
    @throws ValueError `anterior` dado num prompt com imagens, ou marca fora da posição prevista.
    @llmdoc Sem imagem, é o `fnv1a64_ids` de hoje (o texto puro reaproveita como sempre). Com imagem (contrato em
            `/tmp/visao/CONTRATO-RESIDENTE-PREFILL-V3.md`, seção 4): FNV-1a dos IDs [0, G) em int32 little-endian,
            continuado com `FF FF FF FF`, o d da requisição em int64 little-endian e, para cada imagem com
            `inicio < G`, em ordem, `inicio`, `t`, `h`, `w` em uint32 little-endian e o hash em uint64 little-endian.
            O d entra mesmo quando nenhuma imagem cai antes de G, porque o residente o soma a todas as posições.
    """
    if not tem_marcas(chave):
        return fnv1a64_ids(chave, anterior)
    if anterior is not None:
        raise ValueError("fnv of a prefix with images does not continue a previous hash")
    return fnv1a64_prefixo_com_ids(chave, fnv1a64_ids(ids_da_chave(chave)))


def fnv1a64_prefixo_com_ids(chave: list, fnv_ids: int) -> int:
    """`fnv` do prefixo com imagens a partir do hash já calculado dos IDs dele.

    @param chave trecho [0, G) de `visao.chave_identidade` de um prompt com imagens (`tem_marcas`).
    @param fnv_ids `fnv1a64_ids` dos IDs do trecho (`ids_da_chave(chave)`), que pode ter sido continuado de um prefixo
           de IDs já conhecido.
    @return int o mesmo valor de `fnv1a64_prefixo(chave)`.
    @throws ValueError trecho sem marcas.
    @llmdoc Só a cauda do contrato (`FF FF FF FF`, o d e as imagens antes de G) entra aqui: o laço caro, sobre os 4·G
            bytes dos IDs, fica com quem tem o hash dos IDs (o condutor continua o do maior prefixo de IDs que já
            conhece, `CondutorLote._buscar_hash_em_retrato`).
    """
    if not tem_marcas(chave):
        raise ValueError("fnv1a64_prefixo_com_ids requires a prompt span with images")
    imagens = []
    for posicao, valor in enumerate(chave):
        if posicao == 0:
            valor = valor.elemento
        if isinstance(valor, MarcaImagem):
            imagens.append(struct.pack("<IIIIQ", posicao, valor.t, valor.h, valor.w, valor.hash))
    cauda = b"\xff\xff\xff\xff" + struct.pack("<q", chave[0].deslocamento) + b"".join(imagens)
    return _fnv1a64_bytes(cauda, fnv_ids)


def guarda_prefixo(total: int) -> int:
    """Posição em que o HOST guarda o prefixo de um prompt: o último múltiplo de 2048.

    @param total tokens do prompt (>= 0).
    @return int G (0 para prompt abaixo de 2048, que não guarda nada).
    @throws ValueError total negativo.
    @llmdoc Ids acima de G (cauda e resposta) não entram no prefixo guardado: a cauda e o decode escrevem o KV por
            outras alturas de M (verify M4), e a partição só é a mesma da troca nova até G.
    """
    if total < 0:
        raise ValueError("prefix guard requires a non-negative total")
    return total // SUBBLOCO_PREFIXO * SUBBLOCO_PREFIXO


MAX_GUARDAS_PREFIXO_REQUISICAO = 4
"""Teto de snapshots Radix/vaga salvos por requisição (preserva 2048/4096/6144/8192 em <= 8k sem saturar o pool LRU)."""


def deve_guardar_fronteira_prefixo(posicao: int, base: int, guarda: int) -> bool:
    """Indica se a fronteira `posicao` deve publicar snapshot de prefixo local e Radix (paridade exata com o HOST C++).

    @param posicao total de tokens consumidos na vaga após a linha `bloco` atual.
    @param base posição base reaproveitada na admissão (múltiplo de 2048, `>= 0`).
    @param guarda guarda final `G` da requisição (`guarda_prefixo(total)`).
    @return bool True em `posicao == guarda` e em até 3 fronteiras intermediárias espaçadas por
            `ceil(((guarda - base) // 2048) / 4) * 2048`.
    @llmdoc Em prompts `<= 8k` (`guarda - base <= 8192`), o passo é `2048` (guarda em `2048, 4096, 6144, 8192`). Em
            prompts longos (`131k..262k`), limita o total de guardas a no máximo 4 por requisição, evitando `O(N)`
            cópias D2D e impedindo que uma única requisição despeje todos os 6 slots LRU da `ArvorePrefixoRadixHIP`.
    """
    if posicao <= base or posicao > guarda or (posicao % SUBBLOCO_PREFIXO) != 0:
        return False
    if posicao == guarda:
        return True
    blocos_2k = (guarda - base) // SUBBLOCO_PREFIXO
    passo_blocos = max(1, (blocos_2k + MAX_GUARDAS_PREFIXO_REQUISICAO - 1) // MAX_GUARDAS_PREFIXO_REQUISICAO)
    passo_tokens = passo_blocos * SUBBLOCO_PREFIXO
    return ((posicao - base) % passo_tokens) == 0


def ultima_fronteira_prefixo(inicio: int, fim: int, base: int, guarda: int) -> int:
    """Última fronteira de prefixo dentro de uma linha `bloco` que não é cortada na guarda (paridade com o HOST C++).

    @param inicio tokens consumidos na vaga antes da linha.
    @param fim tokens consumidos na vaga depois da linha.
    @param base posição base reaproveitada na admissão (múltiplo de 2048, `>= 0`).
    @param guarda guarda final `G` da requisição (`guarda_prefixo(total)`).
    @return int maior posição em `(inicio, fim]` que `deve_guardar_fronteira_prefixo` aceita, ou 0.
    """
    posicao = min(fim, guarda) // SUBBLOCO_PREFIXO * SUBBLOCO_PREFIXO
    while posicao > inicio:
        if deve_guardar_fronteira_prefixo(posicao, base, guarda):
            return posicao
        posicao -= SUBBLOCO_PREFIXO
    return 0


PAGINA_PREFIXO = 16
"""A guarda fina dos Qwen termina no fim de uma página da atenção (a mesma constante do HOST)."""

SUBBLOCO_MINIMO = 65
"""Menor sub-bloco do prefill dos Qwen ao lado da guarda fina (a mesma constante do HOST)."""

LINHA_COM_GUARDA = 2 * SUBBLOCO_MINIMO + PAGINA_PREFIXO - 1
"""Menor linha final dos Qwen que sempre tem a guarda fina (a mesma constante do HOST)."""


def guarda_do_prompt(total: int, base: int) -> int:
    """Última posição em que o HOST dos Qwen guarda o prefixo de um prompt (mesma conta de `PlanoTextoLote` do HOST).

    @param total tokens do prompt.
    @param base prefixo reaproveitado (0 sem ele).
    @return int guarda fina, a SUBBLOCO_MINIMO tokens ou mais do fim; sem lugar para ela, `guarda_prefixo(total)` com base
            múltipla de 2048, ou 0 com as outras (o prefixo da base continua valendo).
    @llmdoc A volta da conversa repete o prompt menos os tokens que abrem a resposta, então recomeça da guarda fina.
    """
    cheio = guarda_prefixo(total)
    fina = max(0, total - SUBBLOCO_MINIMO) // PAGINA_PREFIXO * PAGINA_PREFIXO
    if fina >= (base if base % SUBBLOCO_PREFIXO else cheio) + SUBBLOCO_MINIMO:
        return fina
    return 0 if base % SUBBLOCO_PREFIXO else cheio


def fronteira_na_linha(consumidos: int, fim: int, total: int, base: int) -> int:
    """Última fronteira de 2048 do prompt, quando a linha dos Qwen passa por ela e pela guarda fina (a conta do HOST).

    @param consumidos tokens do prompt antes da linha.
    @param fim tokens do prompt depois da linha.
    @param total tokens do prompt.
    @param base prefixo reaproveitado.
    @return int posição da fronteira, ou 0 quando a linha não guarda os dois prefixos.
    @llmdoc O HOST guarda a fronteira só na árvore: o banco da vaga fica com a guarda fina.
    """
    cheio = guarda_prefixo(total)
    if base % SUBBLOCO_PREFIXO or fim != total or not consumidos < cheio:
        return 0
    return cheio if cheio < guarda_do_prompt(total, base) < total else 0


def guardas_no_bloco(total: int) -> tuple[int, int]:
    """Posições em que o HOST guarda o prefixo de um prompt quando ele não corta o bloco (Mistral 5).

    @param total tokens do prompt (>= 0).
    @return tuple[int, int] (grossa, fina): a fina fica CAUDA_MINIMA tokens antes do fim, e a grossa, no último múltiplo de
            2048 até ela. Zero quando não há guarda: prompt com menos do dobro de CAUDA_MINIMA não guarda nada.
    @throws ValueError total negativo.
    @llmdoc A volta da conversa repete o prompt anterior menos os poucos tokens que abrem a resposta, então continua da
            guarda fina e só calcula a resposta e a mensagem nova. A grossa serve ao pedido que divide só o começo do prompt.
    """
    fina = total - CAUDA_MINIMA if total >= 2 * CAUDA_MINIMA else 0
    return guarda_prefixo(fina), fina


def plano_prefill_reaproveitado(total: int, base: int, capacidade: int,
                                guarda_no_bloco: bool = False) -> list[tuple[int, int]]:
    """Linhas `bloco` (posição, tokens) e passos M1 do prompt a partir da base.

    @param total tokens do prompt.
    @param base 0, um múltiplo de 2048 até G do prompt ou uma guarda fina (múltiplo de PAGINA_PREFIXO que deixe ao menos
           SUBBLOCO_MINIMO tokens); com `guarda_no_bloco`, qualquer posição que deixe ao menos CAUDA_MINIMA tokens.
    @param capacidade maior linha do executor (prefill_pedaco_M8B, ou o prefixo inteiro sem pedaços).
    @param guarda_no_bloco verdadeiro no Mistral 5: as linhas vão cheias até o fim do prompt em qualquer base, sem passos
           M1 na cauda; a penúltima cede tokens para a última ter ao menos CAUDA_MINIMA.
    @return list de (posição, tokens); tokens = 1 é um `passo` (cauda abaixo de 16).
    @throws ValueError base fora do contrato ou capacidade abaixo de 2048.
    @llmdoc Mesma regra do HOST. Com base múltipla de 2048 e G o último múltiplo de 2048 do prompt: a cauda depois de G
            com LINHA_COM_GUARDA tokens ou mais vai na mesma linha dos blocos cheios que couberem; a menor vai numa linha
            só dela, ou em passos M1 abaixo de 16. Da guarda fina em diante as linhas vão cheias, e a penúltima cede 2048
            tokens quando a última ficaria sem lugar para a guarda.
    """
    guarda = guarda_prefixo(total)
    if guarda_no_bloco:
        base_valida = base == 0 or 0 < base <= total - CAUDA_MINIMA
    elif base % SUBBLOCO_PREFIXO:
        base_valida = 0 < base <= total - SUBBLOCO_MINIMO and not base % PAGINA_PREFIXO and capacidade >= 2 * SUBBLOCO_PREFIXO
    else:
        base_valida = 0 <= base <= guarda
    if not base_valida or total <= base or capacidade < SUBBLOCO_PREFIXO:
        raise ValueError("reused prefix plan outside the contract: total=%r base=%r capacidade=%r" % (
            total, base, capacidade))
    if guarda_no_bloco:
        plano, p = [], base
        while p < total:
            n = min(capacidade, total - p)
            sobra = total - p - n
            n -= CAUDA_MINIMA - sobra if 0 < sobra < CAUDA_MINIMA else 0
            plano.append((p, n))
            p += n
        return plano
    if base % SUBBLOCO_PREFIXO:
        plano, p = [], base
        while p < total:
            sobra = total - p - capacidade
            n = total - p if sobra <= 0 else capacidade if sobra >= LINHA_COM_GUARDA else capacidade - SUBBLOCO_PREFIXO
            plano.append((p, n))
            p += n
        return plano
    cauda = total - guarda
    prefixo = guarda + (cauda if cauda >= CAUDA_MINIMA else 0)
    plano, consumidos = [], base
    while consumidos < prefixo:
        fim = guarda if consumidos < guarda and cauda < LINHA_COM_GUARDA else prefixo
        n = min(capacidade, fim - consumidos)
        plano.append((consumidos, n))
        consumidos += n
    plano.extend((p, 1) for p in range(consumidos, total))
    return plano


@dataclass
class _NoEspelho:
    """Um nó do espelho, com os mesmos campos que decidem o despejo no HOST.

    @llmdoc `ids` é a chave de identidade [0, pos); `pai` é a chave (pos, fnv) do ancestral mais profundo na guarda, ou
            None; `fixacoes` conta os `entrar` aceitos que ainda vão restaurar o nó; `colidida` marca a chave que o HOST
            recusa, porque apareceu com outros ids ou porque ele já a recusou com o nó fixado.
    """

    ids: list[int]
    ids_mv: memoryview | None
    pai: tuple[int, int] | None
    uso: int
    filhos: int = 0
    fixacoes: int = 0
    colidida: bool = False


class ArvorePrefixoRadix:
    """Espelho, no servidor, da árvore de prefixos que o HOST compartilha entre vagas (`ArvorePrefixoRadixHIP`).

    @llmdoc Tem os lugares que o HOST alocou e repete a regra de despejo dele (`guardar`, `restaurar` e
            `despejar_folha_lru` em `host_win/radix_prefixo_hip.h`): sai a folha usada há mais tempo que não esteja
            fixada nem seja ancestral do nó novo. O condutor chama cada operação na ordem em que o HOST a executa. Só o
            despejo por falta de páginas no pool KV não é visto daqui: nesse caso o `entrar` volta recusado e
            `esquecer_chave` acerta o espelho.
    """

    def __init__(self, lugares: int) -> None:
        """Inicia a árvore vazia.

        @param lugares nós que o HOST consegue guardar (`radix_lugares` da linha de prontidão); 0 não guarda nada.
        @return None
        @throws ValueError se lugares < 0.
        @llmdoc Sem E/S; protegido pela condição do condutor em lote.
        """
        if lugares < 0:
            raise ValueError("lugares of ArvorePrefixoRadix must not be negative")
        self._lugares = lugares
        self._nos: dict[tuple[int, int], _NoEspelho] = {}
        self._relogio = 0

    @property
    def quantidade_nos(self) -> int:
        """Quantidade atual de nós de prefixo ativos na árvore.

        @return int número de nós.
        @llmdoc Informativo para telemetria `/estado`.
        """
        return len(self._nos)

    def _usar(self, no: _NoEspelho) -> None:
        """Marca o nó como o usado mais recentemente.

        @param no nó do espelho.
        @return None
        """
        self._relogio += 1
        no.uso = self._relogio

    def _cadeia(self, chave: tuple[int, int] | None) -> list[tuple[int, int]]:
        """Chaves da raiz até um nó.

        @param chave nó de partida, ou None.
        @return list[tuple[int, int]] ancestrais em ordem de posição, com o próprio nó no fim; vazia com None.
        """
        cadeia = []
        while chave is not None:
            cadeia.append(chave)
            chave = self._nos[chave].pai
        return cadeia[::-1]

    def registrar(self, ids: list[int], guarda: int, fnv: int) -> None:
        """Registra o prefixo [0, guarda) que o HOST acabou de guardar.

        @param ids chave de identidade completa [0, guarda).
        @param guarda posição múltipla de PAGINA_PREFIXO.
        @param fnv `fnv1a64_prefixo` da chave.
        @return None
        @throws ValueError se guarda inválido ou tamanho divergente, numa árvore com lugares.
        @llmdoc Mesmos desfechos do `guardar` do HOST: nó já existente só renova o uso; chave igual com outros ids fica
                marcada como colidida e o nó antigo continua no lugar; sem lugar e sem folha despejável, nada é guardado.
                Sem árvore (0 lugares), nada é conferido: a guarda fina do Mistral 5 é só da vaga e não cai em múltiplo
                de PAGINA_PREFIXO.
        """
        if not self._lugares:
            return
        if guarda <= 0 or guarda % PAGINA_PREFIXO or len(ids) != guarda:
            raise ValueError("radix record outside the contract")
        chave, copia = (guarda, fnv), list(ids)
        copia_mv = empacotar_ids_i32(copia)
        existente = self._nos.get(chave)
        if existente is not None:
            if chave_igual_prefixo(existente.ids, copia, guarda, existente.ids_mv, copia_mv):
                self._usar(existente)
            else:
                existente.colidida = True
            return
        pai = max((c for c, no in self._nos.items()
                   if c[0] < guarda and chave_igual_prefixo(copia, no.ids, c[0], copia_mv, no.ids_mv)), default=None)
        protegidos = self._cadeia(pai)
        while len(self._nos) >= self._lugares:
            folhas = [(no.uso, c) for c, no in self._nos.items()
                      if not no.filhos and not no.fixacoes and c not in protegidos]
            if not folhas:
                return
            self._remover(min(folhas)[1])
        novo = _NoEspelho(copia, copia_mv, pai, 0)
        self._usar(novo)
        self._nos[chave] = novo
        if pai is not None:
            self._nos[pai].filhos += 1

    def _remover(self, chave: tuple[int, int]) -> None:
        """Tira uma folha da árvore.

        @param chave nó sem filhos.
        @return None
        """
        no = self._nos.pop(chave)
        if no.pai is not None:
            self._nos[no.pai].filhos -= 1

    def retrato_nos(self) -> list[tuple[int, int, list[int], memoryview | None]]:
        """Cópia rasa dos nós que podem ser oferecidos, para consulta fora de trava.

        @return list[tuple[int, int, list[int], memoryview | None]] tuplas `(pos, fnv, prefixo_ids, prefixo_mv)`.
        @llmdoc Os ids de um nó nunca mudam depois de `registrar`, então a comparação roda fora de
                `CondutorLote._condicao`. O nó colidido fica de fora, porque o HOST recusa a chave dele.
        """
        return [(pos, fnv, no.ids, no.ids_mv) for (pos, fnv), no in self._nos.items() if not no.colidida]

    def tem(self, pos: int, fnv: int) -> bool:
        """Diz se o nó existe e o HOST o aceitaria num `entrar`.

        @param pos posição G do nó.
        @param fnv hash FNV-1a do nó.
        @return bool
        """
        no = self._nos.get((pos, fnv))
        return no is not None and not no.colidida

    def fixar(self, pos: int, fnv: int) -> None:
        """Protege do despejo o nó de um `entrar` que o HOST aceitou pela árvore.

        @param pos posição G do nó.
        @param fnv hash FNV-1a do nó.
        @return None
        @throws KeyError nó ausente (o HOST aceitou um nó que o espelho não tem: as duas árvores divergiram).
        """
        self._nos[(pos, fnv)].fixacoes += 1

    def soltar(self, pos: int, fnv: int) -> None:
        """Desfaz uma fixação.

        @param pos posição G do nó.
        @param fnv hash FNV-1a do nó.
        @return None
        @throws KeyError nó ausente.
        """
        self._nos[(pos, fnv)].fixacoes -= 1

    def restaurar(self, pos: int, fnv: int) -> None:
        """Registra que o HOST restaurou o nó numa vaga, na primeira linha do prompt.

        @param pos posição G do nó.
        @param fnv hash FNV-1a do nó.
        @return None
        @throws KeyError nó ausente.
        @llmdoc Renova o uso da raiz até o nó, na ordem do `restaurar` do HOST.
        """
        for chave in self._cadeia((pos, fnv)):
            self._usar(self._nos[chave])

    def esquecer_chave(self, pos: int, fnv: int) -> None:
        """Remove o nó que o HOST recusou, com os descendentes que ninguém fixou.

        @param pos posição G.
        @param fnv hash FNV-1a.
        @return None
        @llmdoc O HOST só despeja folhas, então os descendentes saíram com o nó. A exceção é o descendente que ele guardou de
                novo, sem o pai: se uma vaga o fixou, ele existe no HOST, e aqui fica sem pai até ser restaurado. O próprio nó
                fixado também fica, marcado como colidido, para não ser oferecido de novo. Sem o nó, nada muda.
        """
        chave = (pos, fnv)
        no = self._nos.get(chave)
        if no is None:
            return
        if no.fixacoes:
            no.colidida = True
            return
        for filho in [c for c, n in self._nos.items() if n.pai == chave]:
            if self._nos[filho].fixacoes:
                self._nos[filho].pai = None
            else:
                self.esquecer_chave(*filho)
        self._remover(chave)

    def limpar(self) -> None:
        """Esquece todos os nós (fim de troca ou falha).

        @return None
        @llmdoc Os bancos GPU morrem junto com a troca.
        """
        self._nos.clear()
