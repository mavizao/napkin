"""Reaproveitamento do KV do prefixo entre requisições da mesma troca (frente KVPREFIXO), lado do servidor.

Responsabilidades:
- Definir a chave do prefixo: a lista exata dos ids do prompt, comparada inteira; o HOST confere a mesma lista pelo
  FNV-1a de 64 bits dos ids em int32 little-endian (`fnv1a64_ids`, igual a modo_serve.h::fnv1a64_ids), que pode
  continuar do hash já conhecido de um prefixo em vez de recalcular desde o início.
- Calcular a guarda G de um prompt (último múltiplo de 2048) e o plano de linhas do prompt a partir da base, com a
  linha que cruzaria G cortada nela (`guarda_prefixo`, `plano_prefill_reaproveitado`), pela mesma regra do HOST
  (rodar_serve_texto, mk395_host.cpp da árvore FRENTE-KVPREFIXO).
- Guardar, por troca aberta, o prefixo vigente que o HOST guardou e decidir a base de cada requisição nova
  (`CachePrefixoSessao`): a guarda vigente quando os ids guardados são prefixo exato do prompt novo e sobra ao menos
  um bloco de 2048 depois dela (lote textual) ou ao menos um token (sessão aberta), senão 0 (recalcular desde o
  início, o que descarta o prefixo no HOST); e o hash desse prefixo, que vai no cabeçalho (`fnv_prefixo`).
- Montar a linha `retomar <base> <fnv hexadecimal>` que abre a requisição a partir do prefixo guardado (lote
  textual); na sessão aberta o real.py manda a base e o `fnv1a64_ids` no cabeçalho `requisicao` (JUNCAO-KV-SESSAO).

@package napkin.server.motor
@llmdoc Funções puras e um objeto de estado sem E/S. O KV mora nos estados GPU da troca aberta (sessão) e num banco
        reservado pelo HOST antes do Engram; morre com a troca, então o cache é invalidado em todo fim de troca,
        erro, recusa ou interrupção. Bits: com o reaproveitamento ligado, toda requisição (inclusive a de base 0)
        corta uma linha em G, e a partição em sub-blocos de 2048 sai igual à da mesma requisição recalculada numa
        troca nova com prefill_prefixo_reaproveitado=0; a prova de bits está em
        execucoes/PORTE-395/FRENTE-KVPREFIXO-20261125.
"""

from __future__ import annotations

from array import array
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
    @llmdoc Mesma conta do HOST (modo_serve.h::fnv1a64_ids): o cliente manda o hash na linha `retomar` e o HOST o
            confere contra o do prefixo guardado; a comparação exata dos ids fica no `CachePrefixoSessao`. O FNV-1a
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
            conhece, `CondutorLote._hash_ids_conhecido`).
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


def plano_prefill_reaproveitado(total: int, base: int, capacidade: int,
                                guarda_no_bloco: bool = False) -> list[tuple[int, int]]:
    """Linhas `bloco` (posição, tokens) e passos M1 do prompt a partir da base, com a linha cortada na guarda.

    @param total tokens do prompt.
    @param base 0 ou a guarda vigente (múltiplo de 2048, no máximo G do prompt).
    @param capacidade maior linha do executor (prefill_pedaco_M8B, ou o prefixo inteiro sem pedaços).
    @param guarda_no_bloco verdadeiro quando o HOST guarda o prefixo no meio do bloco (Mistral 5): as linhas vão cheias
           até o fim do prompt, sem corte na guarda nem passos M1 na cauda.
    @return list de (posição, tokens); tokens = 1 é um `passo` (cauda abaixo de 16).
    @throws ValueError base fora do contrato ou capacidade abaixo de 2048.
    @llmdoc Mesma regra do HOST: até G, linhas de min(capacidade, G − consumidos); depois de G, linhas de
            min(capacidade, prefixo − consumidos), com o prefixo = G mais a cauda de 16 ou mais; cauda menor vai em
            passos M1. Para prompt de até 2048 tokens o plano é o da rota 2048 (uma linha ou passos).
    """
    guarda = guarda_prefixo(total)
    if base < 0 or base % SUBBLOCO_PREFIXO or base > guarda or total <= base or capacidade < SUBBLOCO_PREFIXO:
        raise ValueError("reused prefix plan outside the contract: total=%r base=%r capacidade=%r" % (
            total, base, capacidade))
    if guarda_no_bloco:
        return [(p, min(capacidade, total - p)) for p in range(base, total, capacidade)]
    cauda = total - guarda
    prefixo = guarda + (cauda if cauda >= CAUDA_MINIMA else 0)
    plano, consumidos = [], base
    while consumidos < prefixo:
        fim = guarda if consumidos < guarda else prefixo
        n = min(capacidade, fim - consumidos)
        plano.append((consumidos, n))
        consumidos += n
    plano.extend((p, 1) for p in range(consumidos, total))
    return plano


def linha_retomar(base: int, ids: list[int]) -> str:
    """Linha do protocolo que abre a requisição a partir do prefixo guardado.

    @param base guarda vigente (> 0).
    @param ids ids do prompt novo (os primeiros `base` são o prefixo guardado).
    @return str `retomar <base> <fnv de 16 dígitos hexadecimais>` (sem quebra de linha).
    @throws ValueError base nula ou maior que o prompt.
    @llmdoc O HOST responde `retomado <base>`; posição ou hash diferentes do guardado derrubam a troca (não há recusa
            limpa depois da primeira linha), por isso o cliente só manda a linha com o cache conferido.
    """
    if base <= 0 or base > len(ids):
        raise ValueError("resume requires a positive base inside the prompt")
    return "retomar %d %016x" % (base, fnv1a64_ids(ids[:base]))


class CachePrefixoSessao:
    """Prefixo guardado pelo HOST na troca aberta e a regra da base da próxima requisição.

    @llmdoc Um por MotorReal. `consultar` decide a base sem mudar nada; `registrar` anota o prefixo que o HOST acabou
            de guardar (depois da resposta à linha que termina em G); `invalidar` esquece tudo (fim da troca, erro,
            recusa, interrupção ou requisição de base 0, que o HOST trata como recálculo). Contadores só informativos.
    """

    def __init__(self) -> None:
        """Começa sem prefixo.

        @return None
        @llmdoc ids vazio = nenhum prefixo válido. `_fnv` é o `fnv1a64_ids` dos `_fnv_ate` primeiros ids guardados
                (None com `_fnv_ate` 0), completado sob demanda por `fnv_prefixo`.
        """
        self._ids: list[int] = []
        self._fnv: int | None = None
        self._fnv_ate = 0
        self.reaproveitamentos = 0
        self.tokens_reaproveitados = 0
        self.invalidacoes = 0
        self.ultimo_motivo_invalidacao: str | None = None

    @property
    def posicao(self) -> int:
        """Posição do prefixo guardado.

        @return int G vigente, ou 0 sem prefixo.
        @llmdoc Igual a len(ids guardados).
        """
        return len(self._ids)

    def consultar(self, ids: list[int], sobra_minima: int = SUBBLOCO_PREFIXO) -> int:
        """Base da próxima requisição para o prompt dado.

        @param ids prompt novo, completo.
        @param sobra_minima tokens exigidos entre a guarda vigente e a guarda do prompt novo: 2048 no lote textual
               (padrão), 0 na sessão aberta (JUNCAO-KV-SESSAO).
        @return int a guarda vigente, quando os ids guardados são prefixo exato de `ids`, o prompt novo tem ao menos
                um token depois dela e a sobra até a guarda dele é de pelo menos `sobra_minima`; senão 0.
        @throws ValueError sobra_minima negativa.
        @llmdoc No lote textual a sobra de um bloco é exigência do plano NPU (cada requisição do lote com NPU cobre ao
                menos um bloco de base a G). Na sessão aberta o plug abre a requisição com zero blocos NPU quando a
                guarda nova é a própria base, então o turno curto de uma conversa (menos de 2048 tokens novos) também
                reaproveita; o prefixo guardado continua o mesmo nesse caso. Comparação exata, sem hash: colisão não é
                possível aqui.
        """
        if sobra_minima < 0:
            raise ValueError("minimum prefix remainder requires a non-negative value")
        g = self.posicao
        if (not g or len(ids) <= g or guarda_prefixo(len(ids)) - g < sobra_minima or ids[:g] != self._ids):
            return 0
        return g

    def registrar(self, ids: list[int], posicao: int) -> None:
        """Anota o prefixo que o HOST guardou.

        @param ids prompt da requisição em curso. @param posicao G desta requisição (o HOST escreveu
               `prefixo_KV guardado posicao=G`).
        @return None
        @throws ValueError posição diferente da guarda do prompt.
        @llmdoc Chamado logo depois da resposta à linha que termina em G, no meio do prefill: aqui não se calcula
                hash nenhum (só a comparação dos ids, em C). Quando o prefixo vigente é prefixo exato do novo (a
                requisição reaproveitou a base), o hash parcial guardado continua valendo para os primeiros ids;
                senão é descartado. O restante entra no `fnv_prefixo` da requisição seguinte, fora do prefill.
        """
        if posicao != guarda_prefixo(len(ids)) or not posicao:
            raise ValueError("prefix record outside the prompt guard")
        novos = list(ids[:posicao])
        vigente = len(self._ids)
        if not (vigente <= posicao and novos[:vigente] == self._ids):
            self._fnv, self._fnv_ate = None, 0
        self._ids = novos

    def fnv_prefixo(self, base: int) -> int:
        """Hash do prefixo guardado, que vai no cabeçalho da requisição que o reaproveita.

        @param base base devolvida por `consultar` (positiva).
        @return int `fnv1a64_ids` dos ids guardados, igual ao dos `base` primeiros ids do prompt que os reaproveita.
        @throws ValueError base diferente da posição guardada ou sem prefixo guardado.
        @llmdoc Continua o hash parcial (`_fnv` cobre os `_fnv_ate` primeiros ids guardados) só pelos ids que
                faltam e o guarda completo: numa conversa cada id entra no laço uma vez, em vez da base inteira a
                cada turno. Bits iguais ao cálculo completo pela continuação do `fnv1a64_ids`.
        """
        if not base or base != self.posicao:
            raise ValueError("hash requested for base %r outside the stored prefix (position %r)" % (base, self.posicao))
        if self._fnv_ate != base:
            self._fnv = fnv1a64_ids(self._ids[self._fnv_ate:], self._fnv)
            self._fnv_ate = base
        return self._fnv

    def contar_reaproveitamento(self, base: int) -> None:
        """Soma um reaproveitamento aceito pelo HOST (resposta `retomado <base>`).

        @param base tokens que não foram recalculados.
        @return None
        @llmdoc Só contadores do estado.
        """
        self.reaproveitamentos += 1
        self.tokens_reaproveitados += base

    def invalidar(self, motivo: str) -> None:
        """Esquece o prefixo.

        @param motivo texto curto para o estado (fim_troca, erro, recusa, interrupcao, base_zero).
        @return None
        @llmdoc Sem prefixo, a requisição seguinte começa em 0.
        """
        if self._ids:
            self.invalidacoes += 1
        self._ids, self._fnv, self._fnv_ate = [], None, 0
        self.ultimo_motivo_invalidacao = motivo

    def estado(self, disponivel: bool, motivo: str | None) -> dict:
        """Bloco `cache_prefixo` do estado do motor.

        @param disponivel o modo da troca permite reaproveitar. @param motivo explicação quando não permite.
        @return dict com disponivel, motivo, posição guardada e contadores.
        @llmdoc Formato lido pelo painel e pelo chat (`cache_prefixo.disponivel`).
        """
        return {"available": disponivel, "reason": motivo, "saved_position": self.posicao,
                "reuses": self.reaproveitamentos, "reused_tokens": self.tokens_reaproveitados,
                "invalidations": self.invalidacoes, "last_invalidation_reason": self.ultimo_motivo_invalidacao}


class ArvorePrefixoRadix:
    """Índice em árvore Radix de prefixos (múltiplos de 2048) compartilhados entre vagas e turnos (Frente F).

    @llmdoc Espelha no servidor os nós mantidos por `ArvorePrefixoRadixHIP` no HOST: comparação exata dos IDs
            sem colisão de hash, com despejo LRU conservador para ficar alinhado ao orçamento do HOST.
    """

    def __init__(self, max_nos: int = 8) -> None:
        """Inicia a árvore vazia.

        @param max_nos limite conservador de nós simultâneos (alinhado ao orçamento de 2 GiB do HOST).
        @return None
        @throws ValueError se max_nos < 1.
        @llmdoc Sem E/S; protegido pela condição do condutor em lote.
        """
        if max_nos < 1:
            raise ValueError("max_nos of ArvorePrefixoRadix must be positive")
        self._max_nos = max_nos
        self._nos: dict[tuple[int, int], tuple[list[int], memoryview | None, int]] = {}
        self._relogio = 0

    @property
    def quantidade_nos(self) -> int:
        """Quantidade atual de nós de prefixo ativos na árvore.

        @return int número de nós.
        @llmdoc Informativo para telemetria `/estado`.
        """
        return len(self._nos)

    def registrar(self, ids: list[int], guarda: int, fnv: int) -> None:
        """Registra o prefixo [0, guarda) recém-guardado por qualquer vaga na árvore compartilhada.

        @param ids ids completos [0, guarda).
        @param guarda posição múltipla de 2048.
        @param fnv fnv1a64_ids(ids).
        @return None
        @throws ValueError se guarda inválido ou tamanho divergente.
        @llmdoc Atualiza relógio LRU; despeja o nó mais antigo quando excede `max_nos`. Guarda também o `memoryview`
                int32 (quando texto puro) para comparação zero-copy em C. Chave já registrada com outros ids (colisão
                do FNV-1a) é sobrescrita pelos ids novos: o HOST, na colisão, pula a guarda e marca o nó antigo, cujo
                `fixar` passa a recusar a chave; o `entrar` que depende do radix volta recusado e `esquecer_chave` a
                tira daqui. Limite: o reaproveitamento pelo prefixo local da vaga (`atender_entrar`, `bateLocal` em
                host_win/lote_justaposto.h) casa só posição e fnv e não passa pelo `fixar`. Se a vaga ainda guarda o
                outro prefixo da colisão, ela o reaproveita, como antes desta marca.
        """
        if guarda <= 0 or guarda % SUBBLOCO_PREFIXO or len(ids) != guarda:
            raise ValueError("radix record outside the contract")
        self._relogio += 1
        chave = (guarda, fnv)
        copia = list(ids)
        self._nos[chave] = (copia, empacotar_ids_i32(copia), self._relogio)
        while len(self._nos) > self._max_nos:
            vitima = min(self._nos.items(), key=lambda kv: kv[1][2])[0]
            if vitima == chave:
                break
            del self._nos[vitima]

    def retrato_nos(self) -> list[tuple[int, int, list[int], memoryview | None]]:
        """Devolve cópia rasa da lista de nós imutáveis para consulta fora de trava.

        @return list[tuple[int, int, list[int], memoryview | None]] tuplas `(pos, fnv, prefixo_ids, prefixo_mv)`.
        @llmdoc Cada `prefixo_ids` e `prefixo_mv` guardado em `_nos` nunca é mutado após `registrar`, permitindo rodar
                comparações de prefixo fora de `CondutorLote._condicao`.
        """
        return [(pos, fnv, prefixo_ids, prefixo_mv) for (pos, fnv), (prefixo_ids, prefixo_mv, _uso) in self._nos.items()]

    def marcar_uso(self, pos: int, fnv: int) -> None:
        """Atualiza o relógio LRU de um nó específico após escolha confirmada sob trava.

        @param pos posição G do nó.
        @param fnv hash FNV-1a do nó.
        @return None
        @llmdoc No-op se o nó tiver sido despejado nesse meio tempo.
        """
        chave = (pos, fnv)
        atual = self._nos.get(chave)
        if atual is not None:
            self._relogio += 1
            self._nos[chave] = (atual[0], atual[1], self._relogio)

    def consultar_melhor(self, ids: list[int], ids_mv: memoryview | None = None) -> tuple[int, int | None]:
        """Devolve o maior prefixo compartilhado (base, fnv) presente na árvore que seja prefixo exato de `ids`.

        @param ids IDs completos do novo prompt.
        @param ids_mv `memoryview` opcional de `ids` para comparação zero-copy em C.
        @return tuple (base, fnv) ou (0, None) se nenhum nó casar.
        @llmdoc Exige len(ids) > base para sobrar ao menos um token novo após o prefixo.
        """
        melhor_base, melhor_fnv = 0, None
        total = len(ids)
        for (pos, fnv), (prefixo_ids, prefixo_mv, _uso) in self._nos.items():
            if pos > melhor_base and total > pos and chave_igual_prefixo(ids, prefixo_ids, pos, ids_mv, prefixo_mv):
                melhor_base, melhor_fnv = pos, fnv
        if melhor_base and melhor_fnv is not None:
            self.marcar_uso(melhor_base, melhor_fnv)
        return melhor_base, melhor_fnv

    def hash_conhecido(self, ids: list[int], limite: int, ids_mv: memoryview | None = None) -> tuple[int, int | None]:
        """Maior prefixo da árvore, até `limite` ids, que é prefixo exato de `ids`, com o hash guardado dele.

        @param ids IDs do prompt.
        @param limite maior posição aceita (a guarda do prompt).
        @param ids_mv `memoryview` opcional de `ids` para comparação zero-copy em C.
        @return tuple (posição, fnv) ou (0, None) se nenhum nó casar.
        @llmdoc Só leitura, sem tocar no relógio LRU (a escolha de despejo continua igual à do HOST): serve de ponto
                de partida para continuar o `fnv1a64_ids` da guarda em vez de recalculá-lo desde o início.
        """
        melhor_posicao, melhor_fnv = 0, None
        for (posicao, fnv), (prefixo_ids, prefixo_mv, _uso) in self._nos.items():
            if melhor_posicao < posicao <= limite and chave_igual_prefixo(ids, prefixo_ids, posicao, ids_mv, prefixo_mv):
                melhor_posicao, melhor_fnv = posicao, fnv
        return melhor_posicao, melhor_fnv

    def esquecer_chave(self, base: int, fnv: int | None) -> None:
        """Remove uma chave específica da árvore (em caso de recusa do HOST).

        @param base posição G.
        @param fnv hash FNV-1a.
        @return None
        @llmdoc Conservador: evita repetir tentativa de retomada se o HOST tiver despejado o nó por LRU.
        """
        if fnv is not None:
            self._nos.pop((base, fnv), None)

    def limpar(self) -> None:
        """Esquece todos os nós (fim de troca ou falha).

        @return None
        @llmdoc Os bancos GPU morrem junto com a troca.
        """
        self._nos.clear()
