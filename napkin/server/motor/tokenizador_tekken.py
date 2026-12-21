"""Tokenizador Tekken v15 puro Python para Mistral 5 Nano (`mistralai/NemoChonk-Nano-95B-A7B-Preview`), sem PyTorch.

Responsabilidades:
- Carregar `tekken.json` (`version: v15`, 1.000 tokens especiais de controle `0..999` + 261.144 tokens BPE em base64
  deslocados em `+1000`, vocabulário total `262.144`) em Python puro;
- Pré-tokenizar exatamente conforme o `pattern` do `tekken.json`: usa o pacote `regex` quando instalado, ou o scanner
  Unicode exato (`unicodedata.category`) para o `PADRAO_TEKKEN_V15_CANONICO` quando `regex` não está instalado, e falha
  alto (`RuntimeError`) se o `tekken.json` declarar um padrão não canônico sem `regex`;
- Codificar (`encode`) e decodificar (`decode`) texto UTF-8 com BPE exato por ranking de fusão;
- Codificar conversas com segurança contra injeção de tokens de controle (`codificar_conversa` -> `list[int]`): emite
  IDs de controle diretamente na lista e codifica todo conteúdo de usuário, sistema, assistente e ferramenta com
  `reconhecer_especiais=False` (idêntico ao `mistral-common`), aceitando tanto o contrato interno do NAPKIN
  (`papel`/`conteudo`/`chamadas`/`id_chamada`/`raciocinio`) quanto o formato OpenAI (`role`/`content`/`tool_calls`/
  `tool_call_id`/`reasoning_content`) e falhando alto em blocos estruturados desconhecidos.

@package napkin.server.motor
@llmdoc Roda em Python puro (zero PyTorch e zero `mistral-common` obrigatório). Para inferência/produção, use sempre
        `codificar_conversa(...)` para impedir injeção de marcas como `[/INST]` ou `[SYSTEM_PROMPT]` em texto livre.
"""

from __future__ import annotations

import base64
import heapq
import json
import re
import unicodedata
from functools import lru_cache
from pathlib import Path
from typing import Any

try:
    import regex as _regex_mod
except ImportError:
    _regex_mod = None

PADRAO_TEKKEN_V15_CANONICO = (
    r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+"
    r"|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*"
    r"|\p{N}{1,3}(?=(?:\p{N}{3})*(?!\p{N}))"
    r"|\p{N}{1,2}"
    r"| ?[^\s\p{L}\p{N}]+[\r\n/]*"
    r"|\s*[\r\n]+"
    r"|\s+(?!\S)"
    r"|\s+"
)
"""Expressão regular canônica do `tekken.json` v15 oficial do Mistral 5 Nano."""

# IDs especiais canônicos auditados diretamente no tekken.json v15 oficial.
ID_UNK = 0
ID_BOS = 1
ID_EOS = 2
ID_INST = 3
ID_FIM_INST = 4
ID_FERRAMENTAS = 5
ID_FIM_FERRAMENTAS = 6
ID_RESULTADOS_FERRAMENTA = 7
ID_FIM_RESULTADOS_FERRAMENTA = 8
ID_CHAMADAS_FERRAMENTA = 9
ID_IMG = 10
ID_PAD = 11
ID_IMG_QUEBRA = 12
ID_IMG_FIM = 13
ID_SISTEMA = 17
ID_FIM_SISTEMA = 18
ID_CONTEUDO_FERRAMENTA = 19
ID_ARGS = 32
ID_ID_CHAMADA = 33
ID_PENSAR = 34
ID_FIM_PENSAR = 35
ID_CONFIG_MODELO = 36
ID_FIM_CONFIG_MODELO = 37


def _eh_letra(cat: str) -> bool:
    """Verdadeiro para categorias Unicode `\\p{L}`.

    @param cat categoria retornada por `unicodedata.category`.
    @return bool
    @llmdoc Equivalente exato a `\\p{L}` no motor `regex`.
    """
    return cat[0] == "L"


def _eh_numero(cat: str) -> bool:
    """Verdadeiro para categorias Unicode `\\p{N}`.

    @param cat categoria retornada por `unicodedata.category`.
    @return bool
    @llmdoc Equivalente exato a `\\p{N}` no motor `regex`.
    """
    return cat[0] == "N"


def _eh_maiuscula_ou_comum(cat: str) -> bool:
    """Verdadeiro para `[\\p{Lu}\\p{Lt}\\p{Lm}\\p{Lo}\\p{M}]`.

    @param cat categoria retornada por `unicodedata.category`.
    @return bool
    @llmdoc Equivalente exato à classe de letras maiúsculas/título/modificador/outras/marcas do Tekken v15.
    """
    return cat in ("Lu", "Lt", "Lm", "Lo") or cat[0] == "M"


def _eh_minuscula_ou_comum(cat: str) -> bool:
    """Verdadeiro para `[\\p{Ll}\\p{Lm}\\p{Lo}\\p{M}]`.

    @param cat categoria retornada por `unicodedata.category`.
    @return bool
    @llmdoc Equivalente exato à classe de letras minúsculas/modificador/outras/marcas do Tekken v15.
    """
    return cat in ("Ll", "Lm", "Lo") or cat[0] == "M"


def segmentar_tekken_v15_exato(texto: str) -> list[str]:
    """Pré-tokenizador determinístico em Python puro 100% equivalente aos 8 ramos de `PADRAO_TEKKEN_V15_CANONICO`.

    @param texto texto UTF-8 de entrada.
    @return list[str] lista exata de peças na ordem de ocorrência.
    @llmdoc Implementa os 8 ramos do padrão Tekken v15 na ordem exata de precedência usando `unicodedata.category`,
            evitando qualquer divergência silenciosa quando o pacote opcional `regex` não está instalado.
    """
    pecas: list[str] = []
    n = len(texto)
    cats = [unicodedata.category(ch) for ch in texto]
    i = 0

    while i < n:
        ch = texto[i]
        cat = cats[i]
        nao_rn_ln = ch not in ("\r", "\n") and not _eh_letra(cat) and not _eh_numero(cat)

        # Ramo 1: [^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+
        melhor_r1 = -1
        for passo_pref in ((1, 0) if nao_rn_ln else (0,)):
            p = i + passo_pref
            if p >= n:
                continue
            q = p
            while q < n and _eh_maiuscula_ou_comum(cats[q]):
                q += 1
            # Recua enquanto necessário para encontrar o sufixo [\p{Ll}\p{Lm}\p{Lo}\p{M}]+ mais longo após prefixo greedy.
            while q >= p:
                if q < n and _eh_minuscula_ou_comum(cats[q]):
                    fim = q + 1
                    while fim < n and _eh_minuscula_ou_comum(cats[fim]):
                        fim += 1
                    melhor_r1 = fim
                    break
                q -= 1
            if melhor_r1 > i:
                break
        if melhor_r1 > i:
            pecas.append(texto[i:melhor_r1])
            i = melhor_r1
            continue

        # Ramo 2: [^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*
        melhor_r2 = -1
        for passo_pref in ((1, 0) if nao_rn_ln else (0,)):
            p = i + passo_pref
            if p < n and _eh_maiuscula_ou_comum(cats[p]):
                q = p + 1
                while q < n and _eh_maiuscula_ou_comum(cats[q]):
                    q += 1
                while q < n and _eh_minuscula_ou_comum(cats[q]):
                    q += 1
                melhor_r2 = q
                break
        if melhor_r2 > i:
            pecas.append(texto[i:melhor_r2])
            i = melhor_r2
            continue

        # Ramos 3 e 4: \p{N}{1,3}(?=(?:\p{N}{3})*(?!\p{N})) | \p{N}{1,2}
        if _eh_numero(cat):
            q = i + 1
            while q < n and _eh_numero(cats[q]):
                q += 1
            resto_dig = q - i
            tam = resto_dig % 3
            if tam == 0:
                tam = 3
            pecas.append(texto[i:i + tam])
            i += tam
            continue

        # Ramo 5:  ?[^\s\p{L}\p{N}]+[\r\n/]*
        p = i + 1 if ch == " " else i
        if p < n and not texto[p].isspace() and not _eh_letra(cats[p]) and not _eh_numero(cats[p]):
            q = p + 1
            while q < n and not texto[q].isspace() and not _eh_letra(cats[q]) and not _eh_numero(cats[q]):
                q += 1
            while q < n and texto[q] in ("\r", "\n", "/"):
                q += 1
            pecas.append(texto[i:q])
            i = q
            continue

        # Ramos 6, 7 e 8: \s*[\r\n]+ | \s+(?!\S) | \s+
        if ch.isspace():
            q = i + 1
            while q < n and texto[q].isspace():
                q += 1
            # Ramo 6: até o último \r ou \n dentro do bloco de espaços
            ult_nl = -1
            for k in range(q - 1, i - 1, -1):
                if texto[k] in ("\r", "\n"):
                    ult_nl = k
                    break
            if ult_nl >= i:
                pecas.append(texto[i:ult_nl + 1])
                i = ult_nl + 1
                continue
            # Ramo 7: \s+(?!\S) — se há caractere não-espaço logo após q e há >=2 espaços, deixa 1 espaço para o próximo token
            if q < n and (q - i) > 1:
                pecas.append(texto[i:q - 1])
                i = q - 1
                continue
            # Ramo 8: \s+
            pecas.append(texto[i:q])
            i = q
            continue

        # Salvaguarda defensiva (inalcançável pois todas as categorias Unicode foram cobertas acima)
        pecas.append(ch)
        i += 1

    return pecas


def _extrair_campo_mensagem(msg: dict[str, Any], chave_pt: str, chave_en: str) -> Any:
    """Lê um campo aceitando o contrato interno NAPKIN (`chave_pt`) ou OpenAI (`chave_en`).

    @param msg dicionário de mensagem.
    @param chave_pt nome no contrato interno (ex.: `"papel"`, `"conteudo"`).
    @param chave_en nome no contrato OpenAI (ex.: `"role"`, `"content"`).
    @return Any valor encontrado ou `None`.
    @llmdoc Prioriza `chave_pt` quando presente e não-nulo para manter consistência com `validar_historico`.
    """
    if chave_pt in msg and msg[chave_pt] is not None:
        return msg[chave_pt]
    return msg.get(chave_en)


def _normalizar_blocos_conteudo(conteudo: Any, permitir_imagens: bool) -> list[tuple[str, Any]]:
    """Normaliza `conteudo` (str, None ou lista de blocos estruturados) em uma sequência de `("texto"|"imagem", val)`.

    @param conteudo conteúdo da mensagem (`str`, `None` ou `list[dict]`).
    @param permitir_imagens verdadeiro apenas para mensagens `user`.
    @return list[tuple[str, Any]] segmentos validados (para `"imagem"`, `val` é o objeto `bloco.get("imagem")` ou None).
    @throws ValueError se encontrar bloco desconhecido, não-dicionário ou imagem fora de mensagem `user`.
    @llmdoc Falha alto em blocos não previstos em vez de descartar conteúdo em silêncio.
    """
    if conteudo is None:
        return []
    if isinstance(conteudo, str):
        return [("texto", conteudo)] if conteudo else []
    if not isinstance(conteudo, list):
        raise ValueError(f"message content must be a string, list or None, got {type(conteudo).__name__}")

    segmentos: list[tuple[str, Any]] = []
    for idx, bloco in enumerate(conteudo):
        if not isinstance(bloco, dict):
            raise ValueError(f"content block {idx} must be a JSON object, got {type(bloco).__name__}")
        tipo = bloco.get("type") or bloco.get("tipo")
        if tipo in ("text", "input_text", "texto"):
            txt = bloco.get("text") if "text" in bloco else bloco.get("texto", "")
            if not isinstance(txt, str):
                raise ValueError(f"block {idx} ({tipo}): text must be a string")
            if txt:
                segmentos.append(("texto", txt))
        elif tipo in ("image", "image_url", "imagem"):
            if not permitir_imagens:
                raise ValueError(f"block {idx} ({tipo}): images are allowed only in user messages")
            segmentos.append(("imagem", bloco.get("imagem")))
        else:
            raise ValueError(f"block {idx}: content type not supported in Tekken v15: {tipo!r}")
    return segmentos


class TokenizadorTekken:
    """Tokenizador BPE Tekken v15 carregado diretamente de `tekken.json` sem dependências externas obrigatórias.

    @llmdoc Os 1.000 primeiros IDs (`0..999`) pertencem a `special_tokens`; o vocabulário BPE ocupa
            `[num_special_tokens .. default_vocab_size - 1]` onde `id = num_special_tokens + rank` e o rank define a
            prioridade de fusão BPE (menor rank funde primeiro).
    """

    def __init__(self, caminho_tekken: str | Path) -> None:
        """Carrega e valida `tekken.json`.

        @param caminho_tekken caminho do arquivo `tekken.json` (ou da pasta de pesos contendo `tekken.json`).
        @return None
        @throws FileNotFoundError se `tekken.json` não existir.
        @throws ValueError se a estrutura de `config`/`vocab`/`special_tokens` estiver inválida.
        @throws RuntimeError se `regex` não estiver instalado e `config.pattern` diferir de `PADRAO_TEKKEN_V15_CANONICO`.
        @llmdoc Constrói as tabelas `bytes -> rank` (O(1)) e `id -> bytes` na abertura, com cache LRU de peças BPE.
        """
        caminho = Path(caminho_tekken)
        if caminho.is_dir():
            caminho = caminho / "tekken.json"
        if not caminho.is_file():
            raise FileNotFoundError(f"tekken.json not found at {caminho}")

        dados = json.loads(caminho.read_text(encoding="utf-8"))
        cfg = dados.get("config")
        vocab = dados.get("vocab")
        especiais = dados.get("special_tokens")
        if not isinstance(cfg, dict) or not isinstance(vocab, list) or not isinstance(especiais, list):
            raise ValueError(f"{caminho}: invalid Tekken structure (missing config/vocab/special_tokens)")

        self.versao: str = str(cfg.get("version", ""))
        self.num_especiais: int = int(cfg.get("default_num_special_tokens", 1000))
        self.tamanho_vocabulario: int = int(cfg.get("default_vocab_size", self.num_especiais + len(vocab)))
        self.padrao_str: str = str(cfg.get("pattern", ""))
        self.eos_ids: frozenset[int] = frozenset({ID_EOS})
        self.bos_id: int = ID_BOS
        self.pad_id: int = ID_PAD

        if _regex_mod is not None and self.padrao_str:
            self._padrao_regex: Any = _regex_mod.compile(self.padrao_str)
            self.usando_regex_nativo: bool = True
        elif self.padrao_str == PADRAO_TEKKEN_V15_CANONICO:
            self._padrao_regex = None
            self.usando_regex_nativo = False
        else:
            raise RuntimeError(
                f"{caminho}: a Tekken pattern other than the canonical v15 one requires the 'regex' package (pip install regex)"
            )

        self.especial_para_id: dict[str, int] = {}
        self.id_para_especial: dict[int, str] = {}
        self._especiais_ordenados: list[str] = []
        for item in especiais:
            rank = int(item["rank"])
            tok_str = str(item["token_str"])
            self.id_para_especial[rank] = tok_str
            if not tok_str.startswith("<SPECIAL_"):
                self.especial_para_id[tok_str] = rank

        self._especiais_ordenados = sorted(self.especial_para_id.keys(), key=len, reverse=True)
        self._re_especiais = (
            re.compile("|".join(re.escape(t) for t in self._especiais_ordenados))
            if self._especiais_ordenados
            else None
        )

        # Vocabulário BPE: id = num_especiais + rank
        self._bytes_para_rank: dict[bytes, int] = {}
        self._id_para_bytes: dict[int, bytes] = {}
        limite_bpe = self.tamanho_vocabulario - self.num_especiais
        for item in vocab:
            rank = int(item["rank"])
            if rank >= limite_bpe:
                continue
            bruto = base64.b64decode(item["token_bytes"])
            self._bytes_para_rank[bruto] = rank
            self._id_para_bytes[self.num_especiais + rank] = bruto

        # Os 256 bytes individuais precisam existir na base do BPE para garantia de cobertura UTF-8 100%.
        for b in range(256):
            if bytes([b]) not in self._bytes_para_rank:
                raise ValueError(f"{caminho}: base byte 0x{b:02x} missing from the Tekken BPE vocabulary")

        self._codificar_peca_cached = lru_cache(maxsize=65536)(self._codificar_peca_bpe)

    def _pre_tokenizar(self, texto: str) -> list[str]:
        """Divide `texto` em peças de acordo com o padrão exato do Tekken v15.

        @param texto trecho livre sem tokens especiais.
        @return list[str] peças na ordem de ocorrência.
        @llmdoc Usa `regex.findall` quando disponível ou `segmentar_tekken_v15_exato` (100% equivalente no padrão v15).
        """
        if self._padrao_regex is not None:
            return self._padrao_regex.findall(texto)
        return segmentar_tekken_v15_exato(texto)

    def _codificar_peca_bpe(self, peca: bytes) -> tuple[int, ...]:
        """Executa a fusão BPE exata por menor rank sobre uma peça de bytes em `O(n log n)`.

        @param peca sequência não vazia de bytes UTF-8 produzida pelo pré-tokenizador.
        @return tuple[int, ...] sequência de IDs finais (já deslocados por `num_especiais`).
        @llmdoc Usa lista duplamente encadeada + min-heap `(rank, pos)` em `O(n log n)` para peças longas (imune a
                DoS `O(n²)` em payloads adversariais de pontuação/espaços na thread HTTP), mantendo 100% de paridade
                com a ordem canônica de fusão da esquerda para a direita por menor rank.
        """
        bytes_para_rank = self._bytes_para_rank
        rank_direto = bytes_para_rank.get(peca)
        if rank_direto is not None:
            return (self.num_especiais + rank_direto,)
        n = len(peca)
        if n == 1:
            return (self.num_especiais + bytes_para_rank[peca],)

        partes: list[bytes] = [bytes([b]) for b in peca]
        ant = list(range(-1, n - 1))
        prox = list(range(1, n)) + [-1]
        vivo = [True] * n
        versao = [0] * n

        fila: list[tuple[int, int, int, int]] = []
        for i in range(n - 1):
            r = bytes_para_rank.get(partes[i] + partes[i + 1])
            if r is not None:
                fila.append((r, i, 0, 0))
        heapq.heapify(fila)

        while fila:
            r, i, vi, vj = heapq.heappop(fila)
            if not vivo[i] or versao[i] != vi:
                continue
            j = prox[i]
            if j < 0 or not vivo[j] or versao[j] != vj:
                continue
            novo = partes[i] + partes[j]
            if bytes_para_rank.get(novo) != r:
                continue
            partes[i] = novo
            versao[i] += 1
            vivo[j] = False
            k = prox[j]
            prox[i] = k
            if k >= 0:
                ant[k] = i
                rk = bytes_para_rank.get(partes[i] + partes[k])
                if rk is not None:
                    heapq.heappush(fila, (rk, i, versao[i], versao[k]))
            p = ant[i]
            if p >= 0:
                rp = bytes_para_rank.get(partes[p] + partes[i])
                if rp is not None:
                    heapq.heappush(fila, (rp, p, versao[p], versao[i]))

        offset = self.num_especiais
        out: list[int] = []
        cur = 0
        while cur >= 0:
            out.append(offset + bytes_para_rank[partes[cur]])
            cur = prox[cur]
        return tuple(out)

    def _codificar_peca(self, peca: bytes) -> tuple[int, ...]:
        """Despacha peças curtas (`<= 64 B`) pelo `lru_cache` e peças longas direto no BPE `O(n log n)`.

        @param peca sequência de bytes UTF-8.
        @return tuple[int, ...] token IDs.
        @llmdoc Evita que peças gigantes de payloads adversariais ocupem memória no `lru_cache`.
        """
        if len(peca) <= 64:
            return self._codificar_peca_cached(peca)
        return self._codificar_peca_bpe(peca)

    def encode(self, texto: str, adicionar_bos: bool = False, reconhecer_especiais: bool = False) -> list[int]:
        """Codifica uma string UTF-8 em IDs Tekken v15.

        @param texto texto de entrada.
        @param adicionar_bos quando verdadeiro, prefixa `ID_BOS` (`1`).
        @param reconhecer_especiais padrão `False` (seguro contra injeção de controle); quando `True`, converte
               marcas literais como `[INST]` ou `[THINK]` para seus IDs `0..999`.
        @return list[int] sequência de token IDs.
        @llmdoc Padrão seguro (`reconhecer_especiais=False`): conteúdo não confiável nunca vira token de controle.
        """
        ids: list[int] = [self.bos_id] if adicionar_bos else []
        if not texto:
            return ids

        if not reconhecer_especiais or self._re_especiais is None:
            for pedaco in self._pre_tokenizar(texto):
                if pedaco:
                    ids.extend(self._codificar_peca(pedaco.encode("utf-8")))
            return ids

        pos = 0
        for m in self._re_especiais.finditer(texto):
            if m.start() > pos:
                for pedaco in self._pre_tokenizar(texto[pos:m.start()]):
                    if pedaco:
                        ids.extend(self._codificar_peca(pedaco.encode("utf-8")))
            ids.append(self.especial_para_id[m.group(0)])
            pos = m.end()

        if pos < len(texto):
            for pedaco in self._pre_tokenizar(texto[pos:]):
                if pedaco:
                    ids.extend(self._codificar_peca(pedaco.encode("utf-8")))
        return ids

    def decode(self, ids: list[int] | tuple[int, ...], pular_especiais: bool = False) -> str:
        """Decodifica uma sequência de IDs Tekken v15 de volta para string UTF-8.

        @param ids lista ou tupla de token IDs.
        @param pular_especiais quando verdadeiro, omite tokens especiais (`0..999`).
        @return str texto UTF-8 decodificado (com `errors="replace"` apenas em sequências parciais de streaming).
        @throws ValueError se algum ID estiver fora de `0..tamanho_vocabulario-1`.
        @llmdoc Acumula bytes contíguos antes de decodificar UTF-8 para preservar caracteres multi-byte divididos entre
                dois tokens consecutivos.
        """
        saida: list[str] = []
        buf = bytearray()

        def descarregar() -> None:
            if buf:
                saida.append(buf.decode("utf-8", errors="replace"))
                buf.clear()

        for tid in ids:
            if tid < 0 or tid >= self.tamanho_vocabulario:
                raise ValueError(f"token ID outside the Tekken vocabulary: {tid} (limit {self.tamanho_vocabulario})")
            if tid < self.num_especiais:
                if not pular_especiais:
                    descarregar()
                    saida.append(self.id_para_especial.get(tid, f"<SPECIAL_{tid}>"))
                continue
            bruto = self._id_para_bytes.get(tid)
            if bruto is None:
                raise ValueError(f"BPE token without a bytes entry in tekken.json: {tid}")
            buf.extend(bruto)

        descarregar()
        return "".join(saida)

    def codificar_conversa(
        self,
        mensagens: list[dict[str, Any]],
        ferramentas: list[dict[str, Any]] | None = None,
        habilitar_pensamento: bool = False,
        esforco_raciocinio: str | None = None,
        prefixo_forcado: str = "",
        adicionar_bos: bool = True,
    ) -> list[int]:
        """Codifica uma conversa de texto puro diretamente para `list[int]` Tekken v15 sem permitir injeção de controle.

        @param mensagens lista de mensagens no contrato interno ou OpenAI.
        @param ferramentas lista opcional de definições `{"type": "function", "function": {...}}`.
        @param habilitar_pensamento quando verdadeiro, adiciona `ID_PENSAR` (`34`) ao final do prompt.
        @param esforco_raciocinio opcional (`"none"`, `"low"`, `"medium"`, `"high"`).
        @param prefixo_forcado prefixo estrutural opcional (`"[TOOL_CALLS]"` ou `"[TOOL_CALLS]<nome>[ARGS]"`).
        @param adicionar_bos prefixa `ID_BOS` (`1`).
        @return list[int] sequência final de token IDs pronta para o motor.
        @throws ValueError quando há bloco de imagem sem expansão Pixtral, `mensagens` vazio ou formato inválido.
        @llmdoc Mantém o contrato somente-texto fail-loud; prompts com imagens usam `codificar_conversa_multimodal`.
        """
        ids, imagens = self.codificar_conversa_multimodal(
            mensagens,
            ferramentas=ferramentas,
            habilitar_pensamento=habilitar_pensamento,
            esforco_raciocinio=esforco_raciocinio,
            prefixo_forcado=prefixo_forcado,
            adicionar_bos=adicionar_bos,
            permitir_imagens=False,
        )
        if imagens:
            raise ValueError("Mistral 5 Nano image blocks require Pixtral patch expansion (never silently dropped)")
        return ids

    def codificar_conversa_multimodal(
        self,
        mensagens: list[dict[str, Any]],
        ferramentas: list[dict[str, Any]] | None = None,
        habilitar_pensamento: bool = False,
        esforco_raciocinio: str | None = None,
        prefixo_forcado: str = "",
        adicionar_bos: bool = True,
        permitir_imagens: bool = True,
    ) -> tuple[list[int], list[Any]]:
        """Codifica uma conversa multimodal Tekken v15 expandindo cada imagem Pixtral em `[IMG]`/`[IMG_BREAK]`/`[IMG_END]`.

        @param mensagens lista de mensagens no contrato interno ou OpenAI (blocos de imagem devem carregar
               `ImagemPreparada` na chave `"imagem"`).
        @param ferramentas lista opcional de definições de função.
        @param habilitar_pensamento quando verdadeiro, adiciona `ID_PENSAR` (`34`) ao final do prompt.
        @param esforco_raciocinio opcional (`"none"`, `"low"`, `"medium"`, `"high"`).
        @param prefixo_forcado prefixo estrutural opcional (`"[TOOL_CALLS]"` ou `"[TOOL_CALLS]<nome>[ARGS]"`).
        @param adicionar_bos prefixa `ID_BOS` (`1`).
        @param permitir_imagens falso recusa qualquer bloco de imagem (usado por `codificar_conversa`).
        @return tuple[list[int], list[ImagemNoPrompt]] `(ids, imagens_no_prompt)` com `ImagemPreparada` convertida
                para formato `"pixtral"` e `comprimento = h_m * (w_m + 1)`.
        @throws ValueError quando `mensagens` está vazio, papel desconhecido, imagem sem `ImagemPreparada` ou
                `prefixo_forcado` fora do formato canônico.
        @llmdoc Cada imagem de grade pós-merge `(1, h_m, w_m)` emite `h_m` linhas contendo `w_m` tokens `ID_IMG` (`10`)
                seguidas por `ID_IMG_QUEBRA` (`12`) nas linhas `0..h_m-2` e `ID_IMG_FIM` (`13`) na última linha.
        """
        if not mensagens:
            raise ValueError("message list cannot be empty")

        ids: list[int] = [ID_BOS] if adicionar_bos else []
        imagens_prompt: list[Any] = []

        if esforco_raciocinio:
            cfg_modelo = json.dumps({"reasoning_effort": esforco_raciocinio}, ensure_ascii=False, separators=(",", ":"))
            ids.append(ID_CONFIG_MODELO)
            ids.extend(self.encode(cfg_modelo, reconhecer_especiais=False))
            ids.append(ID_FIM_CONFIG_MODELO)

        sistema_blocos: list[str] = []
        resto: list[dict[str, Any]] = []
        for msg in mensagens:
            papel = str(_extrair_campo_mensagem(msg, "papel", "role") or "")
            if papel == "system":
                conteudo = _extrair_campo_mensagem(msg, "conteudo", "content")
                for _, txt in _normalizar_blocos_conteudo(conteudo, permitir_imagens=False):
                    sistema_blocos.append(txt)
            else:
                resto.append(msg)

        if sistema_blocos:
            ids.append(ID_SISTEMA)
            ids.extend(self.encode("\n\n".join(sistema_blocos), reconhecer_especiais=False))
            ids.append(ID_FIM_SISTEMA)

        if ferramentas:
            ferr_json = json.dumps(ferramentas, ensure_ascii=False, separators=(",", ":"))
            ids.append(ID_FERRAMENTAS)
            ids.extend(self.encode(ferr_json, reconhecer_especiais=False))
            ids.append(ID_FIM_FERRAMENTAS)

        for msg in resto:
            papel = str(_extrair_campo_mensagem(msg, "papel", "role") or "")
            conteudo = _extrair_campo_mensagem(msg, "conteudo", "content")

            if papel == "user":
                ids.append(ID_INST)
                for tipo_seg, val_seg in _normalizar_blocos_conteudo(conteudo, permitir_imagens=True):
                    if tipo_seg == "texto":
                        ids.extend(self.encode(val_seg, reconhecer_especiais=False))
                    else:
                        if not permitir_imagens:
                            raise ValueError("Mistral 5 Nano image blocks require Pixtral patch expansion (never silently dropped)")
                        from .visao import ImagemNoPrompt, ImagemPreparada, converter_para_pixtral

                        if not isinstance(val_seg, ImagemPreparada):
                            raise ValueError("Mistral 5 Nano image block without ImagemPreparada object")
                        img_pix = converter_para_pixtral(val_seg)
                        _t, h_m, w_m = img_pix.grade_llm
                        inicio_img = len(ids)
                        for linha in range(h_m):
                            ids.extend([ID_IMG] * w_m)
                            ids.append(ID_IMG_QUEBRA if linha + 1 < h_m else ID_IMG_FIM)
                        imagens_prompt.append(
                            ImagemNoPrompt(img_pix, inicio_img, 0, comprimento=h_m * (w_m + 1))
                        )
                ids.append(ID_FIM_INST)
            elif papel == "assistant":
                raciocinio = (
                    msg.get("raciocinio")
                    or msg.get("reasoning_content")
                    or msg.get("thinking")
                )
                if isinstance(raciocinio, str) and raciocinio:
                    ids.append(ID_PENSAR)
                    ids.extend(self.encode(raciocinio, reconhecer_especiais=False))
                    ids.append(ID_FIM_PENSAR)
                for _, txt in _normalizar_blocos_conteudo(conteudo, permitir_imagens=False):
                    ids.extend(self.encode(txt, reconhecer_especiais=False))
                chamadas = _extrair_campo_mensagem(msg, "chamadas", "tool_calls") or []
                for ch in chamadas:
                    if not isinstance(ch, dict):
                        raise ValueError("assistant call must be a JSON object")
                    fn = ch.get("function") if isinstance(ch.get("function"), dict) else ch
                    nome = str(fn.get("name") or fn.get("nome") or "")
                    if not nome:
                        raise ValueError("assistant call without a function name")
                    args = fn.get("arguments") if "arguments" in fn else fn.get("argumentos", {})
                    args_str = args if isinstance(args, str) else json.dumps(
                        args, ensure_ascii=False, separators=(",", ":")
                    )
                    ids.append(ID_CHAMADAS_FERRAMENTA)
                    ids.extend(self.encode(nome, reconhecer_especiais=False))
                    id_ch = ch.get("id")
                    if id_ch:
                        ids.append(ID_ID_CHAMADA)
                        ids.extend(self.encode(str(id_ch), reconhecer_especiais=False))
                    ids.append(ID_ARGS)
                    ids.extend(self.encode(args_str, reconhecer_especiais=False))
                ids.append(ID_EOS)
            elif papel == "tool":
                segmentos = _normalizar_blocos_conteudo(conteudo, permitir_imagens=False)
                texto_t = "".join(val for _, val in segmentos)
                ids.append(ID_RESULTADOS_FERRAMENTA)
                id_ch = _extrair_campo_mensagem(msg, "id_chamada", "tool_call_id")
                if id_ch:
                    ids.append(ID_ID_CHAMADA)
                    ids.extend(self.encode(str(id_ch), reconhecer_especiais=False))
                ids.append(ID_CONTEUDO_FERRAMENTA)
                ids.extend(self.encode(texto_t, reconhecer_especiais=False))
                ids.append(ID_FIM_RESULTADOS_FERRAMENTA)
            else:
                raise ValueError(f"message role not supported in Tekken v15: {papel!r}")

        if habilitar_pensamento:
            ids.append(ID_PENSAR)
        elif not prefixo_forcado:
            # Pré-fecha o bloco de raciocínio quando enable_thinking=False (análogo a <think>\n\n</think> no Qwen)
            ids.append(ID_PENSAR)
            ids.append(ID_FIM_PENSAR)

        if prefixo_forcado:
            if prefixo_forcado == "[TOOL_CALLS]":
                ids.append(ID_CHAMADAS_FERRAMENTA)
            elif prefixo_forcado.startswith("[TOOL_CALLS]") and prefixo_forcado.endswith("[ARGS]"):
                nome_forcado = prefixo_forcado[len("[TOOL_CALLS]"):-len("[ARGS]")]
                if not nome_forcado or "[" in nome_forcado or "]" in nome_forcado:
                    raise ValueError(f"invalid prefixo_forcado for a specific call: {prefixo_forcado!r}")
                ids.append(ID_CHAMADAS_FERRAMENTA)
                ids.extend(self.encode(nome_forcado, reconhecer_especiais=False))
                ids.append(ID_ARGS)
            else:
                raise ValueError(f"prefixo_forcado outside the supported Tekken v15 format: {prefixo_forcado!r}")

        return ids, imagens_prompt
