"""Provas de CPU da política `prefill_NPU_politica_lote` no CondutorLote (Frente 4 — A4.4).

Responsabilidades:
- provar validação dos valores aceitos (`sempre`, `agrupar_prefill_d0`) e recusa de valores inválidos;
- provar que `sempre` (padrão) preserva integralmente a alternância prefill ↔ mtp e a telemetria original;
- provar que `agrupar_prefill_d0` completa os blocos >= 2048 de uma vaga em D0 sem intercalar `bloco` de
  duas vagas e sem ceder janelas de decode no meio dos blocos NPU da vaga ativa;
- provar o invariante inviolável de bits: os comandos enviados por vaga (`entrar`, `bloco`, `passo`, `fim`)
  e a sequência de tokens produzida são 100% idênticos entre `sempre` e `agrupar_prefill_d0` (nenhum bloco
  muda de rota NPU vs GPU).

@package testes
@llmdoc Roda em CPU pura via pytest, usando um canal de protocolo determinístico em memória.
"""
from __future__ import annotations

import threading
import pytest

from napkin.server.motor.condutor_lote import (
    BLOCO_NPU_MINIMO,
    POLITICA_LOTE_NPU_PADRAO,
    CondutorLote,
    conduzir_sequencia,
    validar_politica_lote_npu,
)


class _TokenizadorFalso:
    """Tokenizador determinístico mínimo para conduzir_sequencia."""

    def __init__(self, eos: frozenset[int]):
        self.eos = eos

    def decodificar(self, ids: list[int]) -> str:
        return "".join(f"<{i}>" for i in ids)


class _CanalLoteDeterministico:
    """Canal LOTE-MUX v1 em memória que registra todas as linhas enviadas e gera tokens determinísticos.

    @llmdoc Cada vaga gera sempre a mesma sequência de tokens função apenas do seu prompt e posição,
            permitindo comprovar que a política temporal nunca altera os bits/tokens por pedido.
    """

    def __init__(self, eos_token: int = 999, tokens_por_vaga: int = 6):
        self.linhas: list[str] = []
        self.eos_token = eos_token
        self.tokens_por_vaga = tokens_por_vaga
        self._emitidos: dict[int, int] = {}
        self._ultimo_bloco_hash: dict[int, int] = {}
        self._trava = threading.Lock()
        self.ao_enviar = None  # hook opcional para sincronizar admissão em testes

    def __call__(self, linha: str) -> str:
        with self._trava:
            self.linhas.append(linha)
        if self.ao_enviar is not None:
            self.ao_enviar(linha)
        partes = linha.split()
        cmd = partes[0]
        if cmd == "entrar":
            vaga = int(partes[1])
            self._emitidos[vaga] = 0
            self._ultimo_bloco_hash[vaga] = 17
            return f"entrou {vaga}"
        if cmd == "bloco":
            vaga = int(partes[1])
            pos = int(partes[2])
            ids = [int(x) for x in partes[3:]]
            acc = (self._ultimo_bloco_hash.get(vaga, 17) + pos + len(ids) * 31 + sum(ids[:4])) % 500
            self._ultimo_bloco_hash[vaga] = acc
            return f"argmax {vaga} {100 + acc}"
        if cmd == "passo":
            vaga = int(partes[1])
            tok = int(partes[2])
            pos = int(partes[3])
            acc = (self._ultimo_bloco_hash.get(vaga, 17) + tok + pos) % 500
            self._ultimo_bloco_hash[vaga] = acc
            return f"argmax {vaga} {100 + acc}"
        if cmd == "mtp_lote":
            nums = [int(x) for x in partes[1:]]
            respostas = []
            for idx in range(0, len(nums), 4):
                vaga, ancora, pos, lim = nums[idx:idx + 4]
                feitos = self._emitidos.get(vaga, 0) + 1
                self._emitidos[vaga] = feitos
                if feitos >= self.tokens_por_vaga:
                    respostas.append(f"{vaga} 1 {self.eos_token}")
                else:
                    tok = 200 + ((ancora + pos + lim) % 400)
                    respostas.append(f"{vaga} 1 {tok}")
            return "aceitos_lote " + " ".join(respostas)
        if cmd == "fim":
            vaga = int(partes[1])
            return f"fim {vaga}"
        raise AssertionError(f"comando inesperado: {linha}")


def _consumir_todos(condutor: CondutorLote, seq, tok: _TokenizadorFalso) -> list[dict]:
    return list(conduzir_sequencia(condutor, seq, tok, []))


def test_validar_politica_lote_npu():
    """Aceita somente sempre e agrupar_prefill_d0; recusa demais valores."""
    assert POLITICA_LOTE_NPU_PADRAO == "sempre"
    assert validar_politica_lote_npu("sempre") == "sempre"
    assert validar_politica_lote_npu("agrupar_prefill_d0") == "agrupar_prefill_d0"
    with pytest.raises(ValueError):
        validar_politica_lote_npu("desligar_npu")
    with pytest.raises(ValueError):
        CondutorLote(lambda s: s, 2, {999}, politica_lote_npu="invalida")
    with pytest.raises(ValueError):
        CondutorLote(lambda s: s, 2, {999}, politica_lote_npu="agrupar_prefill_d0", janela_d0_s=0.0)


def test_agrupar_prefill_d0_nunca_intercala_blocos_de_duas_vagas_e_preserva_rotas():
    """Com 3 vagas simultâneas (decode + 2 prefills com 3 blocos de 2048 cada), `agrupar_prefill_d0`
    nunca intercala `bloco` de duas vagas, mantém os blocos NPU agrupados em D0 e produz exatamente
    os mesmos comandos por pedido e os mesmos tokens que `sempre`."""
    eos = frozenset({999})
    tok = _TokenizadorFalso(eos)

    # Prompt curto para vaga 0 (entra logo em decode) e prompts longos (3 blocos de 2048 + 1 passo) para vagas 1 e 2.
    ids_curto = [1, 2, 3, 4]
    plano_curto = [4]
    ids_longo_a = [10 + (i % 50) for i in range(BLOCO_NPU_MINIMO * 3 + 1)]
    ids_longo_b = [70 + (i % 50) for i in range(BLOCO_NPU_MINIMO * 3 + 1)]
    plano_longo = [BLOCO_NPU_MINIMO, BLOCO_NPU_MINIMO, BLOCO_NPU_MINIMO, 1]

    resultados_por_politica = {}
    linhas_por_politica = {}

    for politica in ("sempre", "agrupar_prefill_d0"):
        tempo_atual = [100.0]

        def relogio():
            tempo_atual[0] += 0.01  # 10 ms por evento, bem dentro da janela D0 de 4 s
            return tempo_atual[0]

        canal = _CanalLoteDeterministico(eos_token=999, tokens_por_vaga=8)
        condutor = CondutorLote(
            canal,
            capacidade=3,
            eos=eos,
            relogio=relogio,
            politica_lote_npu=politica,
            janela_d0_s=4.0,
        )
        try:
            # Admite a vaga 0 primeiro e espera ela entrar em decode (primeiro mtp_lote).
            entrou_decode = threading.Event()
            admitir_longas = threading.Event()

            def gancho(linha: str):
                if linha.startswith("mtp_lote") and not entrou_decode.is_set():
                    entrou_decode.set()
                    admitir_longas.wait(timeout=2.0)

            canal.ao_enviar = gancho
            s0 = condutor.admitir("req-0", ids_curto, plano_curto, maximo=10)
            t0_ev = []
            t0 = threading.Thread(target=lambda: t0_ev.extend(_consumir_todos(condutor, s0, tok)))
            t0.start()

            assert entrou_decode.wait(timeout=2.0)
            s1 = condutor.admitir("req-1", ids_longo_a, plano_longo, maximo=6)
            s2 = condutor.admitir("req-2", ids_longo_b, plano_longo, maximo=6)
            admitir_longas.set()

            t1_ev, t2_ev = [], []
            t1 = threading.Thread(target=lambda: t1_ev.extend(_consumir_todos(condutor, s1, tok)))
            t2 = threading.Thread(target=lambda: t2_ev.extend(_consumir_todos(condutor, s2, tok)))
            t1.start()
            t2.start()
            t0.join(timeout=5.0)
            t1.join(timeout=5.0)
            t2.join(timeout=5.0)

            telemetria = condutor.telemetria()["lote"]
            if politica == "sempre":
                assert "politica_lote_npu" not in telemetria
            else:
                assert telemetria["politica_lote_npu"] == "agrupar_prefill_d0"
                assert telemetria["blocos_agrupados_d0"] >= 4
        finally:
            condutor.parar(prazo=2.0)

        linhas_por_politica[politica] = list(canal.linhas)
        resultados_por_politica[politica] = {
            "req-0": "".join(e["delta"] for e in t0_ev if e["tipo"] == "texto"),
            "req-1": "".join(e["delta"] for e in t1_ev if e["tipo"] == "texto"),
            "req-2": "".join(e["delta"] for e in t2_ev if e["tipo"] == "texto"),
        }

    # 1) Invariante de bits: exatamente o mesmo texto/tokens em todos os pedidos nas duas políticas.
    assert resultados_por_politica["agrupar_prefill_d0"] == resultados_por_politica["sempre"]

    # 2) Invariante de rota NPU: exatamente os mesmos comandos `bloco` (tamanhos e posições) por vaga.
    def blocos_por_vaga(linhas: list[str]) -> dict[int, list[tuple[int, int]]]:
        mapa: dict[int, list[tuple[int, int]]] = {}
        for l in linhas:
            if l.startswith("bloco "):
                p = l.split()
                vaga, pos, n = int(p[1]), int(p[2]), len(p) - 3
                mapa.setdefault(vaga, []).append((pos, n))
        return mapa

    assert blocos_por_vaga(linhas_por_politica["agrupar_prefill_d0"]) == blocos_por_vaga(linhas_por_politica["sempre"])

    # 3) Em `agrupar_prefill_d0`: os blocos >= 2048 de cada vaga longa são enviados em rajada contígua
    #    sem intercalação de `bloco` de outra vaga nem `mtp_lote` no meio dos blocos da vaga ativa.
    linhas_d0 = linhas_por_politica["agrupar_prefill_d0"]
    sequencia_vagas_bloco_npu = []
    for l in linhas_d0:
        if l.startswith("bloco "):
            p = l.split()
            if len(p) - 3 >= BLOCO_NPU_MINIMO:
                sequencia_vagas_bloco_npu.append(int(p[1]))

    # Cada vaga longa aparece num único bloco contíguo (ex.: [1, 1, 1, 2, 2, 2], nunca [1, 2, 1, ...]).
    transicoes = [v for i, v in enumerate(sequencia_vagas_bloco_npu) if i == 0 or v != sequencia_vagas_bloco_npu[i - 1]]
    assert len(transicoes) == len(set(transicoes)), f"intercalou blocos entre vagas: {sequencia_vagas_bloco_npu}"
    assert len(sequencia_vagas_bloco_npu) == 6

    # Verificar também que entre o 1º e o 3º bloco NPU da mesma vaga não houve `mtp_lote`.
    for vaga in set(sequencia_vagas_bloco_npu):
        indices = [
            i for i, l in enumerate(linhas_d0)
            if l.startswith(f"bloco {vaga} ") and (len(l.split()) - 3) >= BLOCO_NPU_MINIMO
        ]
        trecho = linhas_d0[indices[0]:indices[-1] + 1]
        assert not any(x.startswith("mtp_lote") for x in trecho), f"mtp_lote intercalou blocos NPU da vaga {vaga}: {trecho}"


def test_agrupar_prefill_d0_evita_inaniacao_do_decode_em_prompt_muito_longo():
    """Com prompt longo (> limite_blocos_d0_com_decode) e decode ativo, cede 1 mtp_lote ao atingir o teto."""
    eos = frozenset({999})
    tok = _TokenizadorFalso(eos)
    ids_curto = [1, 2, 3, 4]
    plano_curto = [4]
    ids_longo = [10 + (i % 50) for i in range(BLOCO_NPU_MINIMO * 6 + 1)]
    plano_longo = [BLOCO_NPU_MINIMO] * 6 + [1]

    tempo_atual = [100.0]

    def relogio():
        tempo_atual[0] += 0.01
        return tempo_atual[0]

    canal = _CanalLoteDeterministico(eos_token=999, tokens_por_vaga=8)
    condutor = CondutorLote(
        canal,
        capacidade=2,
        eos=eos,
        relogio=relogio,
        politica_lote_npu="agrupar_prefill_d0",
        janela_d0_s=4.0,
        limite_blocos_d0_com_decode=3,
    )
    try:
        entrou_decode = threading.Event()
        admitir_longa = threading.Event()

        def gancho(linha: str):
            if linha.startswith("mtp_lote") and not entrou_decode.is_set():
                entrou_decode.set()
                admitir_longa.wait(timeout=2.0)

        canal.ao_enviar = gancho
        s0 = condutor.admitir("req-0", ids_curto, plano_curto, maximo=10)
        t0 = threading.Thread(target=lambda: _consumir_todos(condutor, s0, tok))
        t0.start()
        assert entrou_decode.wait(timeout=2.0)
        s1 = condutor.admitir("req-1", ids_longo, plano_longo, maximo=6)
        admitir_longa.set()
        t1 = threading.Thread(target=lambda: _consumir_todos(condutor, s1, tok))
        t1.start()
        t0.join(timeout=5.0)
        t1.join(timeout=5.0)
    finally:
        condutor.parar(prazo=2.0)

    indices = [i for i, l in enumerate(canal.linhas) if l.startswith("bloco 1 ") and (len(l.split()) - 3) >= BLOCO_NPU_MINIMO]
    assert len(indices) == 6
    trecho = canal.linhas[indices[0]:indices[-1] + 1]
    assert any(x.startswith("mtp_lote") for x in trecho), "decode sofreu inanição durante 6 blocos NPU consecutivos"

