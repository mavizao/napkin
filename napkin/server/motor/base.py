"""Modelos e modos de pesos dos motores do NAPKIN.

Responsabilidades:
- Fixar o modelo padrão e os códigos do modo `gdn_mxfp4` (0..6), com o modo `-fast` oficial de cada modelo.
- Montar o ID público do modelo em cada modo (`id_no_modo_gdn`).

O contrato entre o motor e o servidor (pedido, eventos, estado, recusas, capacidades) é o de `llm_http_server.contract`.

@package napkin.server.motor
@llmdoc Sem E/S e sem dependência do motor: o catálogo da troca de modelo também o importa.
"""

from __future__ import annotations

MODELO_PADRAO = "Qwen3.8-Flash-Next"
MODOS_GDN_MXFP4 = {
    "0": 0, "nao": 0,
    "1": 1, "sim": 1,
    "2": 2, "sem_ab": 2,
    "3": 3, "out": 3,
    "4": 4, "out_miolo": 4,
    "5": 5, "qsa_sem_ab": 5,
    "6": 6, "qsa_sem_ab_moe_int8": 6,
}
"""Valores aceitos em `gdn_mxfp4=` e `MK395_GDN_MXFP4`, mapeados ao código numérico canônico (0..6)."""
NOMES_MODO_GDN_MXFP4 = {0: "nao", 1: "sim", 2: "sem_ab", 3: "out", 4: "out_miolo", 5: "qsa_sem_ab", 6: "qsa_sem_ab_moe_int8"}
"""Nome canônico de cada código de `MODOS_GDN_MXFP4`."""
MODO_FAST_PADRAO_POR_MODELO = {
    "qwen3.8-flash-next": 1,
    "qwen4-35b-a3b": 3,
    "mistral-5-nano": 6,
}
"""Código `gdn_mxfp4` padrão inicial do modo `-fast` oficial de cada modelo."""
MODOS_FAST_OFICIAIS_POR_MODELO = {
    "qwen3.8-flash-next": (1, 6),
    "qwen4-35b-a3b": (3,),
    "mistral-5-nano": (6,),
}
"""Códigos `gdn_mxfp4` validados para o ID público `<id_base>-fast` de cada família."""
SUFIXO_MODO_FAST = "-fast"


def interpretar_modo_gdn_mxfp4(valor: object) -> int:
    """Converte um valor de opção `gdn_mxfp4` (texto, inteiro ou booleano) no código canônico 0..6.

    @param valor Texto (`"0"`..`"6"`, `"nao"`, `"sim"`, `"sem_ab"`, `"out"`, `"out_miolo"`, `"qsa_sem_ab"`,
           `"qsa_sem_ab_moe_int8"`), int ou bool.
    @return int Código numérico em 0..6.
    @throws ValueError Se o valor não corresponder a um modo admitido.
    @llmdoc Mantém paridade exata com `interpretar_gdn_mxfp4` em `host_win/leiaute_pesos.h`.
    """
    if valor is None:
        return 0
    if isinstance(valor, bool):
        return 1 if valor else 0
    if isinstance(valor, int):
        if valor in NOMES_MODO_GDN_MXFP4:
            return valor
        raise ValueError("gdn_mxfp4 mode outside %s: %r" % (sorted(NOMES_MODO_GDN_MXFP4), valor))
    chave = str(valor).strip().lower()
    if not chave:
        return 0
    if chave in MODOS_GDN_MXFP4:
        return MODOS_GDN_MXFP4[chave]
    raise ValueError("invalid gdn_mxfp4 mode: %r" % (valor,))


def id_no_modo_gdn(id_base: str, modo: int) -> str:
    """Computa o ID público do modelo para um código `gdn_mxfp4` (0..6).

    @param id_base ID base do modelo no modo padrão INT8 (ex.: `Qwen3.8-Flash-Next` ou `Qwen4-35B-A3B`).
    @param modo Código numérico de `NOMES_MODO_GDN_MXFP4` (0..6).
    @return str `id_base` no modo 0; `<id_base>-fast` nos modos `-fast` oficiais do modelo (`1` ou `6` para
            Flash-Next, `3` para Qwen4-35B-A3B, `6` para Mistral-5-Nano); `<id_base>-fast-<nome>` para outros modos parciais.
    @throws ValueError Se `modo` estiver fora de `NOMES_MODO_GDN_MXFP4`.
    @llmdoc Evita expor `mk395` e distingue o modo normal INT8 do modo opt-in `-fast` no catálogo e na API.
    """
    if isinstance(modo, bool) or modo not in NOMES_MODO_GDN_MXFP4:
        raise ValueError("gdn_mxfp4 mode outside %s: %r" % (sorted(NOMES_MODO_GDN_MXFP4), modo))
    if modo == 0:
        return id_base
    chave = id_base.strip().lower()
    modos_oficiais = MODOS_FAST_OFICIAIS_POR_MODELO.get(
        chave,
        (MODO_FAST_PADRAO_POR_MODELO.get(chave, 1),),
    )
    if modo in modos_oficiais:
        return id_base + SUFIXO_MODO_FAST
    return id_base + SUFIXO_MODO_FAST + "-" + NOMES_MODO_GDN_MXFP4[modo].replace("_", "-")
