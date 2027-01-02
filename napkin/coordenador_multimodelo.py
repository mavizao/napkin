"""Coordenador de Co-Residência e Execução Simultânea Multi-Modelo (`128 GB`) do NAPKIN.

Responsabilidades:
- executar o Boot em 2 Fases para `N >= 1` modelos co-residentes:
  1) Fase 1: subir (ou reaproveitar) todos os processos `napkin-resident` isolados em
     `dados/residente/<modelo_id>.json`, com rollback limpo dos recém-subidos em caso de falha;
  2) Fase 2: medir a folga física real de GPU (`livre_GPU` pós-pesos) e de RAM do host (`memoria_host_livre`) após
     todos os pesos estarem alocados e particionar deterministicamente `orcamento_gpu_mb`, `orcamento_ram_gb`
     (ex.: degrau `64 GB` = `4,77 GiB` de BOs XRT por modelo em máquina de `128 GB` com 2 modelos),
     `lote_kv_paginas` e `quente_linhas`;
- gravar manifestos e configurações isoladas por modelo em `dados/motor/multimodelo/`, instanciar `N` objetos
  `MotorReal` no mesmo processo Python sem `BancadaOcupada` (cada um com `identificador_posse=<modelo_id>`) e montar o
  `MultiEngineRouter` com `N` `MultiplexedQueue(MotorReal)` e `ArbitroExecucaoGPU`;
- dar ao modelo que está sozinho a máquina inteira, dimensionado por `pacote.escolher_perfil`, e dividir a memória quando
  outro entra;
- carregar, trocar, redimensionar e descarregar modelos com o servidor no ar, a pedido da pessoa (`MultiEngineRouter`),
  oferecer os perfis de cada um (`perfis_catalogo`) e manter os leases refcounted `(PID, criacao_FILETIME)` de teto de potência `--eco-mode` (`< 40 W`).

@package napkin.coordenador_multimodelo
@llmdoc Todas as dependências de processo, memória física, moldes e fábrica de `MotorReal` são injetáveis para testes
        determinísticos em CPU sem tocar GPU nem processos reais do sistema. Identificadores 100% em português;
        mensagens para o usuário em inglês.
"""

from __future__ import annotations

import contextlib
from dataclasses import dataclass, replace
import ctypes
from functools import partial
import inspect
import json
import math
import os
from pathlib import Path
import re
import sys
import threading
import time
from typing import Any, Callable, Mapping, NamedTuple, Sequence

from llm_http_server.contract import Engine
from llm_http_server.core.queue import MultiplexedQueue
from llm_http_server.core.router_engine import GPUExecutionArbiter, ModelLoadError, MultiEngineRouter

from . import energia as modulo_energia
from . import pacote as modulo_pacote
from . import plataforma as modulo_plataforma
from . import residente as modulo_residente
from . import variantes
from .server import catalogo_modelos
from .server.motor.base import id_no_modo_gdn
from .server.motor.real import ErroResidente, MotorReal, conferir_perfis_vagas

GIB = 1 << 30
"""1 GiB em bytes."""

MIB = 1 << 20
"""1 MiB em bytes."""

DEGRAU_RAM_XRT_128_GB = 128
"""Degrau XRT completo (`>= 96 GiB` por modelo: `12,49 GiB` de BOs XRT no Qwen4)."""

DEGRAU_RAM_XRT_64_GB = 64
"""Degrau XRT intermediário (`56..96 GiB` por modelo: `4,77 GiB` de BOs XRT por modelo em host `128 GB` co-residente)."""


def validar_contrato_llm_http_server() -> None:
    """Confere antes de subir qualquer residente se o pacote `llm_http_server` carregado expõe as APIs exigidas pela v3.0.0.

    @return None
    @throws RuntimeError Se o `llm-http-server` instalado for anterior a `1.5.0` (sem `MultiEngineRouter(conflicts=...)`,
            `stop_loads`, `wait_for_change` ou `Engine.pending_work`).
    """
    faltando: list[str] = []
    try:
        params = inspect.signature(MultiEngineRouter.__init__).parameters
    except (TypeError, ValueError):
        params = {}
    if "conflicts" not in params:
        faltando.append("MultiEngineRouter(conflicts=...)")
    if not callable(getattr(MultiEngineRouter, "stop_loads", None)):
        faltando.append("MultiEngineRouter.stop_loads")
    if not callable(getattr(MultiEngineRouter, "wait_for_change", None)):
        faltando.append("MultiEngineRouter.wait_for_change")
    if not callable(getattr(Engine, "pending_work", None)):
        faltando.append("Engine.pending_work")
    if faltando:
        import llm_http_server

        ver_atual = getattr(llm_http_server, "__version__", "unknown")
        raise RuntimeError(
            f"NAPKIN 3.0.0 requires llm-http-server >= 1.5.0, but the active environment loaded "
            f"llm_http_server {ver_atual!r} missing {', '.join(faltando)}. "
            "Re-run the installer ('./installer/install.sh' on Linux or '.\\installer\\install.ps1' on Windows) "
            "to upgrade llm-http-server."
        )

DEGRAU_RAM_XRT_48_GB = 48
"""Degrau XRT compacto (`< 56 GiB` por modelo: `3,72 GiB` de BOs XRT por modelo para 3+ modelos ou RAM restrita)."""

BOS_XRT_GIB_POR_DEGRAU: dict[int, float] = {
    DEGRAU_RAM_XRT_128_GB: 12.49,
    DEGRAU_RAM_XRT_64_GB: 4.77,
    DEGRAU_RAM_XRT_48_GB: 3.72,
}
"""Consumo medido de BOs XRT fixados em RAM do host por degrau `orcamento_ram_gb` nos motores Qwen E3."""

RAM_SESSAO_QWEN_GIB = 1.1
"""RAM do host que a sessão dos motores Qwen gasta além dos BOs XRT (medida no Qwen4, no Windows: 1,04 a 1,13 GiB)."""

FOLGA_CARGA_SOB_DEMANDA_GIB = 1.0
"""Folga da previsão de uma carga ao lado de outros modelos sobre o plano feito depois dela: a RAM livre oscila enquanto os pesos carregam."""

PRAZO_MUDANCA_S = 120.0
"""Espera do encerramento pela carga ou descarga em curso: cobre a derrubada de um residente que não coopera."""

VALIDADE_PERFIS_S = 5.0
"""Por quanto tempo os perfis oferecidos valem sem medir a memória de novo (a medida custa um PowerShell no Windows)."""

MARGEM_GPU_SISTEMA_GIB = 1.5
"""Reserva mínima global de VRAM/UMA deixada livre após somar todas as arenas dos motores co-residentes."""

MARGEM_RAM_SISTEMA_GIB = 4.0
"""Reserva mínima global de RAM física deixada livre para o sistema operacional e o processo HTTP."""

FOLGA_EXIGENCIA_MOTOR_BYTES = 256 * MIB
"""Folga sobre `kv_modelo.exigencia_motor` do molde, para o que a sessão aloca antes da conferência do motor e não está lá."""

TOKENS_PASSO_VAGA = 8
"""Tokens de uma vaga no maior passo do decode (`TOKENS_PASSO_VAGA` de `servir_lote_justaposto.h`)."""

ALINHAMENTO_QUENTE_LINHAS = 4096
"""Múltiplo de alinhamento aplicado ao escalonar `quente_linhas` entre modelos co-residentes."""

QUENTE_LINHAS_MINIMO_ATIVO = 262144
"""Piso de linhas quentes mantido quando há folga para cache Engram na GPU em co-residência."""

RESERVA_SESSAO_ENGRAM_BYTES = 512 * MIB
"""Reserva de segurança da fatia GPU descontada antes de expandir `quente_linhas` e `lote_kv_paginas` acima do piso."""

MARGEM_DFLASH2_GPU_BYTES = 480 * MIB
"""Margem extra (`420 MiB + 4 × 12 MiB`) exigida em `orcamento_gpu_mb` para ativar `dflash2_pesos` nos Qwen."""


def _margem_dflash2_gpu_bytes(molde: Mapping[str, Any], vagas: int) -> int:
    """Retorna a reserva de VRAM exigida para habilitar o proponente DFlash2 do molde (`~1,55 GiB + N*80 MiB` no Glimmer 1.5).

    @param molde Molde `models/engines/<id>.json`.
    @param vagas Vagas ativas da sessão.
    @return int Bytes exigidos em GPU para pesos e anéis KV do DFlash2.
    """
    if molde.get("motor_nativo") == "glimmer15":
        return (1568 + max(1, int(vagas)) * 80) * MIB
    return MARGEM_DFLASH2_GPU_BYTES

NOME_ARQUIVO_LEASES_ECO = "energia-eco-leases.json"
"""Arquivo atômico em `dados/` com os leases `(PID, criacao_FILETIME)` ativos de `--eco-mode`."""


class ErroOrcamentoMultimodelo(RuntimeError):
    """A memória livre pós-pesos (GPU ou RAM) não comporta o conjunto de modelos co-residentes solicitado."""


@dataclass(frozen=True)
class EspecificacaoModeloPedido:
    """Especificação normalizada de um modelo pedido para carga.

    @llmdoc `modelo_id` é o identificador base do catálogo (`qwen4-35b-a3b`, `mistral-5-nano`, `qwen3.8-flash-next`);
            `api_id` é o ID público servido nas rotas HTTP (`Qwen4-35B-A3B-fast`, etc.). `kv_pool` e `conferir_memoria` só
            valem com o modelo sozinho: com outro ao lado, o pool sai da divisão da memória, que é sempre conferida.
    """

    modelo_id: str
    api_id: str
    rapido: bool = True
    gdn_mxfp4: int = 0
    vagas: int | None = None
    contexto: int | None = None
    kv_cache: str | None = None
    modo_eco: bool = False
    usar_yarn: bool = False
    kv_pool: int | None = None
    conferir_memoria: bool = True


@dataclass(frozen=True)
class PlanoModeloCoResidente:
    """Orçamento de um modelo carregado.

    @llmdoc `multi_residente` falso é o do modelo sozinho: o motor usa a máquina inteira, e os números de memória são a
            estimativa do molde, para as contas de um modelo que entre depois.
    """

    modelo_id: str
    api_id: str
    modo: str
    gdn_mxfp4: int
    vagas: int
    contexto: int
    kv_cache: str
    orcamento_gpu_mb: int
    orcamento_ram_gb: int
    bos_xrt_estimados_gib: float
    lote_kv_paginas: int | None
    quente_linhas: int | None
    multi_residente: bool
    registro_residente: Path


class MemoriaLivre(NamedTuple):
    """Memória livre agora, em bytes. `gpu_da_ram` é a parte de `gpu` que sai da mesma memória física contada em `ram`
    (GTT no Linux, memória compartilhada no Windows): quem usa uma gasta a outra."""

    gpu: int
    ram: int
    gpu_da_ram: int = 0

    def reservar(self, gpu: int, ram: int) -> MemoriaLivre:
        """Desconta uma reserva. A de GPU sai primeiro da memória só dela e depois da que divide com a RAM.

        @param gpu Bytes de GPU reservados.
        @param ram Bytes de RAM do host reservados.
        @return MemoriaLivre O que sobra.
        """
        da_ram = min(self.gpu_da_ram, max(0, gpu - (self.gpu - self.gpu_da_ram)))
        return MemoriaLivre(max(0, self.gpu - gpu), max(0, self.ram - da_ram - ram), self.gpu_da_ram - da_ram)


@dataclass(frozen=True)
class PlanoCoResidencia:
    """Resultado completo do planejamento de Fase 2 sobre a folga real medida pós-pesos."""

    livre_gpu_pos_pesos_bytes: int
    livre_ram_pos_pesos_bytes: int
    ram_total_host_gib: float
    modelos: tuple[PlanoModeloCoResidente, ...]


def normalizar_especificacao_modelo(
    item: str | EspecificacaoModeloPedido,
    *,
    rapido_padrao: bool = True,
    modo_eco_padrao: bool = False,
    kv_cache_padrao: str | None = None,
    vagas_padrao: int | None = None,
    contexto_padrao: int | None = None,
    usar_yarn_padrao: bool = False,
) -> EspecificacaoModeloPedido:
    """Converte um texto de CLI/API ou `EspecificacaoModeloPedido` na forma canônica do catálogo.

    @param item Nome/alias do modelo (ex.: `"qwen4-35b-a3b"`, `"Qwen4-35B-A3B-fast"`, `"mistral-5-nano"`) ou objeto.
    @param rapido_padrao Modo `--fast` padrão quando o texto não explicita normal vs `-fast`.
    @param modo_eco_padrao Flag `--eco-mode` padrão herdada da sessão.
    @param kv_cache_padrao Formato de KV cache preferido (`"fp8"` ou `"bf16"`), ou `None` para escolha automática.
    @param vagas_padrao Quantidade opcional de vagas (`--slots`) herdada da CLI.
    @param contexto_padrao Contexto por vaga (`--context`) opcional herdado da CLI.
    @param usar_yarn_padrao Flag `--yarn` padrão herdada da CLI.
    @return EspecificacaoModeloPedido Especificação validada contra `catalogo_modelos`.
    @throws ValueError Se o modelo não existir no catálogo.
    @llmdoc Mantém objetos `EspecificacaoModeloPedido` explícitos intocados e propaga `vagas`, `contexto` e `usar_yarn`
            quando `item` é fornecido como texto na CLI ou num pedido de carga. Com `--eco-mode`, o motor que
            não o aceita no modo Normal vira `-fast` mesmo pedido pelo id normal.
    """
    if isinstance(item, EspecificacaoModeloPedido):
        return item
    texto = str(item or "").strip()
    if not texto:
        raise ValueError("model identifier cannot be empty")
    texto_busca = texto
    entrada = catalogo_modelos.resolver_entrada_catalogo(texto_busca) or next(
        (m for m in catalogo_modelos.modelos_catalogo() if m["family"].lower() == texto_busca.lower()), None)
    if entrada is None:
        from . import lemonade as modulo_lemonade

        traduzido = modulo_lemonade.traduzir_identificador_lemonade(texto_busca)
        if traduzido is not None:
            texto_busca = traduzido
            entrada = catalogo_modelos.resolver_entrada_catalogo(texto_busca) or next(
                (m for m in catalogo_modelos.modelos_catalogo() if m["family"].lower() == texto_busca.lower()), None)
    if entrada is None:
        validos = ", ".join(m["id"] for m in catalogo_modelos.modelos_catalogo())
        raise ValueError(f"unknown model {texto!r}; available models: {validos}")
    from . import cli
    familia = str(entrada["family"])
    modelo_base = cli.modelo_por_id(entrada.get("base") or familia)
    texto_low = texto_busca.lower()
    explicitou_fast = texto_low.endswith("-fast") or entrada["gdn_mxfp4_mode"] != 0
    explicitou_id_exato_normal = (texto_busca == entrada["id"] and entrada["gdn_mxfp4_mode"] == 0)
    eco_so_fast = modo_eco_padrao and not cli.eco_aceita_modo_normal(modelo_base)
    usar_fast = explicitou_fast or eco_so_fast or (rapido_padrao and not explicitou_id_exato_normal)
    # O modo que o residente e o motor aceitam é o `fast_mode` do catálogo, o mesmo do `napkin resident --fast`.
    gdn = int(modelo_base["fast_mode"]) if usar_fast else 0
    id_base_api = entrada["id"][:-5] if entrada["id"].endswith("-fast") else entrada["id"]
    api_id = id_no_modo_gdn(id_base_api, gdn, entrada.get("base") or familia) if gdn != 0 else id_base_api
    return EspecificacaoModeloPedido(
        modelo_id=familia,
        api_id=api_id,
        rapido=gdn != 0,
        gdn_mxfp4=gdn,
        vagas=vagas_padrao,
        contexto=contexto_padrao,
        kv_cache=kv_cache_padrao,
        modo_eco=modo_eco_padrao,
        usar_yarn=bool(usar_yarn_padrao),
    )


def escolher_degrau_ram_xrt(num_modelos: int, ram_total_host_gib: float, livre_ram_pos_pesos_bytes: int) -> int:
    """Seleciona deterministicamente o degrau `orcamento_ram_gb` (`128`, `64` ou `48`) por modelo co-residente.

    @param num_modelos Quantidade de modelos co-residentes (`>= 1`).
    @param ram_total_host_gib RAM física total instalada no host em GiB (ex.: `128.0`).
    @param livre_ram_pos_pesos_bytes RAM física livre medida após a carga dos residentes, em bytes.
    @return int `128`, `64` ou `48`.
    @throws ValueError Se `num_modelos < 1`.
    @llmdoc Em máquina de `128 GB` com `2` modelos (`128 / 2 = 64 GiB` em `[56, 96)`), seleciona o degrau `64 GB`,
            reduzindo os BOs XRT fixados de cada motor Qwen de `12,49 GiB` para `4,77 GiB`; com `3+` modelos
            (`128 / 3 = 42,7 GiB < 56`), seleciona `48 GB` (`3,72 GiB` por modelo).
    """
    if num_modelos < 1:
        raise ValueError(f"num_modelos must be >= 1, got {num_modelos}")
    fatia_instalada = float(ram_total_host_gib) / float(num_modelos)
    livre_gib = max(0.0, (livre_ram_pos_pesos_bytes / GIB) - MARGEM_RAM_SISTEMA_GIB)
    fatia_livre = livre_gib / float(num_modelos)
    if num_modelos == 1 and fatia_instalada >= 96.0 and fatia_livre >= BOS_XRT_GIB_POR_DEGRAU[DEGRAU_RAM_XRT_128_GB]:
        return DEGRAU_RAM_XRT_128_GB
    if fatia_instalada >= 56.0 and fatia_livre >= BOS_XRT_GIB_POR_DEGRAU[DEGRAU_RAM_XRT_64_GB]:
        return DEGRAU_RAM_XRT_64_GB
    return DEGRAU_RAM_XRT_48_GB


def _custo_ram_host_modelo_gib(molde: dict[str, Any], degrau_ram: int, *, sem_npu: bool = False) -> float:
    """Calcula a RAM física do host exigida pela sessão do motor no degrau XRT escolhido.

    @param molde Molde `models/engines/<id>.json` do modelo.
    @param degrau_ram Degrau `orcamento_ram_gb` (`128`, `64` ou `48`).
    @param sem_npu Verdadeiro em modo `--no-npu` (sem BOs XRT fixados na RAM do host).
    @return float Consumo de RAM do host em GiB.
    """
    if molde.get("motor_nativo") == "mistral5":
        if sem_npu:
            return 0.9
        return max(float(v["host_gib"]) for v in molde["memoria"].values())
    kv_mod = molde.get("kv_modelo") or {}
    base_host = float(kv_mod.get("base_host_gib", 0.9))
    fora_dos_bos = RAM_SESSAO_QWEN_GIB if kv_mod.get("exigencia_motor") else 0.0
    if sem_npu:
        return round(max(base_host, fora_dos_bos), 2)
    return round(max(base_host, BOS_XRT_GIB_POR_DEGRAU[degrau_ram] + fora_dos_bos), 2)


class ContaGPU(NamedTuple):
    """Uma estimativa linear da memória de GPU de uma sessão: parte fixa e custo por token do pool KV, em bytes."""

    fixo: int
    por_token: float


def _contas_gpu(molde: dict[str, Any], vagas: int, contexto: int, kv_efetivo: str) -> list[ContaGPU]:
    """Contas de GPU que o orçamento de uma sessão precisa cobrir ao mesmo tempo, sem as linhas quentes.

    @param molde Molde com `kv_modelo`.
    @param vagas Vagas da sessão.
    @param contexto Contexto por vaga, que define a arena do prefill.
    @param kv_efetivo `"fp8"` ou `"bf16"`.
    @return list[ContaGPU] O consumo medido do molde e, nos Qwen, a exigência do motor.
    @llmdoc A exigência (`kv_modelo.exigencia_motor`) são as parcelas que `servir_lote_justaposto.h` soma antes de abrir,
            com `lote_kv_paginas` e `orcamento_gpu_mb`: `RESERVA_ENGRAM`, `fixosSemQuente` sem o DFlash2 e a arena do prefill,
            alocada antes da conferência. Mudar uma delas lá exige mudar o molde.
    """
    kv_mod = molde["kv_modelo"]
    bpt = int(kv_mod["bytes_por_token_fp8"] if kv_efetivo == "fp8" else kv_mod["bytes_por_token_bf16"])
    medido = math.ceil((float(kv_mod["base_gpu_gib"]) + vagas * float(kv_mod["por_vaga_gpu_gib"])) * GIB)
    contas = [ContaGPU(medido, bpt * float(kv_mod["fator_gpu_kv"]))]
    motor = kv_mod.get("exigencia_motor")
    if motor is not None:
        mib = motor["fixo_mib"] + vagas * motor["por_vaga_mib"] + motor["arena_prefill_mib"][str(contexto)]
        contas.append(ContaGPU(mib * MIB + FOLGA_EXIGENCIA_MOTOR_BYTES, float(bpt)))
    return contas


def _uso_gpu_bytes(contas: Sequence[ContaGPU], tokens_kv: int, bytes_quente: int = 0) -> int:
    """Maior das contas para um pool KV e um nível quente.

    @param contas Contas de `_contas_gpu`.
    @param tokens_kv Tokens do pool KV.
    @param bytes_quente Bytes das linhas quentes.
    @return int Bytes de GPU.
    """
    return max(c.fixo + math.ceil(tokens_kv * c.por_token) for c in contas) + bytes_quente


def _linhas_quentes(molde: dict[str, Any], vagas: int, contexto: int) -> tuple[int | None, int, int]:
    """Linhas quentes da tabela Engram de uma combinação.

    @param molde Molde do modelo.
    @param vagas Vagas da sessão.
    @param contexto Contexto por vaga.
    @return tuple `(linhas do molde, menor número que o motor aceita, bytes por linha)`; `(None, 0, 0)` sem Engram.
    @llmdoc O mínimo é o `minimo_engram` de `servir_lote_justaposto.h`, as linhas de um pedaço do prefill e de um passo de todas as
            vagas, arredondado para cima em ALINHAMENTO_QUENTE_LINHAS.
    """
    programa = (molde.get("programas") or {}).get(str(contexto)) or {}
    if "quente_linhas" not in programa:
        return None, 0, 0
    motor = molde["kv_modelo"]["exigencia_motor"]
    minimo = motor["cabecas_engram"] * (int(molde["lote"]["lote_pedaco_M8B"]) + vagas * TOKENS_PASSO_VAGA)
    piso = -(-minimo // ALINHAMENTO_QUENTE_LINHAS) * ALINHAMENTO_QUENTE_LINHAS
    return int(programa["quente_linhas"]), piso, int(motor["bytes_linha_quente"])


def _piso_gpu_bytes(molde: dict[str, Any], vagas: int, contexto: int, kv_efetivo: str) -> int:
    """Menor orçamento de GPU em que a combinação abre: o pool KV de um contexto e o mínimo de linhas quentes.

    @param molde Molde com `kv_modelo`.
    @param vagas Vagas da sessão.
    @param contexto Contexto por vaga.
    @param kv_efetivo `"fp8"` ou `"bf16"`.
    @return int Bytes de GPU.
    """
    _, piso_linhas, bytes_linha = _linhas_quentes(molde, vagas, contexto)
    return _uso_gpu_bytes(_contas_gpu(molde, vagas, contexto, kv_efetivo), contexto, piso_linhas * bytes_linha)


def _minimo_gpu_modelo_gib(
    molde: dict[str, Any],
    espec: EspecificacaoModeloPedido,
    kv_efetivo: str,
) -> tuple[float, int, int]:
    """Determina o piso mínimo de GPU (em GiB) e o menor par `(vagas, contexto)` elegível do modelo.

    @param molde Molde do modelo.
    @param espec Especificação pedida para o modelo.
    @param kv_efetivo `"fp8"` ou `"bf16"`.
    @return tuple[float, int, int] `(gpu_min_gib, vagas_min, contexto_min)`.
    @throws ErroOrcamentoMultimodelo Se o molde não oferecer nenhuma combinação compatível com o pedido.
    """
    pares = modulo_pacote.combinacoes_medidas(molde, kv_cache=kv_efetivo, incluir_yarn=espec.usar_yarn)
    filtrados = [
        (v, c) for v, c in pares
        if (espec.vagas is None or v == espec.vagas) and (espec.contexto is None or c == espec.contexto)
    ]
    if not filtrados:
        raise ErroOrcamentoMultimodelo(
            f"{espec.api_id}: no measured (slots, context) profile matches slots={espec.vagas}, "
            f"context={espec.contexto}, kv_cache={kv_efetivo}"
        )
    escolhas_ordenadas = sorted(filtrados, key=lambda par: (par[0], par[1]))
    v_min, c_min = escolhas_ordenadas[0]
    if molde.get("motor_nativo") != "mistral5" and isinstance(molde.get("kv_modelo"), dict):
        medida = modulo_pacote.memoria_combinacao(
            molde, v_min, c_min, kv_cache=kv_efetivo, kv_pool_tokens=c_min
        )
        if medida is None:
            raise ErroOrcamentoMultimodelo(f"{espec.api_id}: missing memory model for {v_min}x{c_min}")
        return max(float(medida["gpu_gib"]), _piso_gpu_bytes(molde, v_min, c_min, kv_efetivo) / GIB), v_min, c_min
    medida = modulo_pacote.memoria_combinacao(molde, v_min, c_min, kv_cache=kv_efetivo)
    if medida is None:
        raise ErroOrcamentoMultimodelo(f"{espec.api_id}: missing memory model for {v_min}x{c_min}")
    return float(medida["gpu_gib"]), v_min, c_min


def _dimensionar_modelo_no_orcamento_gpu(
    molde: dict[str, Any],
    espec: EspecificacaoModeloPedido,
    kv_efetivo: str,
    orcamento_gpu_bytes: int,
    num_modelos: int,
) -> tuple[int, int, int | None, int | None]:
    """Escolhe `(vagas, contexto, lote_kv_paginas, quente_linhas)` cabendo estritamente em `orcamento_gpu_bytes`.

    @param molde Molde do modelo.
    @param espec Especificação pedida.
    @param kv_efetivo `"fp8"` ou `"bf16"`.
    @param orcamento_gpu_bytes Fatia de VRAM/UMA atribuída a este modelo em bytes.
    @param num_modelos Total de modelos no dimensionamento (`>= 1`; `>= 2` em co-residência).
    @return tuple `(vagas, contexto, lote_kv_paginas, quente_linhas)`.
    @throws ErroOrcamentoMultimodelo Se nenhuma combinação couber na fatia atribuída.
    @llmdoc Limita o teto de tokens do pool KV a `vagas * contexto` (nunca `max(vagas*contexto, 2M)`) e desconta da
            folga `quente_final` + reserva de sessão/Engram ANTES de expandir `lote_kv_paginas` acima do piso
            `contexto`, garantindo `fixo + kv_pool + quente_final <= orcamento_gpu_bytes`.
    """
    orc_gib = orcamento_gpu_bytes / GIB
    eh_mistral5 = molde.get("motor_nativo") == "mistral5"
    pares = modulo_pacote.combinacoes_medidas(molde, kv_cache=kv_efetivo, incluir_yarn=espec.usar_yarn)
    candidatos = [
        (v, c) for v, c in pares
        if (espec.vagas is None or v == espec.vagas) and (espec.contexto is None or c == espec.contexto)
    ]
    if espec.vagas is None and num_modelos >= 2:
        # Em co-residência prioriza 2 ou 1 vagas com contexto amplo antes de 4 vagas, salvo pedido explícito.
        preferencia_vagas = {2: 0, 1: 1, 4: 2}
        candidatos.sort(key=lambda vc: (preferencia_vagas.get(vc[0], 3), -vc[1]))
    else:
        candidatos.sort(key=lambda vc: (-vc[0], -vc[1]))

    if eh_mistral5:
        for vagas, contexto in candidatos:
            med = modulo_pacote.memoria_combinacao(molde, vagas, contexto, kv_cache=kv_efetivo)
            if med is not None and float(med["gpu_gib"]) <= orc_gib + 1e-6:
                return vagas, contexto, None, None
        raise ErroOrcamentoMultimodelo(
            f"{espec.api_id}: allocated GPU budget {orc_gib:.2f} GiB cannot fit any Mistral 5 profile"
        )

    kv_mod = molde.get("kv_modelo")
    if not isinstance(kv_mod, dict):
        for vagas, contexto in candidatos:
            med = modulo_pacote.memoria_combinacao(molde, vagas, contexto, kv_cache=kv_efetivo)
            if med is not None and float(med["gpu_gib"]) <= orc_gib + 1e-6:
                prog = (molde.get("programas") or {}).get(str(contexto)) or {}
                ql = int(prog["quente_linhas"]) if "quente_linhas" in prog else None
                return vagas, contexto, None, ql
        raise ErroOrcamentoMultimodelo(f"{espec.api_id}: allocated GPU budget {orc_gib:.2f} GiB is insufficient")

    for vagas_f, contexto_f in candidatos:
        piso_bytes = _piso_gpu_bytes(molde, vagas_f, contexto_f, kv_efetivo)
        if piso_bytes <= orcamento_gpu_bytes:
            break
    else:
        raise ErroOrcamentoMultimodelo(
            f"{espec.api_id}: allocated GPU budget {orc_gib:.2f} GiB cannot fit base arena + minimum KV context"
        )
    contas = _contas_gpu(molde, vagas_f, contexto_f, kv_efetivo)
    quente_molde, piso_quente_linhas, bytes_linha = _linhas_quentes(molde, vagas_f, contexto_f)
    reserva_sessao = RESERVA_SESSAO_ENGRAM_BYTES
    if molde.get("motor_nativo") == "glimmer15" and molde.get("dflash2"):
        margem_df2 = _margem_dflash2_gpu_bytes(molde, vagas_f)
        if orcamento_gpu_bytes >= piso_bytes + reserva_sessao + margem_df2:
            reserva_sessao += margem_df2
    orc_dinamico_bytes = max(piso_bytes, orcamento_gpu_bytes - reserva_sessao)

    if num_modelos > 1:
        teto_tokens_pool = vagas_f * contexto_f
    else:
        padrao_fp8 = int(kv_mod.get("pool_padrao_tokens_fp8") or (vagas_f * contexto_f))
        teto_tokens_pool = min(vagas_f * contexto_f, max(contexto_f, padrao_fp8))

    quente_final: int | None = None
    if quente_molde is not None:
        alvo_tokens_kv = max(contexto_f, min(teto_tokens_pool, vagas_f * 65536))
        folga_engram = max(0, orc_dinamico_bytes - _uso_gpu_bytes(contas, alvo_tokens_kv))
        teto_quente = (
            quente_molde
            if num_modelos == 1
            else min(quente_molde, max(QUENTE_LINHAS_MINIMO_ATIVO, quente_molde // num_modelos))
        )
        bruto = min(teto_quente, folga_engram // bytes_linha)
        alinhado = (bruto // ALINHAMENTO_QUENTE_LINHAS) * ALINHAMENTO_QUENTE_LINHAS
        quente_final = alinhado if alinhado >= QUENTE_LINHAS_MINIMO_ATIVO else piso_quente_linhas

    quente_bytes = (quente_final or 0) * bytes_linha
    tokens_brutos = int(min((orc_dinamico_bytes - quente_bytes - c.fixo) // c.por_token for c in contas))
    tokens_alinhados = (tokens_brutos // 16) * 16
    while tokens_alinhados > contexto_f and _uso_gpu_bytes(contas, tokens_alinhados, quente_bytes) > orc_dinamico_bytes:
        tokens_alinhados -= 16
    tokens_pool = max(contexto_f, min(teto_tokens_pool, tokens_alinhados, 262143 * 16))
    lote_kv_paginas = max(256, min(262143, tokens_pool // 16))
    return vagas_f, contexto_f, lote_kv_paginas, quente_final


def _teto_util_gpu_modelo_gib(
    molde: dict[str, Any],
    espec: EspecificacaoModeloPedido,
    kv_efetivo: str,
    num_modelos: int,
) -> float:
    """Teto físico útil de VRAM/UMA aproveitado pelo modelo, preservando a folga excedente para outros modelos.

    @param molde Molde do modelo.
    @param espec Especificação pedida.
    @param kv_efetivo `"fp8"` ou `"bf16"`.
    @param num_modelos Quantidade de modelos co-residentes.
    @return float Teto útil em GiB.
    """
    eh_mistral5 = molde.get("motor_nativo") == "mistral5"
    pares = modulo_pacote.combinacoes_medidas(molde, kv_cache=kv_efetivo, incluir_yarn=espec.usar_yarn)
    filtrados = [
        (v, c) for v, c in pares
        if (espec.vagas is None or v == espec.vagas) and (espec.contexto is None or c == espec.contexto)
    ]
    if eh_mistral5:
        alvos = ([(v, c) for v, c in filtrados if v <= 2] or filtrados) if (num_modelos >= 2 and espec.vagas is None) else filtrados
        valores = [
            float(m["gpu_gib"])
            for v, c in alvos
            if (m := modulo_pacote.memoria_combinacao(molde, v, c, kv_cache=kv_efetivo)) is not None
        ]
        return (max(valores) if valores else 12.0) + 0.25

    kv_mod = molde.get("kv_modelo")
    if not isinstance(kv_mod, dict):
        valores = [
            float(m["gpu_gib"])
            for v, c in filtrados
            if (m := modulo_pacote.memoria_combinacao(molde, v, c, kv_cache=kv_efetivo)) is not None
        ]
        return (max(valores) if valores else 20.0) + 0.5

    vagas_alvo = espec.vagas if espec.vagas is not None else (2 if num_modelos >= 2 else int(molde.get("vagas_padrao", 4)))
    ctx_alvo = espec.contexto if espec.contexto is not None else (131072 if num_modelos >= 2 else 262144)
    contas = _contas_gpu(molde, vagas_alvo, ctx_alvo, kv_efetivo)
    quente_molde, _, bytes_linha = _linhas_quentes(molde, vagas_alvo, ctx_alvo)
    reserva_extra_df2 = (
        max(GIB, _margem_dflash2_gpu_bytes(molde, vagas_alvo) + RESERVA_SESSAO_ENGRAM_BYTES)
        if molde.get("dflash2")
        else (GIB // 2)
    )
    extra_b = (quente_molde or 0) // num_modelos * bytes_linha + reserva_extra_df2
    tokens = vagas_alvo * ctx_alvo
    teto_b = _uso_gpu_bytes(contas, tokens, extra_b)
    # O dimensionamento escolhe o maior contexto cujo piso cabe no teto, e o pool precisa comportar um inteiro dele.
    maior = max((c for v, c in filtrados if v == vagas_alvo and _piso_gpu_bytes(molde, v, c, kv_efetivo) <= teto_b),
                default=ctx_alvo)
    teto_b = max(teto_b, _uso_gpu_bytes(contas, max(tokens, maior), extra_b))
    if molde.get("motor_nativo") != "glimmer15":
        return round(teto_b / GIB, 2)
    # O teto maior pode liberar um contexto maior, que precisa caber com a reserva do DFlash2: sem ela o rascunhador não liga.
    for contexto in sorted(c for v, c in filtrados if v == vagas_alvo):
        piso_b = _piso_gpu_bytes(molde, vagas_alvo, contexto, kv_efetivo)
        if piso_b <= teto_b:
            teto_b = max(teto_b, piso_b + extra_b)
    return math.ceil(teto_b / MIB) * MIB / GIB


def planejar_particao_pos_pesos(
    especificacoes: Sequence[EspecificacaoModeloPedido],
    moldes_por_modelo: Mapping[str, dict[str, Any]],
    *,
    livre_gpu_pos_pesos_bytes: int,
    livre_ram_pos_pesos_bytes: int,
    ram_total_host_gib: float,
    pasta_dados_residente: Path,
    margem_gpu_gib: float = MARGEM_GPU_SISTEMA_GIB,
    margem_ram_gib: float = MARGEM_RAM_SISTEMA_GIB,
    forcar_multi_residente: bool = False,
    gpu_livre_da_ram_bytes: int = 0,
    degrau_ram_maximo: int = DEGRAU_RAM_XRT_128_GB,
    sem_npu: bool = False,
) -> PlanoCoResidencia:
    """Particiona deterministicamente GPU, RAM/BOs XRT, `lote_kv_paginas` e `quente_linhas` na Fase 2 do boot.

    @param especificacoes Modelos co-residentes já carregados na Fase 1.
    @param moldes_por_modelo Mapa `modelo_id -> molde` (`models/engines/<id>.json`).
    @param livre_gpu_pos_pesos_bytes VRAM/UMA livre real medida após todos os residentes carregarem os pesos.
    @param livre_ram_pos_pesos_bytes RAM física livre real medida após todos os residentes carregarem os pesos.
    @param ram_total_host_gib RAM física total instalada no host em GiB (ex.: `128.0`).
    @param pasta_dados_residente Pasta `dados/residente` onde vivem os `<modelo_id>.json`.
    @param margem_gpu_gib Margem global de segurança de GPU em GiB.
    @param margem_ram_gib Margem global de segurança de RAM em GiB.
    @param forcar_multi_residente Verdadeiro para ativar `multi_residente=1` mesmo com 1 modelo na lista (há outro fora dela).
    @param gpu_livre_da_ram_bytes Parte de `livre_gpu_pos_pesos_bytes` que sai da RAM livre (`MemoriaLivre.gpu_da_ram`): o
           orçamento de GPU só a usa até onde a RAM das sessões e a margem deixam.
    @param degrau_ram_maximo Maior degrau `orcamento_ram_gb` permitido, quando há outros modelos residentes fora da lista.
    @return PlanoCoResidencia Plano validado pronto para instanciar os `MotorReal`.
    @throws ValueError Lista vazia; ErroOrcamentoMultimodelo se GPU ou RAM pós-pesos forem insuficientes.
    """
    if not especificacoes:
        raise ValueError("planejar_particao_pos_pesos requires at least one model specification")
    n_modelos = len(especificacoes)
    degrau_ram = min(degrau_ram_maximo,
                     escolher_degrau_ram_xrt(n_modelos, ram_total_host_gib, livre_ram_pos_pesos_bytes))
    orc_ram_util_gib = (livre_ram_pos_pesos_bytes / GIB) - float(margem_ram_gib)

    custos_ram = [_custo_ram_host_modelo_gib(moldes_por_modelo[e.modelo_id], degrau_ram, sem_npu=sem_npu) for e in especificacoes]
    if sum(custos_ram) > orc_ram_util_gib + 1e-6 and degrau_ram > DEGRAU_RAM_XRT_48_GB:
        degrau_ram = DEGRAU_RAM_XRT_48_GB
        custos_ram = [_custo_ram_host_modelo_gib(moldes_por_modelo[e.modelo_id], degrau_ram, sem_npu=sem_npu) for e in especificacoes]
    if sum(custos_ram) > orc_ram_util_gib + 1e-6:
        raise ErroOrcamentoMultimodelo(
            f"post-weights free host RAM ({livre_ram_pos_pesos_bytes / GIB:.2f} GiB, usable {max(0.0, orc_ram_util_gib):.2f} GiB "
            f"after {margem_ram_gib:.1f} GiB reserve) cannot fit XRT/session buffers for {n_modelos} co-resident model(s) "
            f"(requires {sum(custos_ram):.2f} GiB at {degrau_ram} GB step)"
        )

    def orcamento_gpu(custos: Sequence[float]) -> int:
        so_da_gpu = livre_gpu_pos_pesos_bytes - gpu_livre_da_ram_bytes
        sobra_ram = int((orc_ram_util_gib - sum(custos)) * GIB)
        return int(min(livre_gpu_pos_pesos_bytes - float(margem_gpu_gib) * GIB,
                       so_da_gpu + min(gpu_livre_da_ram_bytes, sobra_ram)))

    orc_gpu_util_bytes = orcamento_gpu(custos_ram)
    if orc_gpu_util_bytes <= 0:
        raise ErroOrcamentoMultimodelo(
            f"post-weights free GPU memory ({livre_gpu_pos_pesos_bytes / GIB:.2f} GiB) leaves no room above the "
            f"{margem_gpu_gib:.2f} GiB system reserve"
        )

    multi_flag = bool(n_modelos > 1 or forcar_multi_residente)
    n_dimensionamento = max(2 if multi_flag else 1, n_modelos)

    kvs_efetivos: list[str] = []
    pisos_gpu_bytes: list[int] = []
    pesos_excedente: list[float] = []
    for espec in especificacoes:
        molde = moldes_por_modelo[espec.modelo_id]
        suportados = modulo_pacote.kv_caches_suportados(molde)
        if espec.kv_cache is not None:
            if espec.kv_cache not in suportados:
                raise ErroOrcamentoMultimodelo(
                    f"{espec.api_id}: requested kv_cache={espec.kv_cache!r} not in supported {suportados}"
                )
            kv_ef = espec.kv_cache
        else:
            # Em co-residência (`multi_residente`), prefere FP8 KV para dobrar a folga na memória unificada.
            kv_ef = "fp8" if (multi_flag and "fp8" in suportados) else modulo_pacote.kv_cache_padrao(molde)
        kvs_efetivos.append(kv_ef)
        piso_gib, _, _ = _minimo_gpu_modelo_gib(molde, espec, kv_ef)
        pisos_gpu_bytes.append(int(piso_gib * GIB) + (16 * MIB))
        kv_mod = molde.get("kv_modelo")
        bpt_peso = float(kv_mod["bytes_por_token_fp8"]) if isinstance(kv_mod, dict) else 6144.0
        pesos_excedente.append(max(1.0, bpt_peso))

    soma_pisos = sum(pisos_gpu_bytes)
    if soma_pisos > orc_gpu_util_bytes and gpu_livre_da_ram_bytes and degrau_ram > DEGRAU_RAM_XRT_48_GB:
        degrau_ram = DEGRAU_RAM_XRT_48_GB
        custos_ram = [_custo_ram_host_modelo_gib(moldes_por_modelo[e.modelo_id], degrau_ram, sem_npu=sem_npu) for e in especificacoes]
        orc_gpu_util_bytes = orcamento_gpu(custos_ram)
    if soma_pisos > orc_gpu_util_bytes:
        raise ErroOrcamentoMultimodelo(
            f"post-weights usable GPU memory ({orc_gpu_util_bytes / GIB:.2f} GiB after {margem_gpu_gib:.1f} GiB reserve) "
            f"is smaller than the minimum execution arenas of {', '.join(e.api_id for e in especificacoes)} "
            f"({soma_pisos / GIB:.2f} GiB required)"
        )

    tetos_bytes = [
        int(_teto_util_gpu_modelo_gib(moldes_por_modelo[esp.modelo_id], esp, kv_ef, n_dimensionamento) * GIB)
        for esp, kv_ef in zip(especificacoes, kvs_efetivos)
    ]
    excedente_bytes = orc_gpu_util_bytes - soma_pisos
    soma_pesos = sum(pesos_excedente)
    fatias_bytes: list[int] = []
    distribuido = 0
    for idx, piso_b in enumerate(pisos_gpu_bytes):
        if idx == n_modelos - 1:
            extra = max(0, excedente_bytes - distribuido)
        else:
            extra = int(excedente_bytes * (pesos_excedente[idx] / soma_pesos))
            distribuido += extra
        teto_b = max(piso_b, tetos_bytes[idx])
        fatias_bytes.append(min(piso_b + extra, teto_b))

    planos: list[PlanoModeloCoResidente] = []
    for espec, kv_ef, fatia_b, custo_ram_gib in zip(especificacoes, kvs_efetivos, fatias_bytes, custos_ram):
        molde = moldes_por_modelo[espec.modelo_id]
        orc_gpu_mb = max(1, fatia_b // MIB)
        vagas_f, contexto_f, kv_paginas, quente_f = _dimensionar_modelo_no_orcamento_gpu(
            molde, espec, kv_ef, orc_gpu_mb * MIB, n_dimensionamento
        )
        planos.append(
            PlanoModeloCoResidente(
                modelo_id=espec.modelo_id,
                api_id=espec.api_id,
                modo="fast" if espec.gdn_mxfp4 != 0 else "normal",
                gdn_mxfp4=espec.gdn_mxfp4,
                vagas=vagas_f,
                contexto=contexto_f,
                kv_cache=kv_ef,
                orcamento_gpu_mb=orc_gpu_mb,
                orcamento_ram_gb=degrau_ram,
                bos_xrt_estimados_gib=custo_ram_gib,
                lote_kv_paginas=kv_paginas,
                quente_linhas=quente_f,
                multi_residente=multi_flag,
                registro_residente=modulo_residente.caminho_registro_modelo(pasta_dados_residente, espec.modelo_id),
            )
        )

    return PlanoCoResidencia(
        livre_gpu_pos_pesos_bytes=int(livre_gpu_pos_pesos_bytes),
        livre_ram_pos_pesos_bytes=int(livre_ram_pos_pesos_bytes),
        ram_total_host_gib=float(ram_total_host_gib),
        modelos=tuple(planos),
    )


class GerenciadorLeasesEnergia:
    """Controle refcounted em memória por `(PID, criacao_FILETIME)` da verificação somente-leitura do `--eco-mode` (`<= 40 W`).

    @llmdoc Verifica uma vez na transição `0 -> 1` lease vivo que o sistema está `<= 40 W` / em plano de economia, sem
            gravar arquivos em disco nem alterar configurações de potência do usuário.
    """

    def __init__(
        self,
        pasta_dados: Path,
        *,
        aplicador: Callable[[Path, int], int | None] | None = None,
        restaurador: Callable[[Path], bool] | None = None,
        leitor_identidade_pid: Callable[[int], dict[str, int]] | None = None,
    ) -> None:
        """Inicializa o gerenciador em memória sobre `pasta_dados`.

        @param pasta_dados Pasta `dados/` ou `dados/residente/`.
        @param aplicador Função `(pasta_dados, watts) -> watts_verificados | None` (padrão `energia.aplicar_limite_potencia_eco`, somente-leitura).
        @param restaurador Função `(pasta_dados) -> bool` (padrão `energia.restaurar_potencia_eco`, no-op `False`).
        @param leitor_identidade_pid Função `(pid) -> {"PID", "criacao_FILETIME"}` (padrão `residente.obter_identidade_pid`).
        """
        base = pasta_dados.parent if pasta_dados.name == "residente" else pasta_dados
        self.pasta_dados = base
        self.caminho_leases = base / NOME_ARQUIVO_LEASES_ECO
        self._aplicador = aplicador or modulo_energia.aplicar_limite_potencia_eco
        self._restaurador = restaurador or modulo_energia.restaurar_potencia_eco
        self._leitor_identidade = leitor_identidade_pid or modulo_residente.obter_identidade_pid
        self._trava = threading.RLock()
        self._id_instancia = modulo_energia.gerar_id_instancia_lease_eco()
        self._watts_ativos: int | None = None
        self._verificado_pre_subida = False
        self._aplicou_pre_subida_no_host = False
        self._criou_guarda_pre_subida = False
        self._registrou_detentor_disco = False
        self._leases_memoria: list[dict[str, Any]] = []

    def _chamar_aplicador(self, watts: int, *, aplicar_no_host: bool = False) -> int | None:
        """Invoca `_aplicador`, repassando `aplicar_no_host` quando suportado pela assinatura da função."""
        try:
            params = inspect.signature(self._aplicador).parameters
            aceita_kw = "aplicar_no_host" in params or any(
                p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()
            )
        except (TypeError, ValueError):
            aceita_kw = False
        if aceita_kw:
            return self._aplicador(self.pasta_dados, int(watts), aplicar_no_host=bool(aplicar_no_host))
        return self._aplicador(self.pasta_dados, int(watts))

    def _identidade_ainda_viva(self, pid: int, filetime: int) -> bool:
        """Confere se `(pid, filetime)` continua vivo sem reciclagem de PID."""
        try:
            atual = self._leitor_identidade(int(pid))
        except OSError:
            return False
        return int(atual.get("PID", -1)) == int(pid) and int(atual.get("criacao_FILETIME", -1)) == int(filetime)

    def _podar_mortos_locked(self) -> tuple[list[dict[str, Any]], bool]:
        """Remove leases em memória cujos processos `(PID, criacao_FILETIME)` já encerraram.

        @return tuple `(leases_vivos, havia_algum_antes)`.
        """
        havia_antes = bool(self._leases_memoria)
        self._leases_memoria = [
            item for item in self._leases_memoria
            if isinstance(item.get("PID"), int)
            and isinstance(item.get("criacao_FILETIME"), int)
            and self._identidade_ainda_viva(item["PID"], item["criacao_FILETIME"])
        ]
        return list(self._leases_memoria), havia_antes

    def leases_ativos(self) -> list[dict[str, Any]]:
        """Devolve os leases `(PID, criacao_FILETIME, modelo)` atualmente vivos."""
        with self._trava:
            vivos, _ = self._podar_mortos_locked()
            return [dict(x) for x in vivos]

    def verificar_subida_eco(
        self,
        watts: int = modulo_energia.LIMITE_POTENCIA_ECO_W,
        *,
        aplicar_no_host: bool = False,
    ) -> int | None:
        """Valida `<= 40 W` (ou aplica o perfil eco no SO com `aplicar_no_host=True`) antes de carregar o residente.

        @param watts Limite máximo aceito em Watts (`40 W` padrão).
        @param aplicar_no_host Verdadeiro quando `--apply-system-power` foi solicitado.
        @return int | None Watts verificados/aplicados no hardware, ou `None` quando confirmado pelo plano de economia do SO.
        @throws RuntimeError Se a verificação ou aplicação no SO cancelar com `SystemExit`.
        """
        with self._trava:
            vivos, _ = self._podar_mortos_locked()
            if not vivos and not self._verificado_pre_subida:
                if aplicar_no_host:
                    modulo_energia.registrar_detentor_lease_eco(self.pasta_dados, self._id_instancia)
                    self._registrou_detentor_disco = True
                try:
                    self._watts_ativos = self._chamar_aplicador(int(watts), aplicar_no_host=bool(aplicar_no_host))
                except SystemExit as erro:
                    if self._registrou_detentor_disco:
                        modulo_energia.remover_detentor_lease_eco(self.pasta_dados, self._id_instancia)
                        self._registrou_detentor_disco = False
                    raise RuntimeError(str(erro) or "eco-mode power verification failed") from None
                except BaseException:
                    if self._registrou_detentor_disco:
                        modulo_energia.remover_detentor_lease_eco(self.pasta_dados, self._id_instancia)
                        self._registrou_detentor_disco = False
                    raise
                self._verificado_pre_subida = True
                self._aplicou_pre_subida_no_host = bool(aplicar_no_host)
            return self._watts_ativos

    def limpar_pre_subida_eco(self) -> None:
        """Encerra a janela de pré-subida e restaura a energia do SO caso a carga tenha falhado sem nenhum detentor eco vivo."""
        with self._trava:
            vivos, _ = self._podar_mortos_locked()
            if not vivos and self._registrou_detentor_disco:
                modulo_energia.remover_detentor_lease_eco(self.pasta_dados, self._id_instancia)
                self._registrou_detentor_disco = False
            outro_eco_vivo = (
                modulo_energia.algum_detentor_eco_externo_vivo(
                    self.pasta_dados, ignorar_instancia=self._id_instancia
                )
                if (self._aplicou_pre_subida_no_host and not vivos)
                else False
            )
            precisa_restaurar = (
                self._aplicou_pre_subida_no_host
                and not vivos
                and not outro_eco_vivo
            )
            self._verificado_pre_subida = False
            self._aplicou_pre_subida_no_host = False
            self._criou_guarda_pre_subida = False
            if precisa_restaurar:
                self._watts_ativos = None
                try:
                    self._restaurador(self.pasta_dados)
                except SystemExit as erro:
                    raise RuntimeError(str(erro) or "failed during eco pre-load power rollback") from None

    def adquirir_lease(
        self,
        modelo_id: str,
        identidade: Mapping[str, int],
        *,
        watts: int = modulo_energia.LIMITE_POTENCIA_ECO_W,
        aplicar_no_host: bool = False,
    ) -> int | None:
        """Registra um lease `(PID, criacao_FILETIME)` para `modelo_id` e valida/aplica o teto eco (`<= 40 W`) em `0 -> 1`.

        @param modelo_id Identificador do modelo residente.
        @param identidade Par `{"PID": int, "criacao_FILETIME": int}` do processo residente.
        @param watts Limite máximo aceito em Watts (`40 W` padrão).
        @param aplicar_no_host Verdadeiro quando `--apply-system-power` foi solicitado.
        @return int | None Watts verificados no hardware, ou `None` quando confirmado pelo plano de economia do SO.
        """
        pid = int(identidade["PID"])
        ft = int(identidade["criacao_FILETIME"])
        with self._trava:
            vivos, _ = self._podar_mortos_locked()
            estava_vazio = len(vivos) == 0
            vivos = [
                x for x in vivos
                if not (x.get("modelo") == modelo_id or (x.get("PID") == pid and x.get("criacao_FILETIME") == ft))
            ]
            if aplicar_no_host and not self._registrou_detentor_disco:
                modulo_energia.registrar_detentor_lease_eco(self.pasta_dados, self._id_instancia)
                self._registrou_detentor_disco = True
            if estava_vazio and not self._verificado_pre_subida:
                try:
                    self._watts_ativos = self._chamar_aplicador(int(watts), aplicar_no_host=bool(aplicar_no_host))
                except SystemExit as erro:
                    if not vivos and self._registrou_detentor_disco:
                        modulo_energia.remover_detentor_lease_eco(self.pasta_dados, self._id_instancia)
                        self._registrou_detentor_disco = False
                    raise RuntimeError(str(erro) or "eco-mode power verification failed") from None
                except BaseException:
                    if not vivos and self._registrou_detentor_disco:
                        modulo_energia.remover_detentor_lease_eco(self.pasta_dados, self._id_instancia)
                        self._registrou_detentor_disco = False
                    raise
            self._verificado_pre_subida = False
            self._aplicou_pre_subida_no_host = False
            self._criou_guarda_pre_subida = False
            vivos.append({"modelo": str(modelo_id), "PID": pid, "criacao_FILETIME": ft, "watts": int(watts)})
            self._leases_memoria = vivos
            return self._watts_ativos

    def liberar_lease(
        self,
        modelo_id: str | None = None,
        identidade: Mapping[str, int] | None = None,
    ) -> bool:
        """Libera o lease em memória de `modelo_id`/`identidade` e invoca `_restaurador` apenas quando restarem 0 vivos.

        @param modelo_id Identificador opcional do modelo cujo residente parou.
        @param identidade Par opcional `{"PID": int, "criacao_FILETIME": int}` a remover.
        @return bool Resultado de `_restaurador` na transição `N -> 0` (`False` por padrão, já que o NAPKIN é somente-leitura).
        """
        with self._trava:
            vivos, havia_antes = self._podar_mortos_locked()
            tinha_vivos = len(vivos) > 0
            filtrados: list[dict[str, Any]] = []
            for item in vivos:
                bate_modelo = modelo_id is not None and str(item.get("modelo")).lower() == str(modelo_id).lower()
                bate_ident = (
                    identidade is not None
                    and int(item.get("PID", -1)) == int(identidade["PID"])
                    and int(item.get("criacao_FILETIME", -1)) == int(identidade["criacao_FILETIME"])
                )
                if not (bate_modelo or bate_ident):
                    filtrados.append(item)
            self._leases_memoria = filtrados
            if not filtrados and self._registrou_detentor_disco:
                modulo_energia.remover_detentor_lease_eco(self.pasta_dados, self._id_instancia)
                self._registrou_detentor_disco = False
            if not filtrados and (tinha_vivos or havia_antes):
                self._watts_ativos = None
                self._verificado_pre_subida = False
                if modulo_energia.algum_detentor_eco_externo_vivo(
                    self.pasta_dados, ignorar_instancia=self._id_instancia
                ):
                    return False
                try:
                    return bool(self._restaurador(self.pasta_dados))
                except SystemExit as erro:
                    raise RuntimeError(str(erro) or "failed during eco lease cleanup") from None
            return False


def _orcamento_comporta_dflash2(molde: dict[str, Any], plano: PlanoModeloCoResidente) -> bool:
    """Verifica se `plano.orcamento_gpu_mb * MIB` comporta os `~480 MiB` extras do proponente DFlash2.

    @param molde Molde `models/engines/<id>.json`.
    @param plano Plano calculado para o modelo co-residente.
    @return bool Verdadeiro quando `fixo + kv_pool + quente_linhas + 480 MiB <= orcamento_gpu_mb * MIB`.
    @llmdoc Alinhado com `pacote._deve_habilitar_dflash2_perfil` e `servir_lote_justaposto.h` (`420 + N*12 MiB`),
            habilitando `dflash2_pesos` em `1`, `2` ou `4` vagas sempre que a fatia atribuída tiver a margem necessária.
    """
    orc_bytes = int(plano.orcamento_gpu_mb) * MIB
    if isinstance(molde.get("kv_modelo"), dict):
        tokens_kv = (plano.lote_kv_paginas * 16) if plano.lote_kv_paginas is not None else (plano.vagas * plano.contexto)
        _, _, bytes_linha = _linhas_quentes(molde, plano.vagas, plano.contexto)
        uso_sem_dflash2 = _uso_gpu_bytes(_contas_gpu(molde, plano.vagas, plano.contexto, plano.kv_cache), tokens_kv,
                                         int(plano.quente_linhas or 0) * bytes_linha)
    else:
        med = modulo_pacote.memoria_combinacao(molde, plano.vagas, plano.contexto, kv_cache=plano.kv_cache)
        if med is None:
            return False
        uso_sem_dflash2 = int(math.ceil(float(med["gpu_gib"]) * GIB))
    return orc_bytes >= uso_sem_dflash2 + _margem_dflash2_gpu_bytes(molde, plano.vagas)


def montar_configuracao_co_residente(
    molde: dict[str, Any],
    dados_registro: dict[str, Any],
    plano: PlanoModeloCoResidente,
    *,
    pasta_pacote: Path,
    pasta_motor_multi: Path,
    usar_yarn: bool = False,
    modo_eco: bool = False,
    sem_npu: bool = False,
) -> Path:
    """Gera o manifesto e o arquivo JSON de configuração do `MotorReal` para um modelo co-residente.

    @param molde Molde `models/engines/<id>.json`.
    @param dados_registro Dicionário lido de `dados/residente/<modelo_id>.json`.
    @param plano Plano determinístico calculado na Fase 2 para este modelo.
    @param pasta_pacote Pasta `kernels/<id>`.
    @param pasta_motor_multi Pasta `dados/motor/multimodelo`.
    @param usar_yarn Verdadeiro quando `--yarn` está habilitado.
    @param modo_eco Verdadeiro quando `--eco-mode` está ativo neste modelo.
    @return Path Caminho do JSON de configuração pronto para `MotorReal`.
    """
    motor_dll = str(dados_registro.get("motor_dll") or (pasta_pacote / modulo_pacote.NOME_DLL_MOTOR))
    argv = modulo_pacote.argv_combinacao(
        molde,
        plano.vagas,
        plano.contexto,
        pasta_pacote,
        dados_registro["contrato_carga"],
        motor_dll,
        plano.gdn_mxfp4,
        incluir_yarn=usar_yarn,
    )
    from .server.motor.protocolo_lote import ROTA_LOTE_GPU

    estado_reg = dados_registro.get("estado") or {}
    sem_npu_efetivo = bool(
        sem_npu
        or dados_registro.get("sem_npu")
        or estado_reg.get("sem_npu")
        or (estado_reg.get("npu_xrt_disponivel") is False)
    )
    motor_nativo = molde.get("motor_nativo")
    if plano.quente_linhas is not None and motor_nativo not in ("mistral5", "glimmer15"):
        argv = [f"quente_linhas={plano.quente_linhas}" if a.startswith("quente_linhas=") else a for a in argv]
    if sem_npu_efetivo:
        if modo_eco:
            raise ValueError(f"{plano.modelo_id}: --eco-mode cannot be combined with --no-npu")
        argv = [a for a in argv if not (a.startswith("prefill_NPU=") or a.startswith("prefill_NPU_"))]
        argv.append("prefill_NPU=nao")
    elif modo_eco:
        if motor_nativo == "mistral5":
            argv = [a for a in argv if not a.startswith("prefill_NPU_lookahead=")]
            argv.append("prefill_NPU_lookahead=maximo")
        elif motor_nativo == "glimmer15":
            argv = [a for a in argv if not a.startswith("eco_mode=")]
            argv.append("eco_mode=sim")
        else:
            argv = [a for a in argv if not a.startswith("prefill_NPU_moe_lotes=")]
            argv.append("prefill_NPU_moe_lotes=eco")

    prog = molde["programas"][str(plano.contexto)]
    yarn_fator = float(prog["yarn_fator"]) if prog.get("yarn_fator") else None
    sufixo_nonpu = "-nonpu" if sem_npu_efetivo else ""
    nome_base = f"{plano.modelo_id}-{plano.modo}{sufixo_nonpu}-{plano.vagas}x{plano.contexto}-multi"
    pasta_motor_multi.mkdir(parents=True, exist_ok=True)
    caminho_manifesto = pasta_motor_multi / f"{nome_base}-manifest.json"
    modulo_pacote.gravar_json(
        caminho_manifesto,
        {
            "versao": "manifesto-napkin-v1",
            "modelo": plano.modelo_id,
            "vagas": plano.vagas,
            "contexto": plano.contexto,
            "argumentos_HOST": argv,
        },
    )

    teto_gpu_mb = plano.orcamento_gpu_mb
    if (molde.get("kv_modelo") or {}).get("exigencia_motor"):
        # O motor dos Qwen soma a GPU usada pela sessão à queda da RAM livre. A RAM da NPU entra nessa soma, e o que a
        # memória dedicada cheia manda para a RAM entra duas vezes. O plano já conta cada parte uma vez, e o pool KV e as
        # linhas quentes vão fixos, então só o teto sobe.
        teto_gpu_mb = 2 * teto_gpu_mb + math.ceil(plano.bos_xrt_estimados_gib * GIB / MIB)
    entrada_perfil: dict[str, Any] = {
        "motor_dll": motor_dll,
        "manifesto_referencia": str(caminho_manifesto),
        **molde["lote"],
        "orcamento_gpu_mb": teto_gpu_mb,
        "orcamento_ram_gb": plano.orcamento_ram_gb,
        "multi_residente": plano.multi_residente,
    }
    if sem_npu_efetivo:
        entrada_perfil["lote_rota"] = ROTA_LOTE_GPU
    if motor_nativo:
        entrada_perfil["motor_nativo"] = motor_nativo
    # Sem a opção, o motor do Glimmer sobe em FP8 e os do Qwen em BF16.
    if plano.kv_cache == "fp8" or motor_nativo == "glimmer15":
        entrada_perfil["kv_cache"] = plano.kv_cache
    if plano.lote_kv_paginas is not None:
        entrada_perfil["lote_kv_paginas"] = plano.lote_kv_paginas
    if plano.quente_linhas is not None and motor_nativo != "mistral5":
        entrada_perfil["quente_linhas"] = plano.quente_linhas
    if yarn_fator is not None:
        entrada_perfil["yarn_fator"] = yarn_fator
    pasta_pesos_str = str((dados_registro.get("contrato_carga") or {}).get("pesos") or "").strip()
    caminho_df2, ok_df2, _ = modulo_pacote.resolver_pasta_dflash2(
        molde,
        pasta_pacote,
        pasta_pesos=Path(pasta_pesos_str) if pasta_pesos_str else None,
    )
    if (
        plano.vagas in (1, 2, 4)
        and molde.get("dflash2")
        and ok_df2
        and _orcamento_comporta_dflash2(molde, plano)
    ):
        entrada_perfil["dflash2_pesos"] = str(caminho_df2)

    perfis = {str(plano.vagas): entrada_perfil}
    conferir_perfis_vagas(perfis)
    pasta_trocas = pasta_motor_multi / "trocas" / plano.modelo_id
    pasta_trocas.mkdir(parents=True, exist_ok=True)
    caminho_cfg = pasta_motor_multi / f"{nome_base}.json"
    modulo_pacote.gravar_json(
        caminho_cfg,
        {
            "compartilhado": str(plano.registro_residente),
            "registro_residente": str(plano.registro_residente),
            "identificador_posse": plano.modelo_id,
            "orcamento_gpu_mb": teto_gpu_mb,
            "orcamento_ram_gb": plano.orcamento_ram_gb,
            "multi_residente": plano.multi_residente,
            "manifesto_referencia": str(caminho_manifesto),
            "motor_dll": motor_dll,
            "diretorio_trocas": str(pasta_trocas),
            "liberar_apos_ocioso_s": modulo_pacote.OCIOSO_PADRAO_S,
            "intervalo_cessao_s": modulo_pacote.INTERVALO_CESSAO_PADRAO_S,
            "vagas": plano.vagas,
            "perfis_vagas": perfis,
        },
    )
    return caminho_cfg


def _tem_artefato_dflash2(pasta_pacote: Path, molde: dict[str, Any]) -> bool:
    """Diz se o diretório opcional `dflash2` existe na pasta de kernels instalada.

    @param pasta_pacote Pasta `kernels/<id>`.
    @param molde Molde do modelo.
    @return bool Verdadeiro quando o subcaminho `dflash2` existe em `pasta_pacote`.
    """
    rel = molde.get("dflash2")
    if not isinstance(rel, str) or not rel:
        return False
    try:
        return modulo_pacote._caminho_relativo(pasta_pacote, rel).exists()
    except SystemExit:
        return False


def _tentar_hip_mem_get_info_bytes() -> int | None:
    """Tenta consultar `hipMemGetInfo` via `ctypes` na biblioteca de runtime HIP sem exigir pacote Python externo.

    @return int | None Bytes livres reportados por `hipMemGetInfo`, ou `None` se o runtime HIP não estiver acessível.
    """
    nomes = (
        ("amdhip64_7.dll", "amdhip64_6.dll", "amdhip64.dll")
        if modulo_plataforma.eh_windows()
        else ("libamdhip64.so.7", "libamdhip64.so.6", "libamdhip64.so")
    )
    candidatos: list[str] = list(nomes)
    try:
        for pasta in modulo_residente.pastas_rocm_runtime():
            for nome in nomes:
                arq = Path(pasta) / nome
                if arq.is_file():
                    candidatos.insert(0, str(arq))
    except BaseException:
        pass
    for lib_nome in candidatos:
        try:
            dll = ctypes.CDLL(lib_nome)
            fn = dll.hipMemGetInfo
            fn.argtypes = [ctypes.POINTER(ctypes.c_size_t), ctypes.POINTER(ctypes.c_size_t)]
            fn.restype = ctypes.c_int
            livre = ctypes.c_size_t(0)
            total = ctypes.c_size_t(0)
            if fn(ctypes.byref(livre), ctypes.byref(total)) == 0 and total.value > 0:
                return int(livre.value)
        except BaseException:
            continue
    return None


def medir_memoria_livre_atual() -> MemoriaLivre:
    """Lê a memória física livre atual de GPU (VRAM + GTT/NonLocal alocável) e de RAM do host em tempo real.

    @return MemoriaLivre Medida agora no sistema operacional/driver.
    @throws ErroOrcamentoMultimodelo Se a memória livre atual da GPU/RAM não puder ser consultada nesta máquina.
    @llmdoc Nunca consulta `estado.pronto.livre_GPU` gravado estaticamente em JSONs antigos de residentes. No Linux,
            soma a VRAM livre (`mem_info_vram_total - mem_info_vram_used`) ao GTT livre limitado pela RAM disponível
            (`min(mem_info_gtt_total - mem_info_gtt_used, livre_ram)`) da APU RDNA 3.5 no sysfs. No Windows, soma a folga
            UMA dedicada e a compartilhada WDDM (`DedicatedUsage`/`SharedUsage` em
            `Win32_PerfRawData_GPUPerformanceCounters_GPUAdapterMemory`). `hipMemGetInfo` só entra quando essas fontes
            faltam: ele pode informar memória a mais no Windows e não diz quanto vem da RAM, então toda a RAM livre conta
            como dividida.
    """
    from . import cli

    livre_ram = int(modulo_plataforma.memoria_host_livre())
    if not modulo_plataforma.eh_windows():
        dev = cli._selecionar_cartao_apu_drm_linux()
        if dev is not None:
            arq_vt = dev / "mem_info_vram_total"
            arq_vu = dev / "mem_info_vram_used"
            arq_gt = dev / "mem_info_gtt_total"
            arq_gu = dev / "mem_info_gtt_used"
            try:
                vt = int(arq_vt.read_text(encoding="ascii").strip()) if arq_vt.is_file() else 0
                vu = int(arq_vu.read_text(encoding="ascii").strip()) if arq_vu.is_file() else 0
                gt = int(arq_gt.read_text(encoding="ascii").strip()) if arq_gt.is_file() else 0
                gu = int(arq_gu.read_text(encoding="ascii").strip()) if arq_gu.is_file() else 0
            except (OSError, ValueError):
                vt = vu = gt = gu = 0
            if vt > 0 or gt > 0:
                vram_livre = max(0, vt - max(0, vu))
                gtt_livre = min(max(0, gt - max(0, gu)), livre_ram)
                return MemoriaLivre(int(vram_livre + gtt_livre), livre_ram, int(gtt_livre))
        hip_livre = _tentar_hip_mem_get_info_bytes()
        if hip_livre is not None:
            return MemoriaLivre(int(hip_livre), livre_ram, min(int(hip_livre), livre_ram))
        raise ErroOrcamentoMultimodelo(
            "could not measure current live free GPU memory via Linux amdgpu sysfs or HIP runtime"
        )

    medida_wddm: MemoriaLivre | None = None
    try:
        from . import memoria_unificada

        dedicada_total = int(cli.memoria_gpu_gb() * GIB)
        fisica_total = int(cli.memoria_fisica_gb() * GIB)
        reg_mem = memoria_unificada.ler_registro_memoria_windows()
        compartilhada_orc = memoria_unificada.calcular_orcamento_compartilhado_wddm_bytes(
            max(0, fisica_total - dedicada_total),
            pct=reg_mem.pct if reg_mem.coleta_ok else None,
            pct_max=reg_mem.pct_max if reg_mem.coleta_ok else None,
            cpu_only_mib=reg_mem.cpu_only_mib if reg_mem.coleta_ok else None,
        )
        contadores = cli.como_lista(
            cli.powershell_json(
                "Get-CimInstance Win32_PerfRawData_GPUPerformanceCounters_GPUAdapterMemory "
                "| Select-Object DedicatedUsage, SharedUsage"
            )
        )
        if contadores:
            maior = max(
                contadores,
                key=lambda item: int((item or {}).get("DedicatedUsage") or 0) + int((item or {}).get("SharedUsage") or 0),
            )
            ded_uso = max(0, int((maior or {}).get("DedicatedUsage") or 0))
            sh_uso = max(0, int((maior or {}).get("SharedUsage") or 0))
            folga_local = max(0, dedicada_total - ded_uso)
            folga_comp = min(max(0, compartilhada_orc - sh_uso), livre_ram)
            medida_wddm = MemoriaLivre(int(folga_local + folga_comp), livre_ram, int(folga_comp))
    except BaseException:
        medida_wddm = None

    if medida_wddm is not None:
        return medida_wddm
    hip_livre_win = _tentar_hip_mem_get_info_bytes()
    if hip_livre_win is not None:
        return MemoriaLivre(int(hip_livre_win), livre_ram, min(int(hip_livre_win), livre_ram))
    raise ErroOrcamentoMultimodelo(
        "could not measure current live free GPU memory via Windows WDDM counters or HIP runtime"
    )


class CoordenadorMultimodelo:
    """Orquestrador completo de Boot em 2 Fases, `MultiEngineRouter`, carga e descarga com o servidor no ar e energia."""

    def __init__(
        self,
        *,
        pasta_dados_residente: Path | None = None,
        pasta_dados_motor: Path | None = None,
        pasta_kernels: Path | None = None,
        pasta_pesos: Path | None = None,
        carregador_molde: Callable[[str], dict[str, Any]] | None = None,
        subidor_residente: Callable[[EspecificacaoModeloPedido, Path], dict[str, Any]] | None = None,
        parador_residente: Callable[[Path, str], int] | None = None,
        consultor_residente: Callable[[Path, str], dict[str, Any] | None] | None = None,
        fabrica_motor: Callable[[Path, PlanoModeloCoResidente, dict[str, Any]], Engine] | None = None,
        medidor_memoria_livre: Callable[[], MemoriaLivre | tuple[int, int]] | None = None,
        medidor_gpu_livre: Callable[..., int] | None = None,
        medidor_ram_livre: Callable[[], int] | None = None,
        medidor_ram_total_gb: Callable[[], float] | None = None,
        validador_instalacao: Callable[[EspecificacaoModeloPedido], None] | None = None,
        pesos_bytes_estimados: Mapping[str, int] | None = None,
        gerenciador_energia: GerenciadorLeasesEnergia | None = None,
        arbitro_gpu: GPUExecutionArbiter | None = None,
    ) -> None:
        """Configura os diretórios e ganchos (reais por padrão, injetáveis em testes de CPU).

        @param pasta_dados_residente Pasta `dados/residente`.
        @param pasta_dados_motor Pasta `dados/motor`.
        @param pasta_kernels Pasta `kernels/`.
        @param pasta_pesos Pasta opcional `weights/` para validação antes da carga em testes ou sobrescrita.
        @param carregador_molde Função `modelo_id -> molde` (padrão `pacote.molde_do_modelo`, que aceita variante importada).
        @param subidor_residente Callback opcional para subir um residente ausente e devolver seu registro vivo.
        @param parador_residente Callback `(pasta_dados_residente, modelo_id) -> int` (padrão `residente.parar_residente` sem tocar eco direto).
        @param consultor_residente Callback `(pasta_dados_residente, modelo_id) -> dict | None` (padrão `residente.consultar_residente`).
        @param fabrica_motor Callback `(caminho_cfg, plano, dados_registro) -> Engine` (padrão `MotorReal(str(caminho_cfg))`).
        @param medidor_memoria_livre Callback preferencial `() -> (bytes_gpu_livres_atuais, bytes_ram_livres_atuais)`
               (padrão `medir_memoria_livre_atual`, nunca lendo `livre_GPU` estático de JSON antigo).
        @param medidor_gpu_livre Callback opcional compatível `(registros_vivos) -> bytes_gpu_livres` (ou `() -> int`).
        @param medidor_ram_livre Callback opcional `() -> bytes_ram_livres` (padrão `plataforma.memoria_host_livre`).
        @param medidor_ram_total_gb Callback `() -> gib_total` (padrão `plataforma.memoria_host_total_gb`).
        @param validador_instalacao Callback opcional `(espec) -> None` executado antes de qualquer descarga.
        @param pesos_bytes_estimados Mapa opcional `modelo_id -> bytes_pesos_gpu` usado por `memory_fits`.
        @param gerenciador_energia Instância de `GerenciadorLeasesEnergia` (criada automaticamente quando `None`).
        @param arbitro_gpu Instância opcional de `GPUExecutionArbiter`.
        """
        raiz = Path(__file__).resolve().parent.parent
        self.pasta_dados_residente = pasta_dados_residente or (raiz / "dados" / "residente")
        self.pasta_dados_motor = pasta_dados_motor or (raiz / "dados" / "motor")
        self.pasta_kernels = pasta_kernels or (raiz / "kernels")
        self.pasta_pesos = pasta_pesos
        self._carregar_molde = carregador_molde or self._molde_instalado
        self._usa_subidor_padrao = subidor_residente is None
        self._subidor_residente = subidor_residente or self._subir_residente_via_cli
        self._parador_residente = parador_residente or (
            lambda pasta, mid: modulo_residente.parar_residente(pasta, modelo_id=mid, restaurar_energia_eco=False)
        )
        self._consultor_residente = consultor_residente or modulo_residente.consultar_residente
        self._fabrica_motor = fabrica_motor or (lambda cfg, _plano, _reg: MotorReal(str(cfg)))
        self._medidor_memoria_livre = medidor_memoria_livre
        self._medidor_gpu_livre_custom = medidor_gpu_livre
        self._medidor_ram_livre_custom = medidor_ram_livre
        self._medidor_ram_total_gb = medidor_ram_total_gb or modulo_plataforma.memoria_host_total_gb
        self._validador_instalacao = validador_instalacao
        self._pesos_bytes_estimados: dict[str, int] = {
            "qwen4-35b-a3b": int(19.7 * GIB),
            "mistral-5-nano": int(49.3 * GIB),
            "qwen3.8-flash-next": int(63.3 * GIB),
            "muse-glimmer-1.5": int(19.5 * GIB),
            **(dict(pesos_bytes_estimados) if pesos_bytes_estimados else {}),
        }
        self.gerenciador_energia = gerenciador_energia or GerenciadorLeasesEnergia(self.pasta_dados_residente)
        self.arbitro_gpu = arbitro_gpu or GPUExecutionArbiter()
        self.ultimo_plano: PlanoCoResidencia | None = None
        self.roteador: MultiEngineRouter | None = None
        self._planos_ativos: dict[str, PlanoModeloCoResidente] = {}
        self._registros_ativos: dict[str, dict[str, Any]] = {}
        self._motores_ativos: dict[str, Engine] = {}
        # Modelo -> identidade (PID e criação) do residente que este serviço para na saída.
        self._residentes_sob_guarda: dict[str, dict[str, int]] = {}
        # Modelos que já estavam na memória quando o serviço subiu. Com `manter_reaproveitados`, `encerrar` não os para.
        self._reaproveitados: set[str] = set()
        self.manter_reaproveitados = False
        self._encerrando = threading.Event()
        self._trava_mudanca = threading.Lock()
        self._leases_eco_desta_sessao: dict[str, dict[str, int]] = {}
        self._modo_eco_sessao = False
        self._aplicar_potencia_sistema_sessao = False
        self._rapido_padrao = True
        self._kv_cache_padrao: str | None = None
        self._vagas_padrao: int | None = None
        self._contexto_padrao: int | None = None
        self._usar_yarn_padrao = False
        self._kv_pool_padrao: int | None = None
        self._kv_preguicoso = False
        self._conferir_memoria_padrao = True
        self._modelos_iniciais: frozenset[str] | None = None
        self._max_modelos_carregados: int | None = None
        self._no_npu_pedido = False
        self._sem_npu_sessao = False
        self._force_npu_sessao = False
        self._aviso_sem_npu_sessao: str | None = None
        self._configs_ativas: dict[str, Path] = {}
        self._subidos_com_vizinho: set[str] = set()
        self._perfis_vivos: tuple[float, dict[str, dict[str, Any]]] | None = None
        self._motores_presos: dict[str, MotorReal] = {}
        self._trava_cota = threading.Lock()
        self._trava = threading.RLock()

    @staticmethod
    def _molde_instalado(modelo_id: str) -> dict[str, Any]:
        """Molde do motor de um modelo do catálogo ou de uma variante importada."""
        from . import cli

        return modulo_pacote.molde_do_modelo(cli.modelo_por_id(modelo_id))

    def _pasta_pacote(self, modelo_id: str) -> Path:
        """Pasta do motor de um modelo: a da variante importada é a do modelo base."""
        from . import cli

        return self.pasta_kernels / variantes.id_motor(cli.modelo_por_id(modelo_id))

    def _pesos_estimados(self, modelo_id: str) -> int:
        """Bytes de GPU dos pesos de um modelo, pela medida do motor que ele usa."""
        from . import cli

        return int(self._pesos_bytes_estimados.get(variantes.id_motor(cli.modelo_por_id(modelo_id)), int(20 * GIB)))

    def _obter_memoria_livre_atual(self, registros: Sequence[dict[str, Any]] = ()) -> MemoriaLivre:
        """Consulta a memória livre física atual pelos medidores configurados.

        @param registros Registros vivos atuais (repassados apenas se `medidor_gpu_livre` legado exigir 1 argumento).
        @return MemoriaLivre Memória livre atual.
        @llmdoc Usa `medidor_memoria_livre` quando injetado; senão respeita `medidor_gpu_livre`/`medidor_ram_livre`
                injetados em testes; por padrão consulta `medir_memoria_livre_atual()` em tempo real no SO/driver.
        """
        if self._medidor_memoria_livre is not None:
            return MemoriaLivre(*map(int, self._medidor_memoria_livre()))
        if self._medidor_gpu_livre_custom is not None:
            try:
                params = inspect.signature(self._medidor_gpu_livre_custom).parameters
                aceita_arg = any(
                    p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD, inspect.Parameter.VAR_POSITIONAL)
                    for p in params.values()
                )
            except (TypeError, ValueError):
                aceita_arg = True
            gpu_b = self._medidor_gpu_livre_custom(registros) if aceita_arg else self._medidor_gpu_livre_custom()
            ram_fn = self._medidor_ram_livre_custom or modulo_plataforma.memoria_host_livre
            return MemoriaLivre(int(gpu_b), int(ram_fn()))
        livre = medir_memoria_livre_atual()
        if self._medidor_ram_livre_custom is not None:
            livre = livre._replace(ram=int(self._medidor_ram_livre_custom()))
        return livre

    def _validar_instalacao_antes_de_carga(self, espec: EspecificacaoModeloPedido) -> dict[str, Any]:
        """Valida em disco pesos, binários, pacote e compatibilidade do residente ANTES de qualquer descarga.

        @param espec Especificação normalizada do modelo alvo.
        @return dict Molde validado do modelo (`self._carregar_molde(espec.modelo_id)`).
        @throws ModelLoadError (subclasse de `RuntimeError`) com status `400`/`409`/`503` se faltar peso, binário ou
                pacote, ou se houver residente vivo em modo `gdn_mxfp4` incompatível.
        @llmdoc Garante que um pedido para um modelo não instalado nunca descarregue modelos já carregados nem deixe
                `SystemExit` escapar para a thread HTTP. O residente que este serviço carregou em outro modo não recusa: ele
                sai antes da carga, e a conferência é a de um modelo ainda não carregado. O inutilizado por um erro da GPU
                também não recusa quando atende um modelo deste serviço: `_carregar_modelo` o troca por outro.
        """
        try:
            molde = self._carregar_molde(espec.modelo_id)
        except SystemExit as erro:
            raise ModelLoadError(400, str(erro) or f"invalid engine template for {espec.api_id}") from None

        try:
            existente = self._consultor_residente(self.pasta_dados_residente, espec.modelo_id)
        except SystemExit as erro:
            raise ModelLoadError(503, str(erro) or f"unreadable resident registry for {espec.modelo_id}") from None

        if self._usa_subidor_padrao:
            from . import memoria_unificada

            try:
                memoria_unificada.exigir_modo_memoria_unificada(comando="napkin serve")
            except SystemExit as erro_mem:
                raise ModelLoadError(503, str(erro_mem)) from None

        if existente is not None and not self._outro_modo_carregado(espec):
            estado_ex = existente.get("estado") or {}
            gdn_vivo = int(estado_ex.get("gdn_mxfp4_modo", 0))
            if gdn_vivo != espec.gdn_mxfp4:
                raise ModelLoadError(
                    409,
                    f"resident for {espec.modelo_id} is already running with gdn_mxfp4_modo={gdn_vivo}, "
                    f"requested {espec.gdn_mxfp4} ({espec.api_id}); stop it first",
                )
            sem_npu_vivo = bool(
                existente.get("sem_npu") or estado_ex.get("sem_npu") or (estado_ex.get("npu_xrt_disponivel") is False)
            )
            if self._sem_npu_sessao and not sem_npu_vivo:
                raise ModelLoadError(
                    409,
                    f"resident for {espec.modelo_id} is already running with NPU active, while this server is in "
                    f"--no-npu mode; stop it first with 'napkin resident --stop --model {espec.modelo_id}'",
                )
            if self._force_npu_sessao and sem_npu_vivo:
                raise ModelLoadError(
                    409,
                    f"resident for {espec.modelo_id} is already running without NPU (--no-npu), while --force-npu "
                    f"was requested; stop it first with 'napkin resident --stop --model {espec.modelo_id}'",
                )
            inutilizado = modulo_residente.motivo_inutilizado(
                self.pasta_dados_residente, {"modelo": espec.modelo_id, **existente})
            deste_servico = espec.api_id in self._planos_ativos or espec.modelo_id in self._motores_presos
            if inutilizado is not None and not deste_servico:
                raise ModelLoadError(
                    409,
                    f"the running resident of {espec.modelo_id} accepts no new session after an engine error "
                    f"({inutilizado}); unload it with 'napkin resident --stop --model {espec.modelo_id}'",
                )
            if espec.modo_eco:
                from . import cli

                try:
                    modelo_cat = cli.modelo_por_id(espec.modelo_id)
                    cli.validar_modo_eco_modelo(modelo_cat)
                    if gdn_vivo == 0 and not cli.eco_aceita_modo_normal(modelo_cat):
                        raise ModelLoadError(
                            409,
                            f"resident for {espec.modelo_id} is loaded in normal mode (gdn_mxfp4=0); "
                            f"--eco-mode requires --fast on {espec.modelo_id}",
                        )
                except SystemExit as erro:
                    raise ModelLoadError(400, str(erro) or f"--eco-mode rejected for {espec.api_id}") from None
            return molde

        if self._validador_instalacao is not None:
            try:
                self._validador_instalacao(espec)
            except ModelLoadError:
                raise
            except SystemExit as erro:
                raise ModelLoadError(400, str(erro) or f"model {espec.api_id} is not installed") from None
            except Exception as erro:
                raise ModelLoadError(400, str(erro)) from erro
            return molde

        if self._usa_subidor_padrao:
            from . import cli

            try:
                opcoes = ["resident", "--model", espec.modelo_id]
                if self.pasta_pesos is not None:
                    opcoes.extend(["--weights", str(self.pasta_pesos / espec.modelo_id)])
                opcoes.extend(["--kernels", str(self._pasta_pacote(espec.modelo_id))])
                if espec.rapido:
                    opcoes.append("--fast")
                if espec.modo_eco:
                    opcoes.append("--eco-mode")
                if self._sem_npu_sessao:
                    opcoes.append("--no-npu")
                elif self._force_npu_sessao:
                    opcoes.append("--force-npu")
                args = cli.montar_argumentos().parse_args(opcoes)
                argv, modelo_res, _ = cli.argv_residente(args)
                if not self._sem_npu_sessao and "sem_npu=1" not in argv:
                    cli.validar_politica_npu_modelo(modelo_res, molde)
                pasta_pacote = self._pasta_pacote(espec.modelo_id)
                dll_motor = Path(os.path.dirname(argv[0])) / modulo_pacote.NOME_DLL_MOTOR
                if not dll_motor.is_file():
                    raise SystemExit(
                        f"engine library {dll_motor} is missing in {pasta_pacote}; "
                        f"install it with 'napkin pull {espec.modelo_id}'"
                    )
                pesos_str = modulo_residente.opcoes_argv(argv).get("pesos")
                pasta_pesos_ef = Path(pesos_str) if pesos_str else None
                faltas = modulo_pacote.conferir_pacote(molde, pasta_pacote, pasta_pesos=pasta_pesos_ef)
                if faltas:
                    raise SystemExit(
                        f"engine package for {espec.modelo_id} is incomplete in {pasta_pacote} "
                        f"({len(faltas)} missing, e.g. {faltas[0]}): install it with 'napkin pull {espec.modelo_id}'"
                    )
            except SystemExit as erro:
                raise ModelLoadError(
                    503, str(erro) or f"model {espec.api_id} weights or engine binaries are not installed"
                ) from None
            return molde

        if self.pasta_pesos is not None and not (self.pasta_pesos / espec.modelo_id).is_dir():
            raise ModelLoadError(
                503,
                f"weights folder {self.pasta_pesos / espec.modelo_id} not found for {espec.api_id}",
            )
        pasta_mod_k = self._pasta_pacote(espec.modelo_id)
        nomes_dll_aceitos = (modulo_pacote.NOME_DLL_MOTOR, "libnapkin-engine.so", "napkin-engine.dll")
        if not pasta_mod_k.is_dir() or not any((pasta_mod_k / n).is_file() for n in nomes_dll_aceitos):
            raise ModelLoadError(
                503,
                f"engine build for {espec.api_id} not found in {pasta_mod_k}",
            )
        return molde

    def _subir_residente_via_cli(self, espec: EspecificacaoModeloPedido, pasta_dados: Path) -> dict[str, Any]:
        """Sobe um processo `napkin-resident` real via `napkin.cli` quando ausente na subida do serviço ou numa carga.

        @param espec Especificação do modelo a carregar.
        @param pasta_dados Pasta `dados/residente`.
        @return dict Registro vivo recém-gravado em `dados/residente/<modelo_id>.json`.
        @throws RuntimeError Se a subida falhar (inclusive `SystemExit` de validação/carga) ou não produzir registro vivo.
        @llmdoc Grava `modo_eco=False` no registro do residente auto-subido pelo `serve`, mantendo a posse do teto de
                potência `--eco-mode` sob `GerenciadorLeasesEnergia` para restauração limpa ao encerrar o `serve`. A
                receita da carga fica registrada para o `napkin update` a refazer, como a do `napkin resident`.
        """
        from . import cli
        from .estado_atualizacao import registrar_residente

        try:
            if espec.modo_eco:
                cli.validar_modo_eco_modelo(cli.modelo_por_id(espec.modelo_id))
            opcoes = ["resident", "--model", espec.modelo_id]
            if self.pasta_pesos is not None:
                opcoes.extend(["--weights", str(self.pasta_pesos / espec.modelo_id)])
            opcoes.extend(["--kernels", str(self._pasta_pacote(espec.modelo_id))])
            if espec.rapido:
                opcoes.append("--fast")
            if self._sem_npu_sessao:
                opcoes.append("--no-npu")
            elif self._force_npu_sessao:
                opcoes.append("--force-npu")
            args = cli.montar_argumentos().parse_args(opcoes)
            argv, modelo_cat, modo_gdn = cli.argv_residente(args)
            sem_npu_subida = "sem_npu=1" in argv
            if not sem_npu_subida:
                cli.validar_politica_npu_modelo(modelo_cat, self._carregar_molde(espec.modelo_id))
            motor_dll = os.path.join(os.path.dirname(argv[0]), modulo_pacote.NOME_DLL_MOTOR)
            registrar_residente(cli.RAIZ, argv, modelo_cat, args)
            codigo = modulo_residente.rodar_residente(
                argv,
                modelo=modelo_cat,
                pasta_dados=pasta_dados,
                motor_dll=motor_dll,
                gdn_mxfp4=modo_gdn,
                primeiro_plano=False,
                modo_eco=False,
                sem_npu=sem_npu_subida,
                aviso_sem_npu=self._aviso_sem_npu_sessao or getattr(args, "_aviso_sem_npu", None),
                cancelar=self._encerrando,
            )
            if codigo != 0:
                raise RuntimeError(f"resident for {espec.api_id} exited with code {codigo}")
            info = self._consultor_residente(pasta_dados, espec.modelo_id)
            if info is None:
                raise RuntimeError(f"resident for {espec.api_id} did not publish a live registry in {pasta_dados}")
            return info
        except SystemExit as erro:
            raise ModelLoadError(503, str(erro) or f"resident startup exited for {espec.api_id}") from None

    def _garantir_residente_fase1(self, espec: EspecificacaoModeloPedido) -> tuple[dict[str, Any], bool]:
        """Garante o residente de `espec` vivo na Fase 1 (reaproveitando compatível ou subindo novo).

        @param espec Especificação do modelo.
        @return tuple `(dados_registro_vivo, subiu_agora)`.
        @throws RuntimeError Se já houver residente do mesmo modelo em modo `gdn_mxfp4` incompatível ou `SystemExit`.
        """
        try:
            existente = self._consultor_residente(self.pasta_dados_residente, espec.modelo_id)
            if existente is not None:
                gdn_vivo = int((existente.get("estado") or {}).get("gdn_mxfp4_modo", 0))
                if gdn_vivo != espec.gdn_mxfp4:
                    raise ModelLoadError(
                        409,
                        f"resident for {espec.modelo_id} is already running with gdn_mxfp4_modo={gdn_vivo}, "
                        f"requested {espec.gdn_mxfp4} ({espec.api_id}); stop it first",
                    )
                return existente, False
            novo = self._subidor_residente(espec, self.pasta_dados_residente)
            return novo, True
        except SystemExit as erro:
            raise ModelLoadError(503, str(erro) or f"failed to start resident for {espec.api_id}") from None

    def _normalizar_pedido_sessao(self, item: str | EspecificacaoModeloPedido) -> EspecificacaoModeloPedido:
        """Normaliza `item` com as opções da linha de comando desta sessão `serve`.

        @param item Nome do modelo, ou especificação pronta, que volta intocada.
        @return EspecificacaoModeloPedido Especificação do modelo.
        @llmdoc `--context`, `--kv-pool`, `--yarn` e `--no-memory-check` são dos modelos da linha de comando. As vagas, o KV e o
                modo eco valem para qualquer um carregado depois.
        """
        espec = normalizar_especificacao_modelo(
            item,
            rapido_padrao=self._rapido_padrao,
            modo_eco_padrao=self._modo_eco_sessao,
            kv_cache_padrao=self._kv_cache_padrao,
            vagas_padrao=self._vagas_padrao,
        )
        if isinstance(item, EspecificacaoModeloPedido) or (
                self._modelos_iniciais is not None and espec.modelo_id not in self._modelos_iniciais):
            return espec
        return replace(espec, contexto=self._contexto_padrao, usar_yarn=self._usar_yarn_padrao, kv_pool=self._kv_pool_padrao,
                       conferir_memoria=self._conferir_memoria_padrao)

    def _pedido_inicial(self, item: str | EspecificacaoModeloPedido) -> EspecificacaoModeloPedido:
        """Especificação de um modelo da linha de comando.

        @param item Nome pedido, ou especificação pronta.
        @return EspecificacaoModeloPedido Com o nome sem modo (`qwen4-35b-a3b`) e o modelo já na memória, o modo é o dele.
        @llmdoc O id de catálogo (`modelo_id`) é nome sem modo mesmo quando é igual ao id público do modo normal, como numa
                variante importada com nome em minúsculas.
        """
        espec = self._normalizar_pedido_sessao(item)
        nome = item.strip() if isinstance(item, str) else None
        if nome is None or nome.lower().endswith("-fast") or (nome != espec.modelo_id and nome in self._ids_catalogo()):
            return espec
        vivo = self._consultor_residente(self.pasta_dados_residente, espec.modelo_id)
        if vivo is None:
            tem_fast = nome == espec.modelo_id and self._rapido_padrao and f"{espec.api_id}-fast" in self._ids_catalogo()
            return self._normalizar_pedido_sessao(f"{espec.api_id}-fast") if tem_fast and not espec.rapido else espec
        gdn = int((vivo.get("estado") or {}).get("gdn_mxfp4_modo", 0))
        id_vivo = next((m["id"] for m in catalogo_modelos.modelos_catalogo()
                        if m["family"] == espec.modelo_id and catalogo_modelos._modo_pertence_a_entrada(gdn, m)), None)
        return espec if id_vivo is None else self._normalizar_pedido_sessao(id_vivo)

    def _pedido_com_perfil(self, espec: EspecificacaoModeloPedido, molde: dict[str, Any],
                           perfil: str | None) -> EspecificacaoModeloPedido:
        """Aplica a um pedido de carga o perfil escolhido e o KV que o modelo aceita.

        @param espec Pedido com as opções da sessão.
        @param molde Molde do modelo.
        @param perfil `<vagas>x<contexto>`, ou None para o serviço escolher.
        @return EspecificacaoModeloPedido Pedido ajustado. O `--kv-cache` da sessão que o modelo não aceita dá lugar ao dele.
        @throws ModelLoadError 400 com perfil fora da forma ou que o modelo não tem.
        """
        if espec.kv_cache is not None and espec.kv_cache not in modulo_pacote.kv_caches_suportados(molde):
            espec = replace(espec, kv_cache=None)
        if perfil is None:
            return espec
        forma = re.fullmatch(r"(\d+)x(\d+)", perfil.strip().lower())
        oferecidas = modulo_pacote.combinacoes_medidas(molde, kv_cache=espec.kv_cache, incluir_yarn=espec.usar_yarn)
        if forma is None or (int(forma[1]), int(forma[2])) not in oferecidas:
            raise ModelLoadError(400, f"Profile {perfil!r} is not available for {espec.api_id}. Available profiles: "
                                      f"{', '.join(f'{v}x{c}' for v, c in oferecidas)}.")
        contexto = int(forma[2])
        pool = espec.kv_pool if espec.kv_pool is not None and espec.kv_pool >= contexto else None
        return replace(espec, vagas=int(forma[1]), contexto=contexto, kv_pool=pool)

    def _espec_do_plano(self, plano: PlanoModeloCoResidente) -> EspecificacaoModeloPedido:
        """Pedido que repete as vagas, o contexto e o KV de um modelo carregado."""
        espec = self._normalizar_pedido_sessao(plano.api_id)
        pool = espec.kv_pool if espec.kv_pool is not None and espec.kv_pool >= plano.contexto else None
        return replace(espec, vagas=plano.vagas, contexto=plano.contexto, kv_cache=plano.kv_cache, kv_pool=pool)

    def _ids_catalogo(self) -> list[str]:
        """Ids públicos que este serviço conhece agora, inclusive os das variantes importadas com ele no ar."""
        return list(dict.fromkeys(self._id_servido(m["id"]) for m in catalogo_modelos.modelos_catalogo()))

    def _id_servido(self, id_catalogo: str) -> str:
        """Id público que esta sessão serve para um id do catálogo: em `--eco-mode`, o `-fast` do motor que só o aceita nele."""
        if not self._modo_eco_sessao:
            return id_catalogo
        return normalizar_especificacao_modelo(id_catalogo, rapido_padrao=self._rapido_padrao, modo_eco_padrao=True).api_id

    def _modos_conflitam(self, id_alvo: str, id_carregado: str) -> bool:
        """Predicado `conflicts` do `MultiEngineRouter`: os dois ids são modos do mesmo modelo, que tem um residente só."""
        return (id_alvo != id_carregado and self._normalizar_pedido_sessao(id_alvo).modelo_id
                == self._normalizar_pedido_sessao(id_carregado).modelo_id)

    def _outro_modo_carregado(self, espec: EspecificacaoModeloPedido) -> bool:
        """Diz se este serviço tem o modelo de `espec` carregado em outro modo, que só dá lugar a ele numa troca."""
        with self._trava:
            return any(p.modelo_id == espec.modelo_id and p.api_id != espec.api_id for p in self._planos_ativos.values())

    def _aliases_catalogo(self, carregados: Sequence[PlanoModeloCoResidente]) -> dict[str, str]:
        """Monta o mapa `alias -> api_id` para o `MultiEngineRouter`.

        @param carregados Planos dos modelos carregados.
        @return dict[str, str] Apelido em minúsculas -> id público.
        @llmdoc Os nomes sem modo (`qwen4`, `qwen4-35b-a3b`) valem para o modo carregado. Os apelidos `-fast` continuam a pedir o `-fast` mesmo com o
                normal carregado: outro modo é outra conta, e o pedido dele é recusado, não atendido por quem está na memória.
        """
        aliases: dict[str, str] = {}
        familias_carregadas: dict[str, list[str]] = {}
        for plano in carregados:
            familias_carregadas.setdefault(plano.modelo_id, []).append(plano.api_id)
        for entrada in catalogo_modelos.modelos_catalogo():
            id_cat = self._id_servido(entrada["id"])
            if id_cat != entrada["id"]:
                aliases[entrada["id"].lower()] = id_cat
            for al in entrada.get("aliases") or ():
                aliases[str(al).lower()] = id_cat
        # Se apenas um modo (`-fast` ou normal) de uma família está carregado, permite o alias base da família apontar a ele.
        for familia, ids_api in familias_carregadas.items():
            if len(ids_api) == 1:
                unico = ids_api[0]
                aliases[familia.lower()] = unico
                for entrada in catalogo_modelos.modelos_catalogo():
                    if entrada["family"] == familia and not entrada["id"].endswith("-fast"):
                        aliases.update((al.lower(), unico) for al in entrada.get("aliases") or ())
                from . import lemonade as modulo_lemonade

                for apelido_lem in modulo_lemonade.apelidos_lemonade_por_familia(familia):
                    aliases.setdefault(apelido_lem, unico)
                    if unico.endswith("-fast"):
                        aliases.setdefault(f"{apelido_lem}-fast", unico)
        return aliases

    def iniciar(
        self,
        modelos: Sequence[str | EspecificacaoModeloPedido],
        *,
        registry: Any = None,
        rapido_padrao: bool = True,
        modo_eco: bool = False,
        aplicar_potencia_sistema: bool = False,
        kv_cache: str | None = None,
        vagas: int | None = None,
        contexto: int | None = None,
        usar_yarn: bool = False,
        kv_pool: int | None = None,
        kv_preguicoso: bool = False,
        conferir_memoria: bool = True,
        max_modelos_carregados: int | None = None,
        iniciar_sessoes: bool = False,
        no_npu: bool = False,
        force_npu: bool = False,
    ) -> MultiEngineRouter:
        """Executa o Boot em 2 Fases completo e devolve o `MultiEngineRouter` pronto para servir na porta HTTP.

        @param modelos Lista de `1..N` modelos iniciais. Um sozinho fica com a máquina inteira; dois ou mais a dividem.
        @param registry Instância opcional de `Registry` de métricas.
        @param rapido_padrao Usa `--fast` por padrão quando o nome do modelo não fixa o modo.
        @param modo_eco Aplica leases refcounted `(PID, criacao_FILETIME)` de `--eco-mode` (`< 40 W`).
        @param kv_cache Formato opcional de KV cache (`"fp8"` ou `"bf16"`).
        @param vagas Quantidade opcional de vagas (`--slots`) repassada a cada modelo pedido por nome.
        @param contexto Contexto por vaga (`--context`) opcional repassado a cada modelo pedido por nome.
        @param usar_yarn Habilita perfis YaRN (`--yarn`) nos modelos pedidos.
        @param kv_pool Capacidade do pool KV em tokens (`--kv-pool`), só com um modelo inicial.
        @param kv_preguicoso Verdadeiro com `--kv-lazy`: o pool KV só reserva endereços e ganha memória ao entregar páginas.
        @param conferir_memoria Falso com `--no-memory-check`, só com um modelo inicial.
        @param max_modelos_carregados Teto opcional de modelos simultâneos.
        @param iniciar_sessoes Verdadeiro para abrir `start_engine()` de todas as filas já no boot.
        @return MultiEngineRouter Roteador multi-modelo com `N` `MultiplexedQueue(MotorReal)`.
        @throws ValueError Lista vazia, família duplicada ou `max_modelos_carregados` inválido.
        """
        if max_modelos_carregados is not None and (
            isinstance(max_modelos_carregados, bool)
            or not isinstance(max_modelos_carregados, int)
            or max_modelos_carregados < 1
        ):
            raise ValueError(f"max_modelos_carregados must be None or an integer >= 1, got {max_modelos_carregados!r}")
        if not modelos:
            raise ValueError("CoordenadorMultimodelo.iniciar requires at least one model")
        from . import seguranca_npu

        sem_npu_resolvido, aviso_sem_npu = seguranca_npu.resolver_modo_sem_npu_subida(
            no_npu=bool(no_npu),
            force_npu=bool(force_npu),
            modo_eco=bool(modo_eco),
            emitir_aviso=True,
        )
        if aplicar_potencia_sistema and not modo_eco:
            raise ValueError("--apply-system-power requires --eco-mode")
        validar_contrato_llm_http_server()
        self._no_npu_pedido = bool(no_npu)
        self._sem_npu_sessao = sem_npu_resolvido
        self._force_npu_sessao = bool(force_npu)
        self._aviso_sem_npu_sessao = aviso_sem_npu
        self._modo_eco_sessao = bool(modo_eco)
        self._aplicar_potencia_sistema_sessao = bool(aplicar_potencia_sistema)
        self._rapido_padrao = bool(rapido_padrao)
        self._kv_cache_padrao = kv_cache
        self._vagas_padrao = vagas
        self._contexto_padrao = contexto
        self._usar_yarn_padrao = bool(usar_yarn)
        self._kv_pool_padrao = kv_pool
        self._kv_preguicoso = bool(kv_preguicoso)
        self._conferir_memoria_padrao = bool(conferir_memoria)
        self._max_modelos_carregados = max_modelos_carregados

        self._modelos_iniciais = None
        especs = [self._pedido_inicial(m) for m in modelos]
        self._modelos_iniciais = frozenset(esp.modelo_id for esp in especs)
        familias_vistas: set[str] = set()
        for esp in especs:
            if esp.modelo_id in familias_vistas:
                raise ValueError(f"duplicate model family in co-resident boot list: {esp.modelo_id}")
            familias_vistas.add(esp.modelo_id)

        registros_pre_existentes = {
            esp.modelo_id: self._consultor_residente(self.pasta_dados_residente, esp.modelo_id)
            for esp in especs
        }
        residente_eco_ja_aplicou_host = any(
            isinstance(r_pre, dict) and bool(r_pre.get("modo_eco")) and bool(r_pre.get("aplicar_potencia_sistema"))
            for r_pre in registros_pre_existentes.values()
        )
        registros_fase1: list[dict[str, Any]] = []
        recem_subidos: list[tuple[EspecificacaoModeloPedido, dict[str, Any]]] = []
        leases_adquiridos_boot: list[tuple[str, dict[str, int]]] = []

        self._encerrando.clear()
        id_lease_fclk_boot: str | None = None
        tentou_fclk_boot = False
        try:
            if self._modo_eco_sessao:
                self.gerenciador_energia.verificar_subida_eco(
                    aplicar_no_host=bool(self._aplicar_potencia_sistema_sessao or residente_eco_ja_aplicou_host)
                )
            moldes = {esp.modelo_id: self._validar_instalacao_antes_de_carga(esp) for esp in especs}
            if self._usa_subidor_padrao and not self._sem_npu_sessao and not modulo_plataforma.eh_windows():
                id_lease_fclk_boot = seguranca_npu.gerar_id_instancia_lease_fclk()
                seguranca_npu.registrar_detentor_lease_fclk_linux(self.pasta_dados_residente, id_lease_fclk_boot)
                tentou_fclk_boot = True
                seguranca_npu.garantir_fclk_npu_subida_linux(
                    self.pasta_dados_residente,
                    no_npu=False,
                    force_npu=self._force_npu_sessao,
                    instancia_id=id_lease_fclk_boot,
                    pasta_residente=self.pasta_dados_residente,
                )

            # FASE 1: Sobe todos os processos `napkin-resident` e adquire leases `(PID, FILETIME)` de energia.
            try:
                for esp in especs:
                    reg, subiu_agora = self._garantir_residente_fase1(esp)
                    # A memória que o residente mediu ao carregar só é a da máquina vazia no primeiro que sobe aqui.
                    vazia = subiu_agora and not registros_fase1
                    (self._subidos_com_vizinho.discard if vazia or len(especs) == 1 else self._subidos_com_vizinho.add)(esp.modelo_id)
                    registros_fase1.append(reg)
                    if subiu_agora:
                        recem_subidos.append((esp, reg))
                        self._residentes_sob_guarda[esp.modelo_id] = reg["identidade_servidor_controle"]
                    residente_pre_eco = (not subiu_agora) and bool(reg.get("modo_eco"))
                    if esp.modo_eco or residente_pre_eco:
                        ident_ctrl = dict(reg["identidade_servidor_controle"])
                        aplicar_deste = bool(
                            self._aplicar_potencia_sistema_sessao
                            or (residente_pre_eco and reg.get("aplicar_potencia_sistema"))
                        )
                        self.gerenciador_energia.adquirir_lease(
                            esp.modelo_id, ident_ctrl, aplicar_no_host=aplicar_deste
                        )
                        if not residente_pre_eco:
                            leases_adquiridos_boot.append((esp.modelo_id, ident_ctrl))
                            with self._trava:
                                self._leases_eco_desta_sessao[esp.modelo_id] = ident_ctrl

                # FASE 2: Mede folga real atual pós-pesos e particiona deterministicamente GPU, RAM/BOs XRT, KV e Engram.
                livre = self._obter_memoria_livre_atual(registros_fase1)
                ram_total_gib = self._medidor_ram_total_gb()
                if len(especs) == 1:
                    sozinho, cfg_sozinho = self._planejar_sozinho(especs[0], moldes[especs[0].modelo_id], registros_fase1[0], livre)
                    plano_co = PlanoCoResidencia(livre.gpu, livre.ram, ram_total_gib, (sozinho,))
                    configs = [cfg_sozinho]
                else:
                    plano_co = planejar_particao_pos_pesos(
                        especs,
                        moldes,
                        livre_gpu_pos_pesos_bytes=livre.gpu,
                        livre_ram_pos_pesos_bytes=livre.ram,
                        gpu_livre_da_ram_bytes=livre.gpu_da_ram,
                        ram_total_host_gib=ram_total_gib,
                        pasta_dados_residente=self.pasta_dados_residente,
                        sem_npu=self._sem_npu_sessao,
                    )
                    configs = [self._montar_co_residente(esp, moldes[esp.modelo_id], reg, plano_mod)
                               for esp, reg, plano_mod in zip(especs, registros_fase1, plano_co.modelos)]
                self.ultimo_plano = plano_co

                filas: dict[str, MultiplexedQueue] = {}
                motores_criados: list[Engine] = []
                try:
                    for reg, plano_mod, cfg_path in zip(registros_fase1, plano_co.modelos, configs):
                        motor = self._fabrica_motor(cfg_path, plano_mod, reg)
                        motores_criados.append(motor)
                        filas[plano_mod.api_id] = MultiplexedQueue(motor, registry, model_id=plano_mod.api_id)
                        self._ativar(plano_mod, reg, motor, cfg_path)
                except BaseException:
                    with self._trava:
                        self._planos_ativos.clear()
                        self._registros_ativos.clear()
                        self._motores_ativos.clear()
                        self._configs_ativas.clear()
                    for motor_parcial in motores_criados:
                        try:
                            motor_parcial.shut_down()
                        except Exception:
                            pass
                    raise
            except BaseException as erro:
                for esp_rb, _reg_rb in reversed(recem_subidos):
                    self._parar_apos_falha(esp_rb.modelo_id)
                for mod_lease, ident_lease in reversed(leases_adquiridos_boot):
                    with self._trava:
                        self._leases_eco_desta_sessao.pop(mod_lease, None)
                    try:
                        self.gerenciador_energia.liberar_lease(mod_lease, ident_lease)
                    except BaseException:
                        pass
                if isinstance(erro, SystemExit):
                    raise RuntimeError(str(erro) or "co-resident boot aborted") from None
                raise
        finally:
            if id_lease_fclk_boot is not None:
                seguranca_npu.remover_detentor_lease_fclk_linux(self.pasta_dados_residente, id_lease_fclk_boot)
            if tentou_fclk_boot:
                seguranca_npu.restaurar_fclk_npu_se_nenhum_vivo(
                    self.pasta_dados_residente, pasta_residente=self.pasta_dados_residente
                )
            self.gerenciador_energia.limpar_pre_subida_eco()

        roteador = MultiEngineRouter(
            engines=filas,
            registry=registry,
            default_model=plano_co.modelos[0].api_id,
            max_loaded_models=max_modelos_carregados,
            loader=self._carregar_modelo,
            unloader=self._descarregar_modelo,
            catalog_models=self._ids_catalogo,
            aliases=self._aliases_catalogo(plano_co.modelos),
            memory_fits=self._cabe_junto,
            preflight_check=self._validar_preflight_roteador,
            conflicts=self._modos_conflitam,
            arbiter=self.arbitro_gpu,
        )
        self.roteador = roteador
        if iniciar_sessoes:
            res_ini = roteador.start_engine()
            if res_ini.get("phase") == "failed":
                self.encerrar(parar_residentes=False)
                raise RuntimeError(f"failed to start co-resident engine sessions: {res_ini.get('error')}")
        # O residente que já estava na memória só passa a ser deste serviço aqui: uma subida que falha não o para.
        self._reaproveitados = {esp.modelo_id for esp in especs} - {esp.modelo_id for esp, _reg in recem_subidos}
        for esp, reg in zip(especs, registros_fase1):
            self._residentes_sob_guarda[esp.modelo_id] = reg["identidade_servidor_controle"]
        return roteador

    def _parar_residente(self, familia: str) -> None:
        """Para o residente de um modelo, que só então deixa de ser responsabilidade deste serviço.

        @param familia Id do modelo.
        @throws SystemExit ou RuntimeError Ele não parou: continua em `_residentes_sob_guarda`, e `encerrar` tenta de novo.
        @llmdoc Se o processo da guarda já saiu e o modelo está na memória com outro, quem o carregou foi outro serviço: não há o
                que parar.
        """
        guardado = self._residentes_sob_guarda.get(familia)
        vivo = self._consultor_residente(self.pasta_dados_residente, familia) if guardado is not None else None
        if vivo is None or vivo["identidade_servidor_controle"] == guardado:
            self._parador_residente(self.pasta_dados_residente, familia)
        self._residentes_sob_guarda.pop(familia, None)

    def _parar_apos_falha(self, familia: str) -> None:
        """Para o residente de uma carga que falhou, sem trocar o erro dela pelo da parada, que vai ao stderr.

        @param familia Id do modelo.
        """
        try:
            self._parar_residente(familia)
        except BaseException as erro:
            with contextlib.suppress(OSError, ValueError):
                print(f"napkin: failed to unload {familia}: {str(erro) or type(erro).__name__}", file=sys.stderr, flush=True)

    def _ativar(self, plano: PlanoModeloCoResidente, registro: dict[str, Any], motor: Engine, configuracao: Path) -> None:
        """Registra um modelo carregado e liga nele o cálculo da cota de cada sessão.

        @param plano Plano com que ele sobe.
        @param registro Registro do residente dele.
        @param motor Motor criado sobre `configuracao`.
        @param configuracao Configuração do motor.
        """
        with self._trava:
            self._planos_ativos[plano.api_id] = plano
            self._registros_ativos[plano.api_id] = registro
            self._motores_ativos[plano.api_id] = motor
            self._configs_ativas[plano.api_id] = configuracao
            self._perfis_vivos = None
        if isinstance(motor, MotorReal):
            motor.refazer_cota = partial(self._refazer_cota, plano.api_id)
        estado = registro.get("estado") or {}
        sem_npu = self._sem_npu_sessao or registro.get("sem_npu") or estado.get("sem_npu")
        print(f"Serving {plano.api_id} ({plano.vagas} slot{'s' if plano.vagas > 1 else ''} of {plano.contexto:,} tokens, "
              f"{plano.kv_cache.upper()} KV cache, {'GPU only' if sem_npu else 'NPU'})", flush=True)

    def _planejar_sozinho(self, espec: EspecificacaoModeloPedido, molde: dict[str, Any], registro: dict[str, Any],
                          livre: MemoriaLivre) -> tuple[PlanoModeloCoResidente, Path]:
        """Dimensiona o modelo que tem a máquina só para ele e monta a configuração do motor.

        @param espec Pedido. @param molde Molde. @param registro Registro do residente vivo.
        @param livre Memória livre com a sessão dele fechada.
        @return tuple Plano e configuração.
        @throws SystemExit Nenhuma combinação pedida cabe, ou opção que o motor recusa.
        @llmdoc A memória da GPU é a que o residente mediu ao terminar a carga (`estado.pronto.livre_GPU`), a base das
                combinações do molde. Se havia outro modelo na memória naquela hora, ela já não vale, e entra a medida de agora.
        """
        pronto = ((registro.get("estado") or {}).get("pronto") or {}).get("livre_GPU")
        livre_gpu = pronto if isinstance(pronto, int) and espec.modelo_id not in self._subidos_com_vizinho else livre.gpu
        vagas, contexto, kv = modulo_pacote.escolher_perfil(
            molde, espec.vagas, espec.contexto, livre_gpu, livre.ram, kv_cache=espec.kv_cache, kv_pool_tokens=espec.kv_pool,
            incluir_yarn=espec.usar_yarn, conferir_memoria=espec.conferir_memoria)
        gdn = espec.gdn_mxfp4
        caminho_registro = modulo_residente.caminho_registro_modelo(self.pasta_dados_residente, espec.modelo_id)
        configuracao = modulo_pacote.montar_configuracao(
            molde, caminho_registro, registro, vagas, contexto, self._pasta_pacote(espec.modelo_id),
            self.pasta_dados_motor / "multimodelo", gdn, "fast" if gdn != 0 else "normal", kv_cache=kv,
            kv_pool_tokens=espec.kv_pool, usar_yarn=espec.usar_yarn, modo_eco=bool(espec.modo_eco or registro.get("modo_eco")),
            sem_npu=self._sem_npu_sessao, identificador_posse=espec.modelo_id, kv_preguicoso=self._kv_preguicoso)
        medida = modulo_pacote.memoria_combinacao(molde, vagas, contexto, kv_cache=kv, kv_pool_tokens=espec.kv_pool)
        medida = medida or {"gpu_gib": 0.0, "host_gib": 0.0}
        return PlanoModeloCoResidente(
            modelo_id=espec.modelo_id, api_id=espec.api_id, modo="fast" if gdn != 0 else "normal", gdn_mxfp4=gdn, vagas=vagas,
            contexto=contexto, kv_cache=kv, orcamento_gpu_mb=math.ceil(float(medida["gpu_gib"]) * 1024),
            orcamento_ram_gb=DEGRAU_RAM_XRT_128_GB, bos_xrt_estimados_gib=float(medida["host_gib"]), lote_kv_paginas=None,
            quente_linhas=None, multi_residente=False, registro_residente=caminho_registro), configuracao

    def _montar_co_residente(self, espec: EspecificacaoModeloPedido, molde: dict[str, Any], registro: dict[str, Any],
                             plano: PlanoModeloCoResidente) -> Path:
        """Monta a configuração do motor de um modelo que divide a memória (`montar_configuracao_co_residente`)."""
        return montar_configuracao_co_residente(
            molde,
            registro,
            plano,
            pasta_pacote=self._pasta_pacote(plano.modelo_id),
            pasta_motor_multi=self.pasta_dados_motor / "multimodelo",
            usar_yarn=espec.usar_yarn,
            modo_eco=bool(espec.modo_eco or registro.get("modo_eco")),
            sem_npu=self._sem_npu_sessao,
        )

    def _planejar_ao_lado(self, espec: EspecificacaoModeloPedido, molde: dict[str, Any], livre: MemoriaLivre,
                          n_modelos: int) -> PlanoModeloCoResidente:
        """Dimensiona um modelo com o que sobra dos outros, que não mudam.

        @param espec Pedido. @param molde Molde.
        @param livre Memória livre com a sessão dele fechada, já sem a cota das outras sessões fechadas.
        @param n_modelos Modelos carregados, contando este.
        @return PlanoModeloCoResidente Plano.
        @throws ErroOrcamentoMultimodelo Quando nada cabe.
        """
        ram_total = self._medidor_ram_total_gb()
        return planejar_particao_pos_pesos(
            [espec],
            {espec.modelo_id: molde},
            livre_gpu_pos_pesos_bytes=livre.gpu,
            livre_ram_pos_pesos_bytes=livre.ram,
            gpu_livre_da_ram_bytes=livre.gpu_da_ram,
            ram_total_host_gib=ram_total,
            pasta_dados_residente=self.pasta_dados_residente,
            forcar_multi_residente=True,
            degrau_ram_maximo=escolher_degrau_ram_xrt(n_modelos, ram_total, livre.ram),
            sem_npu=self._sem_npu_sessao,
        ).modelos[0]

    def _sessao_motor_ja_alocada(self, api_id: str, motor: Engine | None) -> bool:
        """Indica se a `SessaoTroca` de `api_id` já está aberta (`session == 'ready'`), ocupando sua arena na GPU."""
        alvo = motor
        if alvo is None and self.roteador is not None:
            alvo = self.roteador.loaded_queues().get(api_id)
        if alvo is None:
            return False
        try:
            estado = alvo.state()
        except Exception:
            return False
        if not isinstance(estado, dict):
            return False
        real_eng = estado.get("real_engine")
        return isinstance(real_eng, dict) and real_eng.get("session") == "ready"

    def _livre_sem_a_sessao(self, livre: MemoriaLivre, plano: PlanoModeloCoResidente, registro: dict[str, Any]) -> MemoriaLivre:
        """Memória livre que haverá quando a sessão aberta de um modelo fechar.

        @param livre Memória livre agora.
        @param plano Plano do modelo.
        @param registro Registro do residente dele.
        @return MemoriaLivre `livre` mais o que a sessão ocupa.
        @throws ModelLoadError 503 se a memória do residente não puder ser lida no Windows.
        @llmdoc No Windows é medido: o quanto o residente cresceu desde que terminou de carregar os pesos. Com a memória
                unificada, a GPU, os buffers da NPU e o resto da sessão saem da mesma RAM e contam nele. Nas sessões medidas em
                `benchmarks/results/windows/results_v3.0.0_win_93w.json`, isso dá de 0,1 a 0,6 GiB menos do que a RAM livre caiu. No Linux, a
                memória da GPU não aparece no processo, e vale a estimativa do plano.
        """
        if not modulo_plataforma.eh_windows():
            return livre._replace(gpu=livre.gpu + int(plano.orcamento_gpu_mb) * MIB,
                                  ram=livre.ram + int(plano.bos_xrt_estimados_gib * GIB))
        try:
            agora = modulo_plataforma.memoria_processo_windows(int(registro["identidade_servidor_controle"]["PID"]))
            sessao = max(0, agora - int(registro["estado"]["pronto"]["conjunto_host"]))
        except (KeyError, TypeError, OSError) as erro:
            raise ModelLoadError(503, f"Cannot measure the memory used by the session of '{plano.api_id}': "
                                      f"{type(erro).__name__}: {erro}") from erro
        return MemoriaLivre(livre.gpu + sessao, livre.ram + sessao, livre.gpu_da_ram + sessao)

    def _memoria_comprometida_nao_alocada_bytes(self, exceto: str | None = None) -> tuple[int, int]:
        """Soma as cotas de GPU e de RAM do host apenas dos motores ativos cuja `SessaoTroca` ainda não está `ready`.

        @param exceto Modelo fora da soma, por ser o que está sendo planejado.
        @return tuple[int, int] `(gpu, ram)` em bytes, reservados para sessões fechadas ainda não refletidas na memória
                livre atual.
        @llmdoc Impede descontar duas vezes a arena de modelos cuja sessão já está aberta (`session == 'ready'`).
        """
        with self._trava:
            pares = [
                (api_id, plano, self._motores_ativos.get(api_id))
                for api_id, plano in self._planos_ativos.items() if api_id != exceto
            ]
        fechados = [plano for api_id, plano, motor in pares if not self._sessao_motor_ja_alocada(api_id, motor)]
        return (sum(int(plano.orcamento_gpu_mb) * MIB for plano in fechados),
                sum(int(plano.bos_xrt_estimados_gib * GIB) for plano in fechados))

    def _refazer_cota(self, api_id: str) -> Path | None:
        """Refaz a cota de um modelo carregado com a memória livre de agora, nas mesmas vagas e no mesmo contexto.

        @param api_id ID público do modelo, com a sessão fechada.
        @return Path | None Configuração da sessão que vai abrir; None deixa a que o motor já tem: o modelo saiu, ou está
                sozinho desde a carga.
        @llmdoc Chamado pelo `MotorReal` antes de abrir cada sessão, para a cota acompanhar os modelos que saíram ou
                entraram depois da carga. O pool KV, as linhas quentes e o rascunhador mudam; as vagas e o contexto, que os
                clientes já conhecem, não. O modelo que ficou sozinho volta a ter a máquina inteira. Enquanto outro entra ou
                sai, espera: a memória ainda está mudando. Sem caber agora com as margens, vale o último plano dele.
        """
        while True:
            roteador = self.roteador
            if roteador is not None:
                roteador.wait_for_change(api_id)
            with self._trava_cota:
                if roteador is None or roteador.wait_for_change(api_id, 0):
                    return self._cota_de_agora(api_id)

    def _cota_de_agora(self, api_id: str) -> Path | None:
        """Calcula e registra a cota de `_refazer_cota`, com a memória parada."""
        with self._trava:
            plano = self._planos_ativos.get(api_id)
            reg = self._registros_ativos.get(api_id)
            em_vigor = self._configs_ativas.get(api_id)
            registros = list(self._registros_ativos.values())
            n_ativos = len(self._planos_ativos)
        if plano is None or reg is None or (n_ativos == 1 and not plano.multi_residente):
            return None
        espec = self._espec_do_plano(plano)
        molde = self._carregar_molde(plano.modelo_id)
        livre = self._obter_memoria_livre_atual(registros).reservar(
            *self._memoria_comprometida_nao_alocada_bytes(exceto=api_id))
        novo: PlanoModeloCoResidente | None = None
        if n_ativos == 1:
            try:
                novo, caminho = self._planejar_sozinho(espec, molde, reg, livre)
            except SystemExit:
                novo = None
        if novo is None:
            try:
                novo = self._planejar_ao_lado(espec, molde, livre, n_ativos)
            except ErroOrcamentoMultimodelo:
                return em_vigor
            caminho = self._montar_co_residente(espec, molde, reg, novo)
        with self._trava:
            if api_id in self._planos_ativos:
                self._planos_ativos[api_id] = novo
                self._configs_ativas[api_id] = caminho
        return caminho

    def _validar_preflight_roteador(self, id_modelo_alvo: str, perfil: str | None = None) -> None:
        """Callback `preflight_check` do `MultiEngineRouter`: valida pesos, motor e perfil antes de qualquer descarga.

        @param id_modelo_alvo ID público canônico. @param perfil Perfil pedido, ou None.
        @throws ModelLoadError As de `_validar_instalacao_antes_de_carga` e `_pedido_com_perfil`; 507 com o perfil que não cabe
                no lugar do atual de um modelo carregado.
        """
        espec = self._normalizar_pedido_sessao(id_modelo_alvo)
        molde = self._validar_instalacao_antes_de_carga(espec)
        if perfil is None:
            return
        espec = self._pedido_com_perfil(espec, molde, perfil)
        if id_modelo_alvo in self._planos_ativos:
            codigo = catalogo_modelos.codigo_producao(espec.modelo_id, "fast" if espec.gdn_mxfp4 != 0 else "normal",
                                                      espec.vagas, espec.contexto)
            fora = next((p for p in self.perfis_catalogo()[id_modelo_alvo]["unavailable"] if p["production"] == codigo), None)
            if fora is not None:
                raise ModelLoadError(507, f"Profile {perfil} of {espec.api_id} does not fit now: {fora['reason']}")

    def _motivo_indisponivel(self, id_modelo: str) -> str | None:
        """Diz por que um id do catálogo não pode ser oferecido para carga.

        @param id_modelo ID público do catálogo.
        @return str | None Motivo em inglês; None quando dá para carregar.
        @llmdoc Responde a cada leitura da lista de modelos, por isso só olha pastas e registros. A conferência completa
                (pesos, pacote, NPU) é a do pedido que carrega (`_validar_preflight_roteador`).
        """
        from . import cli

        if self._id_servido(id_modelo) != id_modelo:
            return "this server runs in --eco-mode, which needs the fast mode of this model"
        espec = self._normalizar_pedido_sessao(id_modelo)
        try:
            modelo = cli.modelo_por_id(espec.modelo_id)
        except SystemExit:
            return "its import record is missing or invalid in the weights folder in use"
        pesos = (self.pasta_pesos or cli.pasta_pesos_raiz()) / espec.modelo_id
        if not pesos.is_dir() or not (self._pasta_pacote(espec.modelo_id) / modulo_pacote.NOME_DLL_MOTOR).is_file():
            return f"not downloaded, or its engine is not installed: run 'napkin pull {variantes.id_motor(modelo)}'"
        try:
            vivo = self._consultor_residente(self.pasta_dados_residente, espec.modelo_id)
        except SystemExit as erro:
            return str(erro)
        if vivo is None or self._outro_modo_carregado(espec):
            return None
        if int((vivo.get("estado") or {}).get("gdn_mxfp4_modo", 0)) != espec.gdn_mxfp4:
            return f"a resident outside this server holds the other mode: 'napkin resident --stop --model {espec.modelo_id}'"
        inutilizado = modulo_residente.motivo_inutilizado(self.pasta_dados_residente, {"modelo": espec.modelo_id, **vivo})
        return None if inutilizado is None else f"its resident accepts no new session after an engine error ({inutilizado})"

    def perfis_catalogo(self, somente_cache: bool = False) -> dict[str, dict[str, Any]]:
        """Perfis de vagas e contexto que cada modelo do catálogo pode ter agora, para o `ControladorCatalogo`.

        @param somente_cache Verdadeiro devolve a última resposta, sem medir a memória, se houver uma.
        @return dict `{id_modelo: {profiles, unavailable, default_production, dll_por_producao}}`.
        @llmdoc No modelo carregado, a combinação que não caberia no lugar da sessão dele fica em `unavailable`, com a conta. Nos
                outros, todas são oferecidas: a memória deles só se sabe depois da carga, que confere de novo. O modelo que não
                pode ser lido, como o importado que saiu da pasta de pesos, fica sem perfis e com o motivo; os outros seguem.
        """
        guardados = self._perfis_vivos
        if guardados is not None and (somente_cache or time.monotonic() - guardados[0] < VALIDADE_PERFIS_S):
            return guardados[1]
        with self._trava:
            planos = dict(self._planos_ativos)
            registros = dict(self._registros_ativos)
        medida = self._obter_memoria_livre_atual(list(registros.values())) if planos else None
        perfis = {}
        for base in catalogo_modelos.modelos_catalogo():
            plano = planos.get(base["id"])
            motivo = None if plano is not None else self._motivo_indisponivel(base["id"])
            if motivo is None:
                try:
                    perfis[base["id"]] = self._perfis_do_modelo(base["id"], plano, registros.get(base["id"]), medida, len(planos))
                    continue
                except SystemExit as erro:
                    motivo = str(erro)
            perfis[base["id"]] = {"profiles": [], "unavailable": [{"production": None, "reason": motivo}],
                                  "default_production": None, "dll_por_producao": {}}
        self._perfis_vivos = (time.monotonic(), perfis)
        return perfis

    def _perfis_do_modelo(self, id_modelo: str, plano: PlanoModeloCoResidente | None, registro: dict[str, Any] | None,
                          medida: MemoriaLivre | None, n_modelos: int) -> dict[str, Any]:
        """Perfis de um modelo que pode ser carregado, na forma de `perfis_catalogo`.

        @param id_modelo ID público. @param plano Plano dele, ou None fora da memória. @param registro Registro do residente.
        @param medida Memória livre agora. @param n_modelos Modelos carregados.
        @return dict Entrada do modelo.
        """
        espec = self._normalizar_pedido_sessao(id_modelo)
        molde = self._carregar_molde(espec.modelo_id)
        espec = self._pedido_com_perfil(espec, molde, None)
        dll = catalogo_modelos.chave_dll(str(self._pasta_pacote(espec.modelo_id) / modulo_pacote.NOME_DLL_MOTOR))
        livre = medida
        if plano is not None and livre is not None:
            livre = livre.reservar(*self._memoria_comprometida_nao_alocada_bytes(exceto=id_modelo))
            if self._sessao_motor_ja_alocada(id_modelo, self._motores_ativos.get(id_modelo)):
                livre = livre._replace(gpu=livre.gpu + plano.orcamento_gpu_mb * MIB,
                                       ram=livre.ram + int(plano.bos_xrt_estimados_gib * GIB))
        perfis: list[dict[str, Any]] = []
        indisponiveis: list[dict[str, Any]] = []
        dlls: dict[str, Any] = {}
        modo = "fast" if espec.gdn_mxfp4 != 0 else "normal"
        for vagas, contexto in modulo_pacote.combinacoes_medidas(molde, kv_cache=espec.kv_cache, incluir_yarn=espec.usar_yarn):
            codigo = catalogo_modelos.codigo_producao(espec.modelo_id, modo, vagas, contexto)
            dlls[codigo] = dll
            kv: str | None = None
            if plano is not None:
                try:
                    kv = (plano.kv_cache if (vagas, contexto) == (plano.vagas, plano.contexto)
                          else self._kv_do_perfil(replace(espec, vagas=vagas, contexto=contexto, kv_pool=None), molde, registro,
                                                  livre, n_modelos))
                except (SystemExit, ErroOrcamentoMultimodelo) as erro:
                    indisponiveis.append({"production": codigo, "reason": str(erro)})
                    continue
            perfis.append({"id": catalogo_modelos.id_perfil(vagas, contexto), "slots": vagas, "context": contexto,
                           "label": catalogo_modelos.rotulo_perfil(vagas, contexto, [kv] if kv else None),
                           "production": codigo, "switchable": True, "on_trial": False, "default": False})
        perfis.sort(key=lambda p: (p["context"], p["slots"]))
        vagas_padrao = plano.vagas if plano is not None else espec.vagas or int(molde["vagas_padrao"])
        padrao = max((p for p in perfis if p["slots"] == vagas_padrao), key=lambda p: p["context"], default=None)
        if padrao is not None:
            padrao["default"] = True
        return {"profiles": perfis, "unavailable": indisponiveis,
                "default_production": padrao["production"] if padrao is not None else None, "dll_por_producao": dlls}

    def _kv_do_perfil(self, espec: EspecificacaoModeloPedido, molde: dict[str, Any], registro: dict[str, Any] | None,
                      livre: MemoriaLivre | None, n_modelos: int) -> str:
        """KV com que um modelo carregado subiria num perfil, pela mesma conta da carga.

        @throws SystemExit ou ErroOrcamentoMultimodelo Quando o perfil não cabe.
        """
        assert registro is not None and livre is not None
        if n_modelos > 1:
            return self._planejar_ao_lado(espec, molde, livre, n_modelos).kv_cache
        pronto = ((registro.get("estado") or {}).get("pronto") or {}).get("livre_GPU")
        livre_gpu = pronto if isinstance(pronto, int) and espec.modelo_id not in self._subidos_com_vizinho else livre.gpu
        return modulo_pacote.escolher_perfil(molde, espec.vagas, espec.contexto, livre_gpu, livre.ram,
                                             kv_cache=espec.kv_cache, incluir_yarn=espec.usar_yarn)[2]

    def receitas(self) -> list[tuple[str, list[str]]]:
        """Modelos carregados e as opções de `napkin serve` que recriam cada um sozinho, para o `napkin update`.

        @return list `(id do catálogo, [id público, --slots, ...])` na ordem de carga.
        @llmdoc Consultada várias vezes por segundo (`estado_atualizacao.registrar_servidor`): só usa o que está na memória.
        """
        with self._trava:
            planos = list(self._planos_ativos.values())
        receitas = []
        for plano in planos:
            inicial = self._modelos_iniciais is None or plano.modelo_id in self._modelos_iniciais
            opcoes = [plano.api_id, "--slots", str(plano.vagas), "--context", str(plano.contexto), "--kv-cache", plano.kv_cache]
            if inicial and self._kv_pool_padrao is not None and self._kv_pool_padrao >= plano.contexto:
                opcoes += ["--kv-pool", str(self._kv_pool_padrao)]
            for ligada, opcao in ((inicial and self._usar_yarn_padrao, "--yarn"), (self._modo_eco_sessao, "--eco-mode"),
                                  (self._aplicar_potencia_sistema_sessao, "--apply-system-power"),
                                  (self._no_npu_pedido, "--no-npu"), (self._force_npu_sessao, "--force-npu"),
                                  (inicial and not self._conferir_memoria_padrao, "--no-memory-check")):
                if ligada:
                    opcoes.append(opcao)
            receitas.append((plano.modelo_id, opcoes))
        return receitas

    def _cabe_junto(self, id_modelo_alvo: str, residentes_simulados: Sequence[str] | None = None,
                    perfil: str | None = None) -> bool:
        """Predicado `memory_fits(target, kept_ids, profile)` do `MultiEngineRouter`: simula a folga com os modelos que ficam.

        @param id_modelo_alvo ID público canônico do modelo pedido.
        @param residentes_simulados IDs públicos que continuam carregados (ou `None` para todos os atuais).
        @param perfil Perfil pedido, ou None: aí valem as menores vagas, que são o recuo de `_carregar_com_espaco`.
        @return bool Verdadeiro quando a folga física (a atual mais a dos modelos que saem) comporta o alvo.
        @throws ModelLoadError Se os pesos/binários do modelo alvo não existirem ou houver conflito de modo residente.
        @llmdoc O modelo que tem a máquina só para ele conta pelo mínimo nas mesmas vagas e no mesmo contexto: quando outro
                entra, a sessão dele fecha (`_livre_sem_a_sessao`) e a memória é dividida de novo.
        """
        try:
            espec = self._normalizar_pedido_sessao(id_modelo_alvo)
            molde = self._validar_instalacao_antes_de_carga(espec)
            espec = self._pedido_com_perfil(replace(espec, vagas=None), molde, perfil)
            with self._trava:
                todos_planos = dict(self._planos_ativos)
                todos_regs = dict(self._registros_ativos)
                todos_motores = dict(self._motores_ativos)

            if residentes_simulados is None:
                mantidos = set(todos_planos.keys())
            else:
                mantidos = {mid for mid in residentes_simulados if mid in todos_planos}

            regs_atuais = list(todos_regs.values())
            if not regs_atuais and len(todos_planos) == 0:
                return True

            kv_ef = espec.kv_cache or ("fp8" if "fp8" in modulo_pacote.kv_caches_suportados(molde) else "bf16")
            piso_gib, _, _ = _minimo_gpu_modelo_gib(molde, espec, kv_ef)
            ja_residente_mantido = any(todos_planos[m].modelo_id == espec.modelo_id for m in mantidos) or (
                espec.modelo_id not in {p.modelo_id for p in todos_planos.values()}
                and self._consultor_residente(self.pasta_dados_residente, espec.modelo_id) is not None
            )
            bytes_pesos = 0 if ja_residente_mantido else self._pesos_estimados(espec.modelo_id)

            # Soma a reserva de sessões ainda fechadas dos modelos mantidos e credita as sessões que vão fechar e os pesos
            # dos modelos atuais que seriam descarregados fora de `mantidos`.
            livre = self._obter_memoria_livre_atual(regs_atuais)
            comprometido_mantidos = 0
            ram_comprometida_mantidos = 0
            credito_gpu = 0
            for api_id, plano_m in todos_planos.items():
                alocada = self._sessao_motor_ja_alocada(api_id, todos_motores.get(api_id))
                gpu_m, ram_m = int(plano_m.orcamento_gpu_mb) * MIB, int(plano_m.bos_xrt_estimados_gib * GIB)
                fica = api_id in mantidos
                if not fica:
                    credito_gpu += self._pesos_estimados(plano_m.modelo_id)
                if alocada and not (fica and plano_m.multi_residente):
                    livre = self._livre_sem_a_sessao(livre, plano_m, todos_regs[api_id])
                if fica and not plano_m.multi_residente:
                    molde_m = self._carregar_molde(plano_m.modelo_id)
                    piso_m, _, _ = _minimo_gpu_modelo_gib(molde_m, self._espec_do_plano(plano_m), plano_m.kv_cache)
                    comprometido_mantidos += int(piso_m * GIB) + 16 * MIB
                    ram_comprometida_mantidos += int(GIB * _custo_ram_host_modelo_gib(
                        molde_m, DEGRAU_RAM_XRT_48_GB, sem_npu=self._sem_npu_sessao))
                elif fica and not alocada:
                    comprometido_mantidos += gpu_m
                    ram_comprometida_mantidos += ram_m

            so_da_gpu = livre.gpu - livre.gpu_da_ram + credito_gpu - comprometido_mantidos
            precisa_gpu = bytes_pesos + int(piso_gib * GIB) + (16 * MIB)
            if so_da_gpu + livre.gpu_da_ram - int(MARGEM_GPU_SISTEMA_GIB * GIB) < precisa_gpu:
                return False

            # As duas margens são limites separados e o menor degrau basta, como em `planejar_particao_pos_pesos`.
            gpu_tirada_da_ram = max(0, precisa_gpu - so_da_gpu)
            sobra_ram_gib = (livre.ram - ram_comprometida_mantidos - gpu_tirada_da_ram) / GIB - MARGEM_RAM_SISTEMA_GIB
            folga_gib = FOLGA_CARGA_SOB_DEMANDA_GIB if mantidos else 0.0
            return sobra_ram_gib >= _custo_ram_host_modelo_gib(
                molde, DEGRAU_RAM_XRT_48_GB, sem_npu=self._sem_npu_sessao
            ) + folga_gib
        except ModelLoadError:
            raise
        except SystemExit as erro:
            raise ModelLoadError(503, str(erro) or f"load check exited for {id_modelo_alvo}") from None

    def _carregar_modelo(self, id_modelo_alvo: str, perfil: str | None = None) -> Engine:
        """Callback `loader` do `MultiEngineRouter`: carrega um modelo, ou o sobe de novo com outro perfil.

        @param id_modelo_alvo ID público canônico (ex.: `Qwen3.8-Flash-Next-fast`).
        @param perfil Vagas e contexto (`<vagas>x<contexto>`), ou None para o que couber.
        @return Engine `MotorReal` dimensionado com a memória livre depois dos pesos.
        @throws ModelLoadError 400 perfil inexistente, 409 modelo ao lado atendendo, 507 sem memória, 503 instalação,
                residente ou serviço encerrando; RuntimeError nas demais falhas.
        @llmdoc Sozinho na máquina, o modelo é dimensionado por `_planejar_sozinho`. Se o que está carregado tinha a máquina toda, a
                sessão dele fecha, e a memória é dividida entre os dois sem mudar as vagas nem o contexto dele. Com o
                residente do modelo já vivo (troca só de perfil), os pesos ficam onde estão, salvo se um erro da GPU o
                inutilizou: aí ele para e os pesos sobem de novo.
        """
        espec = self._normalizar_pedido_sessao(id_modelo_alvo)
        molde = self._validar_instalacao_antes_de_carga(espec)
        espec = self._pedido_com_perfil(espec, molde, perfil)
        reg_pre_alvo = self._consultor_residente(self.pasta_dados_residente, espec.modelo_id)
        pre_alvo_aplicou_host = (
            isinstance(reg_pre_alvo, dict)
            and bool(reg_pre_alvo.get("modo_eco"))
            and bool(reg_pre_alvo.get("aplicar_potencia_sistema"))
        )
        id_lease_fclk_carga: str | None = None
        aplicou_fclk_carga = False
        try:
            if espec.modo_eco:
                self.gerenciador_energia.verificar_subida_eco(
                    aplicar_no_host=bool(self._aplicar_potencia_sistema_sessao or pre_alvo_aplicou_host)
                )
            if self._usa_subidor_padrao and not self._sem_npu_sessao and not modulo_plataforma.eh_windows():
                from . import seguranca_npu

                id_lease_fclk_carga = seguranca_npu.gerar_id_instancia_lease_fclk()
                seguranca_npu.registrar_detentor_lease_fclk_linux(self.pasta_dados_residente, id_lease_fclk_carga)
                aplicou_fclk_carga = True
                try:
                    seguranca_npu.garantir_fclk_npu_subida_linux(
                        self.pasta_dados_residente,
                        no_npu=False,
                        force_npu=self._force_npu_sessao,
                        instancia_id=id_lease_fclk_carga,
                        pasta_residente=self.pasta_dados_residente,
                    )
                except SystemExit as erro_fclk:
                    raise ModelLoadError(503, str(erro_fclk) or "failed to pin Linux Strix Halo FCLK for NPU") from None
            with self._trava_mudanca:
                if self._encerrando.is_set():
                    raise ModelLoadError(503, f"Cannot load '{espec.api_id}': the server is stopping.")
                with self._trava_cota, self._trava:
                    anterior = self._motores_ativos.get(espec.api_id)
                    for tabela in (self._planos_ativos, self._registros_ativos, self._motores_ativos, self._configs_ativas):
                        tabela.pop(espec.api_id, None)
                    vizinho = next((p for p in self._planos_ativos.values() if not p.multi_residente), None)
                    if isinstance(anterior, MotorReal) and anterior.trava_retida:
                        self._motores_presos[espec.modelo_id] = anterior
                try:
                    self._soltar_motor_preso(espec.modelo_id, anterior)
                    if vizinho is not None:
                        self._fechar_sessao_do_vizinho(vizinho, espec)
                    return self._carregar_com_espaco(espec, molde, vizinho, perfil)
                finally:
                    self._perfis_vivos = None
        finally:
            if id_lease_fclk_carga is not None:
                from . import seguranca_npu

                seguranca_npu.remover_detentor_lease_fclk_linux(self.pasta_dados_residente, id_lease_fclk_carga)
            if aplicou_fclk_carga:
                from . import seguranca_npu

                seguranca_npu.restaurar_fclk_npu_se_nenhum_vivo(
                    self.pasta_dados_residente, pasta_residente=self.pasta_dados_residente
                )
            if espec.modo_eco:
                self.gerenciador_energia.limpar_pre_subida_eco()

    def _soltar_motor_preso(self, modelo_id: str, anterior: Engine | None) -> None:
        """Para o residente que não serve mais a um motor encerrado, para o modelo carregar de novo.

        @param modelo_id Id do modelo. @param anterior Motor que o modelo tinha até esta carga, já encerrado, ou None.
        @throws ModelLoadError 500 se o residente não para.
        @llmdoc É o do motor que ainda segura a trava da GPU, ou o que um erro da GPU inutilizou. Só com o processo fora some a
                dúvida sobre o estado da GPU que faz o `shut_down()` manter a trava. Os pesos sobem outra vez.
        """
        preso = modelo_id in self._motores_presos
        motor = self._motores_presos.get(modelo_id, anterior)
        if not isinstance(motor, MotorReal):
            return
        try:
            vivo = self._consultor_residente(self.pasta_dados_residente, modelo_id)
            if not preso and (vivo is None or modulo_residente.motivo_inutilizado(
                    self.pasta_dados_residente, {"modelo": modelo_id, **vivo}) is None):
                return
            self._motores_presos[modelo_id] = motor
            if vivo is not None:
                self._parar_residente(modelo_id)
        except SystemExit as erro:
            raise ModelLoadError(500, f"Failed to stop the resident of {modelo_id}, whose session did not end: {erro}") from None
        self.gerenciador_energia.liberar_lease(modelo_id)
        motor.soltar_trava_residente_parado()
        del self._motores_presos[modelo_id]

    def _fechar_sessao_do_vizinho(self, vizinho: PlanoModeloCoResidente, espec: EspecificacaoModeloPedido) -> None:
        """Fecha a sessão do modelo que tinha a máquina só para ele, antes de outro entrar.

        @param vizinho Plano dele. @param espec Pedido do modelo que entra.
        @throws ModelLoadError 409 com ele atendendo; 500 se a sessão não fecha direito.
        """
        motor = self._motores_ativos.get(vizinho.api_id)
        if not isinstance(motor, MotorReal):
            return
        try:
            fechou = motor.fechar_sessao_ociosa()
        except ErroResidente as erro:
            raise ModelLoadError(500, f"Failed to close the session of '{vizinho.api_id}': {erro}") from erro
        if not fechou:
            raise ModelLoadError(409, f"Cannot load '{espec.api_id}' now: '{vizinho.api_id}' is answering a request, and its "
                                      "memory has to be divided. Try again when it is idle.")

    def _carregar_com_espaco(self, espec: EspecificacaoModeloPedido, molde: dict[str, Any],
                             vizinho: PlanoModeloCoResidente | None, perfil: str | None) -> Engine:
        """Sobe o residente, divide a memória e cria o motor (`_carregar_modelo`).

        @param espec Pedido com o perfil aplicado. @param molde Molde.
        @param vizinho Plano do modelo que tinha a máquina só para ele, com a sessão já fechada, ou None.
        @param perfil Perfil escolhido pela pessoa, ou None.
        @return Engine Motor criado e registrado.
        """
        try:
            reg, subiu_agora = self._garantir_residente_fase1(espec)
        except BaseException:
            self.gerenciador_energia.limpar_pre_subida_eco()
            raise
        residente_pre_eco = (not subiu_agora) and bool(reg.get("modo_eco"))
        adquiriu_lease_sessao = False

        try:
            with self._trava:
                outros = len(self._planos_ativos)
            if subiu_agora:
                self._residentes_sob_guarda[espec.modelo_id] = reg["identidade_servidor_controle"]
                (self._subidos_com_vizinho.add if outros else self._subidos_com_vizinho.discard)(espec.modelo_id)
            if espec.modo_eco or residente_pre_eco:
                ident_ctrl = dict(reg["identidade_servidor_controle"])
                aplicar_deste = bool(
                    self._aplicar_potencia_sistema_sessao
                    or (residente_pre_eco and reg.get("aplicar_potencia_sistema"))
                )
                self.gerenciador_energia.adquirir_lease(
                    espec.modelo_id, ident_ctrl, aplicar_no_host=aplicar_deste
                )
                if not residente_pre_eco:
                    adquiriu_lease_sessao = True
                    with self._trava:
                        self._leases_eco_desta_sessao[espec.modelo_id] = ident_ctrl
            try:
                plano, configuracao, plano_vizinho = self._dividir_memoria(espec, molde, reg, vizinho)
            except (SystemExit, ErroOrcamentoMultimodelo):
                # As vagas de `--slots` valem para os modelos seguintes só enquanto couberem.
                if perfil is not None or espec.vagas is None:
                    raise
                plano, configuracao, plano_vizinho = self._dividir_memoria(replace(espec, vagas=None), molde, reg, vizinho)
            motor = self._fabrica_motor(configuracao, plano, reg)
        except BaseException as erro:
            if subiu_agora:
                self._parar_apos_falha(espec.modelo_id)
            if adquiriu_lease_sessao:
                with self._trava:
                    self._leases_eco_desta_sessao.pop(espec.modelo_id, None)
                try:
                    self.gerenciador_energia.liberar_lease(espec.modelo_id, reg.get("identidade_servidor_controle"))
                except BaseException:
                    pass
            if isinstance(erro, (SystemExit, ErroOrcamentoMultimodelo)):
                raise ModelLoadError(507, f"Cannot load '{espec.api_id}': {erro}.") from None
            raise

        if plano_vizinho is not None:
            assert vizinho is not None
            with self._trava:
                self._planos_ativos[vizinho.api_id], self._configs_ativas[vizinho.api_id] = plano_vizinho
        self._ativar(plano, reg, motor, configuracao)
        self._residentes_sob_guarda[espec.modelo_id] = reg["identidade_servidor_controle"]
        with self._trava:
            planos_atuais = list(self._planos_ativos.values())
        if self.roteador is not None:
            self.roteador.register_aliases(self._aliases_catalogo(planos_atuais))
        return motor

    def _dividir_memoria(
        self, espec: EspecificacaoModeloPedido, molde: dict[str, Any], registro: dict[str, Any],
        vizinho: PlanoModeloCoResidente | None,
    ) -> tuple[PlanoModeloCoResidente, Path, tuple[PlanoModeloCoResidente, Path] | None]:
        """Planeja o modelo que entra: sozinho, junto com o que tinha a máquina toda, ou com o que sobra dos outros.

        @param espec Pedido. @param molde Molde. @param registro Registro do residente já carregado.
        @param vizinho Plano do modelo que tinha a máquina só para ele, ou None.
        @return tuple Plano e configuração do modelo que entra, e os novos do `vizinho`, ou None.
        @throws SystemExit ou ErroOrcamentoMultimodelo Quando não cabe.
        """
        with self._trava:
            registros = [*self._registros_ativos.values(), registro]
            n_modelos = len(self._planos_ativos) + 1
            registro_vizinho = self._registros_ativos.get(vizinho.api_id) if vizinho is not None else None
        livre = self._obter_memoria_livre_atual(registros)
        if n_modelos == 1:
            return *self._planejar_sozinho(espec, molde, registro, livre), None
        if vizinho is None or registro_vizinho is None:
            livre = livre.reservar(*self._memoria_comprometida_nao_alocada_bytes())
            plano = self._planejar_ao_lado(espec, molde, livre, n_modelos)
            return plano, self._montar_co_residente(espec, molde, registro, plano), None
        espec_v, molde_v = self._espec_do_plano(vizinho), self._carregar_molde(vizinho.modelo_id)
        plano_v, plano = planejar_particao_pos_pesos(
            [espec_v, espec],
            {vizinho.modelo_id: molde_v, espec.modelo_id: molde},
            livre_gpu_pos_pesos_bytes=livre.gpu,
            livre_ram_pos_pesos_bytes=livre.ram,
            gpu_livre_da_ram_bytes=livre.gpu_da_ram,
            ram_total_host_gib=self._medidor_ram_total_gb(),
            pasta_dados_residente=self.pasta_dados_residente,
            sem_npu=self._sem_npu_sessao,
        ).modelos
        return (plano, self._montar_co_residente(espec, molde, registro, plano),
                (plano_v, self._montar_co_residente(espec_v, molde_v, registro_vizinho, plano_v)))

    def _descarregar_modelo(self, id_modelo: str, _motor: Engine) -> None:
        """Callback `unloader` do `MultiEngineRouter`: para o residente do modelo que saiu e libera seu lease eco.

        @param id_modelo ID público canônico removido pelo roteador (já com `in_flight == 0` e `shut_down()`).
        @param _motor Instância do motor já encerrada pela fila.
        @llmdoc A trava do motor só é solta aqui quando o residente para de verdade: `shut_down()` a deixa tomada se a
                troca não terminou limpa, e sem isto o mesmo modelo não carregaria de novo neste processo. Os apelidos são
                refeitos porque o da família apontava para o modo que saiu, e o id do modo normal, igual a ele em
                minúsculas, carregaria o `-fast`.
        """
        with self._trava_mudanca:
            self._descarregar_modelo_travado(id_modelo)

    def _descarregar_modelo_travado(self, id_modelo: str) -> None:
        """`_descarregar_modelo` com `_trava_mudanca`, que o encerramento espera.

        @param id_modelo ID público canônico.
        """
        with self._trava:
            plano = self._planos_ativos.pop(id_modelo, None)
            reg = self._registros_ativos.pop(id_modelo, None)
            motor = self._motores_ativos.pop(id_modelo, None)
            self._configs_ativas.pop(id_modelo, None)
            self._perfis_vivos = None
            planos_atuais = list(self._planos_ativos.values())
        if self.roteador is not None:
            self.roteador.register_aliases(self._aliases_catalogo(planos_atuais))
        familia = plano.modelo_id if plano is not None else self._normalizar_pedido_sessao(id_modelo).modelo_id
        with self._trava:
            self._leases_eco_desta_sessao.pop(familia, None)
        try:
            self._parar_residente(familia)
        except (SystemExit, Exception) as erro:
            if isinstance(motor, MotorReal) and motor.trava_retida:
                self._motores_presos[familia] = motor
            raise RuntimeError(str(erro) or f"failed to stop resident {familia}") from None
        else:
            if motor is not None:
                motor.soltar_trava_residente_parado()
        finally:
            identidade = reg.get("identidade_servidor_controle") if isinstance(reg, dict) else None
            self.gerenciador_energia.liberar_lease(familia, identidade)

    def encerrar(self, *, parar_residentes: bool = False) -> None:
        """Encerra todas as sessões de motores, libera os leases eco deste `serve` e opcionalmente para os residentes.

        @param parar_residentes Verdadeiro para parar os processos `napkin-resident` ativos e liberar todos os leases.
        @return None
        @throws RuntimeError Algum residente não parou, ou a carga ou descarga em curso não terminou em `PRAZO_MUDANCA_S`; os
                outros já foram parados, e os leases, liberados.
        @llmdoc Mesmo com `parar_residentes=False` (modo padrão de `napkin serve`), libera todos os leases `--eco-mode`
                adquiridos por este processo servidor (`_leases_eco_desta_sessao`), restaurando os limites de potência
                anteriores quando nenhum outro lease eco permanecer vivo. Com `parar_residentes=True`
                (`--stop-resident-on-exit` / `--lemonade`), para todos os residentes ativos e presos, solta suas travas
                locais e libera integralmente a memória unificada e o contexto da NPU XDNA 2. São os de
                `_residentes_sob_guarda`, que inclui o de uma descarga ou mudança de perfil que falhou, menos os que já
                estavam na memória, se o serviço não chegou a atender (`manter_reaproveitados`). Nos dois modos, a
                carga em curso é cancelada: o residente dela ainda não tem registro, e ninguém mais o encontraria.
        """
        self._encerrando.set()
        roteador, self.roteador = self.roteador, None
        if roteador is not None:
            roteador.shut_down()
        avisos: list[str] = []
        if self._trava_mudanca.acquire(timeout=PRAZO_MUDANCA_S):
            self._trava_mudanca.release()
        else:
            avisos.append(f"a model was still loading or unloading after {PRAZO_MUDANCA_S:.0f} s")
        if parar_residentes:
            falhas = self._parar_todos()
            if falhas:
                avisos.append(f"failed to unload {'; '.join(falhas)}")
        else:
            with self._trava:
                leases_sessao = list(self._leases_eco_desta_sessao.items())
                self._leases_eco_desta_sessao.clear()
                self._motores_ativos.clear()
            for modelo_id, ident in leases_sessao:
                self.gerenciador_energia.liberar_lease(modelo_id, ident)
        if avisos:
            raise RuntimeError(f"{'; '.join(avisos)}. Run 'napkin resident --stop' to try again")

    def _parar_todos(self) -> list[str]:
        """Para os residentes sob a guarda deste serviço e solta as travas e os leases deles.

        @return list[str] `<modelo>: <erro>` de cada um que não parou.
        """
        with self._trava:
            motores = {plano.modelo_id: self._motores_ativos.get(api_id) for api_id, plano in self._planos_ativos.items()}
            motores.update(self._motores_presos)
            if self.manter_reaproveitados:
                for familia in self._reaproveitados:
                    self._residentes_sob_guarda.pop(familia, None)
            guarda = dict(self._residentes_sob_guarda)
            a_parar = dict.fromkeys([*guarda, *self._motores_presos])
            leases_extras = list(self._leases_eco_desta_sessao.items())
            self._planos_ativos.clear()
            self._registros_ativos.clear()
            self._motores_ativos.clear()
            self._configs_ativas.clear()
            self._motores_presos.clear()
            self._leases_eco_desta_sessao.clear()
            self._perfis_vivos = None
        falhas: list[str] = []
        for familia in a_parar:
            motor = motores.get(familia)
            try:
                self._parar_residente(familia)
                if hasattr(motor, "soltar_trava_residente_parado"):
                    motor.soltar_trava_residente_parado()
            except (SystemExit, Exception) as erro:
                falhas.append(f"{familia}: {erro}")
            finally:
                self.gerenciador_energia.liberar_lease(familia, guarda.get(familia))
        for modelo_id, ident in leases_extras:
            if modelo_id not in a_parar:
                self.gerenciador_energia.liberar_lease(modelo_id, ident)
        return falhas
