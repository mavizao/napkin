"""Catálogo multi-modelo real e orquestração segura da troca entre modelos Qwen no HTTP 8080.

Responsabilidades:
- Fixar os nomes/IDs reais dos modelos servidos (`Qwen3.8-Flash-Next` e `Qwen4-35B-A3B`, cada um também no modo
  `-fast`, `gdn_mxfp4_modo` 1 ou 6 no Flash-Next e 3 no Qwen4), eliminando `mk395` como identificador de modelo em
  `/v1/models`, `/api/state`, `/api/models` e respostas da API.
- Recusar o id antigo `mk395` quando um cliente o pede em `model` (`recusa_modelo_legado`): os tradutores devolvem
  404 com a lista dos ids válidos, em inglês, sem mapeamento silencioso para o modelo ativo.
- Sob o `napkin serve`, ler o catálogo público que ele grava (FORMATO_CATALOGO_PUBLICO: modelos baixados com o motor
  instalado, modos e combinações medidas no molde, só as que cabem na memória livre no modelo carregado) e trocar
  encerrando o servidor com CODIGO_SAIDA_TROCA para o `napkin serve` trocar residente e configuração, 100% Windows.
- Sem catálogo nenhum (o servidor subido direto, sem o `napkin serve`), tratar o servidor como de modelo
  único: listar só o modelo ativo e recusar com 404 o pedido de outro modelo (`recusa_modelo_nao_servido`).
- Saber, pelo catálogo público, a produção padrão de cada modelo (`padroes` do catálogo, convertido para a chave
  interna CHAVE_PRODUCAO_PADRAO) e quais produções estão disponíveis para troca sob demanda.
- Reservar a fila durante a troca (`ServerControl.reserve_switch`) e liberá-la quando a troca
  conclui, falha ou expira (`_liberar_fila_se_reservada`). A troca só conclui com o destino no ar e o motor vivo
  saudável (`motor_saudavel`, o mesmo predicado do `GET /health`), pela mesma reconciliação em todas as rotas
  (`estado_troca`). As mensagens devolvidas ao cliente são em inglês.
- Serializar solicitações de troca (`POST /api/model/switch`), recusar troca durante geração/fila ativa ou
  troca concorrente, registrar estado persistente em arquivo JSON e disparar a troca pelo `napkin serve`
  (`_disparar_troca_publica`).
- Listar, por modelo, os perfis de vagas e contexto que o catálogo público traz (cada perfil é uma produção do
  modelo, com vagas, contexto por vaga e DLL do motor), e dizer qual está ativo pelo estado vivo do motor (vagas e
  contexto por vaga e, quando o motor a publica, a DLL), sem número fixo no código; a produção que não cabe na
  memória livre fica indisponível, com o motivo.
- Trocar de perfil pelo mesmo caminho da troca de modelo (`request_switch` com `profile`, ou `slots` e `context`):
  perfil diferente é produção diferente, com a mesma reserva da fila, o mesmo disparo e a mesma reconciliação.
- Explicar a recusa por estouro de contexto (`context_hint`): o limite do perfil ativo e o perfil do mesmo modelo que
  caberia ou, sem nenhum dele que caiba, o perfil de outro modelo que caberia, em inglês.
- Aplicar a regra do contexto acima de 262.144 (só com 1 vaga e até o `max_position_embeddings` dos pesos,
  `motor.real.conferir_contexto_do_perfil`) aos perfis pedidos na troca, com recusa explícita
  (`motivo_regra_contexto`).

@package napkin.server.catalogo_modelos
@llmdoc Catálogo multi-modelo e controlador de troca de produção; todas as dependências externas (arquivo de
        catálogo, arquivo de estado e disparador da troca) são injetáveis para validação completa em CPU.
"""

from __future__ import annotations

import json
import os
import re
import sys
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

from llm_http_server.contract import ServerControl, ModelSwitchError, profile_label

from ..troca import CODIGO_SAIDA_TROCA, FORMATO_CATALOGO_PUBLICO, VARIAVEL_CATALOGO, VARIAVEL_LANCADOR
from .motor.base import MODELO_PADRAO, id_no_modo_gdn, interpretar_modo_gdn_mxfp4
from .motor.real import CONTEXTO_MAXIMO_VARIAS_VAGAS

CAMINHO_CATALOGO_LINUX = os.environ.get(VARIAVEL_CATALOGO, "")
"""Caminho do catálogo público da troca (`NAPKIN_CATALOG_PATH`, posto pelo `napkin serve`); vazio sem a variável, e o
servidor é então de modelo único (`troca_de_modelo_configurada`)."""
# Estado da troca de modelo: padrão em `dados\troca-modelo-estado.json` do próprio clone (o mesmo arquivo visto
# do Windows e do WSL); as variáveis de ambiente apontam outro lugar.
_ESTADO_TROCA_PADRAO = Path(__file__).resolve().parents[2] / "dados" / "troca-modelo-estado.json"
CAMINHO_ESTADO_TROCA_WIN = os.environ.get("NAPKIN_SWITCH_STATE_WIN", str(_ESTADO_TROCA_PADRAO))
CAMINHO_ESTADO_TROCA_LINUX = os.environ.get("NAPKIN_SWITCH_STATE_LINUX", str(_ESTADO_TROCA_PADRAO))
EXPIRACAO_TROCA_S = 600.0
VALIDADE_PERFIS_S = 30.0
"""Por quanto tempo a leitura dos perfis do catálogo vale sem reler o disco; o `/api/state` e o SSE consultam o
perfil ativo a cada segundo, e a mudança do arquivo do catálogo invalida antes."""
CHAVE_PRODUCAO_PADRAO = "producao_padrao_por_modelo"
"""Chave interna, na forma lida do catálogo público (`_unificada_do_catalogo_publico`), com a produção padrão de cada
modelo: `{"<id do modelo>": "<produção>"}`, tirada dos `padroes` do catálogo. Um modelo de MODELOS_CATALOGO sem
entrada aqui não pode ser trocado."""

LADO_PUBLICO = "publico"
"""Lado dos perfis do catálogo público (FORMATO_CATALOGO_PUBLICO, gravado pelo `napkin serve` em
`dados\\motor\\catalogo-troca.json` e passado por `NAPKIN_CATALOG_PATH`): trocáveis pelo HTTP, pelo `napkin serve`
(`_disparar_troca_publica`)."""

_FASES_PUBLICAS = {"ocioso": "idle", "iniciando": "starting", "preparando": "preparing", "pausando_atual": "pausing_current",
                   "instalando_destino": "installing_target", "subindo_destino": "starting_target", "erro": "error"}
"""Fase do arquivo de estado da troca, que o `napkin serve` também grava, para a fase que a API publica."""

MODELOS_CATALOGO: tuple[dict[str, Any], ...] = (
    {
        "id": "Qwen3.8-Flash-Next",
        "name": "Qwen3.8-Flash-Next",
        "family": "qwen3.8-flash-next",
        "owned_by": "qwen",
        "description": "48 layers · hidden 2560 · 512 experts top-10 · batch 4×65k · NPU input",
        "layers": 48,
        "hidden": 2560,
        "experts": 512,
        "top_k": 10,
        "max_context": 65536,
        "slots": 4,
        "gdn_mxfp4_mode": 0,
        "aliases": ("qwen3.8-flash-next", "flash-next"),
    },
    {
        "id": "Qwen3.8-Flash-Next-fast",
        "name": "Qwen3.8-Flash-Next-fast",
        "family": "qwen3.8-flash-next",
        "owned_by": "qwen",
        "description": "Fast mode (gdn_mxfp4=6): GDN sem_ab + QSA + MTP dense in MXFP4 W4A16 · Delta-E8M0 · batch 4×65k · NPU input",
        "layers": 48,
        "hidden": 2560,
        "experts": 512,
        "top_k": 10,
        "max_context": 65536,
        "slots": 4,
        "gdn_mxfp4_mode": 1,
        "gdn_mxfp4_modes": (1, 6),
        "aliases": ("qwen3.8-flash-next-fast", "flash-next-fast"),
    },
    {
        "id": "Qwen4-35B-A3B",
        "name": "Qwen4-35B-A3B",
        "family": "qwen4-35b-a3b",
        "owned_by": "qwen",
        "description": "40 layers · hidden 2048 · 256 experts top-8 · batch 4×131k · pruned3 · NPU input · M8C=0",
        "layers": 40,
        "hidden": 2048,
        "experts": 256,
        "top_k": 8,
        "max_context": 131072,
        "slots": 4,
        "gdn_mxfp4_mode": 0,
        "aliases": ("qwen4-35b-a3b", "qwen4"),
    },
    {
        "id": "Qwen4-35B-A3B-fast",
        "name": "Qwen4-35B-A3B-fast",
        "family": "qwen4-35b-a3b",
        "owned_by": "qwen",
        "description": "Fast mode (gdn_mxfp4=3): GDN out_proj L00..L39 in MXFP4 W4A16 · batch 4×131k · pruned3 · NPU input",
        "layers": 40,
        "hidden": 2048,
        "experts": 256,
        "top_k": 8,
        "max_context": 131072,
        "slots": 4,
        "gdn_mxfp4_mode": 3,
        "aliases": ("qwen4-35b-a3b-fast", "qwen4-fast"),
    },
    {
        "id": "Mistral-5-Nano",
        "name": "Mistral-5-Nano",
        "family": "mistral-5-nano",
        "owned_by": "mistral",
        "description": "44 physical blocks (32 GDP + 8 DSA + 28 Latent MoE + 4 Dense) · hidden 3072 · 512 experts top-10 · FP8 KV · Pixtral 30L vision",
        "layers": 44,
        "hidden": 3072,
        "experts": 512,
        "top_k": 10,
        "max_context": 65536,
        "slots": 1,
        "gdn_mxfp4_mode": 0,
        "aliases": ("mistral-5-nano", "nemochonk", "nemochonk-nano"),
    },
    {
        "id": "Mistral-5-Nano-fast",
        "name": "Mistral-5-Nano-fast",
        "family": "mistral-5-nano",
        "owned_by": "mistral",
        "description": "Fast mode (gdn_mxfp4=6): GDP/DSA/FFN/Shared in MXFP4 W4A16 + lm_head INT8 · Delta-E8M0 · FP8 KV · Pixtral 30L vision",
        "layers": 44,
        "hidden": 3072,
        "experts": 512,
        "top_k": 10,
        "max_context": 65536,
        "slots": 1,
        "gdn_mxfp4_mode": 6,
        "gdn_mxfp4_modes": (6,),
        "aliases": ("mistral-5-nano-fast", "nemochonk-fast"),
    },
)

MENSAGEM_MOTOR_OCUPADO = ("The engine has a generation or queue in progress; wait for it to finish before switching "
                          "models.")

MODELO_LEGADO = "mk395"
"""Id antigo do servidor, aposentado pela superfície pública NAPKIN; pedido em `model`, é recusado com 404."""


def _modo_pertence_a_entrada(modo: int, entrada: dict[str, Any]) -> bool:
    """Verifica se o código `gdn_mxfp4_modo` vivo pertence à entrada catalogada.

    @param modo Código numérico `gdn_mxfp4_modo` (0..6) reportado pelo estado do motor.
    @param entrada Entrada de `MODELOS_CATALOGO`.
    @return bool True quando `modo` está entre os modos admitidos pela entrada (`gdn_mxfp4_modos` ou `gdn_mxfp4_modo`).
    @llmdoc Permite que tanto o modo 1 quanto o modo 6 (`qsa_sem_ab_moe_int8`) casem com `Qwen3.8-Flash-Next-fast`
            sem duplicar entradas no catálogo nem quebrar a reconciliação de troca.
    """
    modos = entrada.get("gdn_mxfp4_modes")
    if isinstance(modos, tuple):
        return modo in modos
    return modo == entrada["gdn_mxfp4_mode"]


def recusa_modelo_legado(modelo: Any) -> str | None:
    """Diz se o `model` pedido pelo cliente é o id antigo e devolve a mensagem de recusa.

    @param modelo Valor cru do campo `model` do corpo da requisição.
    @return Mensagem em inglês com os ids válidos quando o valor é `mk395` (sem diferença de caixa nem espaços nas
            pontas); None para qualquer outro valor.
    @llmdoc Ponto único da regra de compatibilidade dos tradutores Anthropic e OpenAI: o id antigo não é mapeado em
            silêncio para o modelo ativo; o cliente recebe erro claro e corrige o pedido. Outros nomes seguem a regra
            de cada tradutor (a Anthropic ecoa o nome pedido, a OpenAI responde com o id do modelo ativo).
    """
    if not isinstance(modelo, str) or modelo.strip().lower() != MODELO_LEGADO:
        return None
    validos = ", ".join(item["id"] for item in MODELOS_CATALOGO)
    return (f"model: '{modelo}' is a retired model id; use one of the model ids listed by GET /v1/models: "
            f"{validos}")


def troca_de_modelo_configurada(controlador: "ControladorTrocaModelo | None" = None) -> bool:
    """Diz se este servidor pode trocar de modelo (o catálogo da troca existe).

    @param controlador Controlador da troca (o catálogo dele); None usa o caminho padrão (`NAPKIN_CATALOG_PATH`).
    @return bool True quando o arquivo do catálogo existe.
    @llmdoc Sem catálogo (a rota pública do `napkin serve --model`, sem as variáveis: o caminho padrão não aponta
            para arquivo), o servidor é de modelo único: `GET /v1/models` lista só o modelo ativo e um pedido de outro
            modelo do catálogo é recusado (`recusa_modelo_nao_servido`).
    """
    caminho = controlador._caminho_catalogo if controlador is not None else _caminho_catalogo_padrao()
    return caminho.is_file()


def _familia_do_id(identificador: str) -> str | None:
    """Família (`familia` de MODELOS_CATALOGO) de um id de modelo, sem diferença de caixa.

    @param identificador Id pedido ou ativo.
    @return str | None Família, ou None para id fora do catálogo.
    """
    alvo = identificador.strip().lower()
    return next((item["family"] for item in MODELOS_CATALOGO if item["id"].lower() == alvo), None)


def recusa_modelo_nao_servido(modelo: Any, estado: dict,
                              controlador: "ControladorTrocaModelo | None" = None) -> str | None:
    """Diz se o `model` pedido não é o modelo carregado neste servidor de modelo único e devolve a recusa.

    @param modelo Valor cru do campo `model` do corpo.
    @param estado Estado do motor, ou só os campos de modelo dele.
    @param controlador Controlador da troca do servidor, ou None para o catálogo padrão.
    @return Mensagem em inglês quando o servidor é de modelo único e o pedido é de outro modelo do catálogo; None
            quando há troca configurada, quando `model` falta (cada tradutor trata), quando o id é do modelo
            carregado ou quando é um nome fora do catálogo.
    @throws o que `id_modelo_ativo` levantar: o servidor nunca responde em nome de um modelo que não sabe qual é.
    @llmdoc O mesmo modelo no outro modo de pesos (`Qwen3.8-Flash-Next` com o residente em `-fast`, ou o contrário)
            é aceito: o modo é do residente e não muda por pedido, e o `claude-wrapper.ps1`/`claude-wrapper.sh` pede o id base por padrão. Nome
            fora do catálogo (o `claude-…` de um cliente Anthropic, o `gpt-…` de um cliente OpenAI) segue a regra de
            cada tradutor: a Anthropic ecoa o nome, a OpenAI responde com o id ativo.
    """
    if not isinstance(modelo, str) or not modelo.strip() or troca_de_modelo_configurada(controlador):
        return None
    pedida = _familia_do_id(modelo)
    if pedida is None:
        return None
    ativo = id_modelo_ativo(estado)
    if _familia_do_id(ativo) == pedida:
        return None
    return (f"model: '{modelo}' is not loaded on this server, which serves '{ativo}' (see GET /v1/models). To serve "
            "another model: napkin resident --stop, napkin resident --model <id>, napkin serve --model <id>")


def _caminho_catalogo_padrao() -> Path:
    """Resolve o caminho do catálogo público da troca.

    @return Path de CAMINHO_CATALOGO_LINUX (`NAPKIN_CATALOG_PATH`); sem a variável, o diretório corrente, que não é
            arquivo (servidor de modelo único).
    """
    return Path(CAMINHO_CATALOGO_LINUX.strip())


def _caminho_estado_padrao() -> Path:
    """Resolve o caminho legível do arquivo persistente de estado da troca.

    @return Path do arquivo `troca-modelo-estado.json`.
    @llmdoc Compartilhado entre Windows e WSL; padrão em `dados\\troca-modelo-estado.json` do clone.
    """
    if os.name == "nt":
        return Path(CAMINHO_ESTADO_TROCA_WIN)
    return Path(CAMINHO_ESTADO_TROCA_LINUX)


def id_perfil(vagas: int, contexto: int) -> str:
    """Identificador público de um perfil de vagas, usado pela API e pelo seletor.

    @param vagas Número de vagas (requisições simultâneas).
    @param contexto Contexto por vaga, em tokens.
    @return str no formato `<vagas>x<contexto>` (ex.: `4x131072`).
    @llmdoc É o valor do campo `profile` em `POST /api/model/switch`.
    """
    return f"{vagas}x{contexto}"


def _melhor_perfil(perfis: list[dict[str, Any]]) -> dict[str, Any] | None:
    """O perfil de menor contexto e, no empate, o de mais vagas.

    @param perfis perfis que cabem no pedido (`_perfis_catalogo`).
    @return dict do perfil escolhido, ou None com a lista vazia.
    @llmdoc Critério único das dicas: o menor contexto que cabe deixa mais vagas livres, e no mesmo contexto mais
            vagas servem mais pedidos ao mesmo tempo (o 2 × 262.144 antes do 1 × 262.144).
    """
    return min(perfis, key=lambda p: (p["context"], -p["slots"])) if perfis else None


def motivo_regra_contexto(vagas: int, contexto: int, limite_pesos: int | None = None) -> str:
    """Texto em inglês da recusa de um perfil pela regra do contexto acima de 262.144.

    @param vagas número de vagas do perfil recusado.
    @param contexto contexto por vaga do perfil recusado.
    @param limite_pesos `max_position_embeddings` dos pesos quando é ele o motivo; None quando o motivo é ter mais
           de uma vaga.
    @return str com o perfil e a regra.
    @llmdoc Texto do 400 da troca pedida com `slots` e `context` (ou `profile`) fora da regra. A regra é a de
            `motor.real.conferir_contexto_do_perfil`.
    """
    if limite_pesos is None:
        return (f"profile {profile_label(vagas, contexto)} is refused: contexts above "
                f"{CONTEXTO_MAXIMO_VARIAS_VAGAS:,} tokens per slot are served only with 1 slot")
    return (f"profile {profile_label(vagas, contexto)} is refused: the context is above the "
            f"max_position_embeddings of the weights ({limite_pesos:,} tokens)")


def chave_dll(motor_dll: str | None) -> tuple[str, str] | None:
    """Chave de comparação de uma DLL do motor: pasta e nome do arquivo, em minúsculas.

    @param motor_dll caminho Windows ou POSIX da DLL, ou None.
    @return tupla `(pasta, nome)` ou None sem caminho.
    @llmdoc A mesma divisão do `active_model` do motor vivo (`dll_pasta` e `dll`, por `identificar_modelo_ativo`), que
            não publica o caminho inteiro. Pasta e nome distinguem as builds de produção (cada receita compila numa
            pasta nova).
    """
    if not motor_dll:
        return None
    partes = [p for p in str(motor_dll).replace("\\", "/").split("/") if p]
    if not partes:
        return None
    return (partes[-2].lower() if len(partes) >= 2 else "", partes[-1].lower())


def chave_dll_viva(estado_motor: Any) -> tuple[str, str] | None:
    """DLL do motor vivo, pela `active_model.dll_pasta` e `active_model.dll` do estado.

    @param estado_motor dict de `state()` (ou None).
    @return `chave_dll` da DLL viva, ou None quando o motor não a publica (motor simulado ou estado sem `active_model`).
    @llmdoc O `MotorReal` publica a DLL da troca (a do perfil de lote, inclusive o de uma vaga do perfil "1") por
            `identificar_modelo_ativo`.
    """
    ativo = estado_motor.get("active_model") if isinstance(estado_motor, dict) else None
    if not isinstance(ativo, dict) or not ativo.get("dll"):
        return None
    return chave_dll("%s/%s" % (ativo.get("dll_dir") or "", ativo["dll"]))


def resolver_entrada_catalogo(identificador: str | None) -> dict[str, Any] | None:
    """Procura uma entrada do catálogo real por ID, nome ou alias.

    @param identificador String informada pelo cliente ou pelo estado do motor.
    @return Cópia rasa da entrada de `MODELOS_CATALOGO`, ou None se não corresponder.
    @llmdoc Comparação case-insensitive; nunca resolve `"mk395"` como nome de modelo. O código de uma produção não
            entra aqui: as produções de cada modelo saem do catálogo público, lido pelo `ControladorTrocaModelo`.
    """
    chave = str(identificador or "").strip().lower()
    if not chave or chave == "mk395":
        return None
    for item in MODELOS_CATALOGO:
        if chave in (item["id"].lower(), item["name"].lower(), *item["aliases"]):
            return dict(item)
    return None


def modo_gdn_mxfp4_do_estado(estado_motor: Any) -> int:
    """Extrai o código `gdn_mxfp4_modo` (0..6) do estado vivo do motor ou de uma instância de motor.

    @param estado_motor Dicionário retornado por `motor.state()`, ou instância com `.state()`.
    @return int Código numérico 0..6 (0 quando ausente e modelo em modo padrão INT8).
    @throws ValueError Se um campo `gdn_mxfp4_modo`/`gdn_mxfp4` explícito contiver valor inválido.
    @llmdoc Usa `active_model.gdn_mxfp4_mode`, depois `gdn_mxfp4_mode` de topo e `gdn_mxfp4` booleano legado.
            Nunca engole erro de valor inválido (fail-loud). Quando nenhum campo explícito está presente mas
            o ID ativo já resolve para uma entrada `-fast` do catálogo, devolve o modo da entrada catalogada.
    """
    estado = estado_motor
    if not isinstance(estado, dict) and hasattr(estado_motor, "state"):
        try:
            estado = estado_motor.state()
        except Exception:
            estado = None
    if isinstance(estado, dict):
        ativo = estado.get("active_model")
        candidatos = [
            ativo.get("gdn_mxfp4_mode") if isinstance(ativo, dict) else None,
            estado.get("gdn_mxfp4_mode"),
            ativo.get("gdn_mxfp4") if isinstance(ativo, dict) else None,
            estado.get("gdn_mxfp4"),
        ]
        for candidato in candidatos:
            if candidato is None or candidato == "":
                continue
            return interpretar_modo_gdn_mxfp4(candidato)
        for texto in (
            ativo.get("id") if isinstance(ativo, dict) else None,
            estado.get("model"),
            estado.get("model_name"),
            ativo.get("name") if isinstance(ativo, dict) else None,
        ):
            entrada = resolver_entrada_catalogo(texto)
            if entrada is not None:
                return entrada["gdn_mxfp4_mode"]
    return 0


def motor_saudavel(estado_motor: Any) -> bool:
    """Diz se o motor vivo está saudável, pelo `state` do dicionário de `state()`.

    @param estado_motor Dicionário retornado por `state()` do motor ou da fila.
    @return bool False quando o motor está no estado `erro`; True nos demais.
    @throws TypeError estado que não é dicionário: a saúde nunca é presumida.
    @llmdoc Predicado único da saúde do motor: o `GET /health` responde 503 com ele falso, e a reconciliação da troca
            de modelo ou de perfil (`ControladorTrocaModelo.estado_troca`) não conclui uma troca enquanto ele for
            falso, mesmo com o modelo, o perfil e a DLL do destino já no ar.
    """
    if not isinstance(estado_motor, dict):
        raise TypeError("engine health needs the state() dictionary, got %r" % (type(estado_motor).__name__,))
    return estado_motor.get("state") != "error"


def id_modelo_ativo(motor_ou_estado: Any) -> str:
    """Obtém o ID real do modelo ativo a partir de um motor ou dicionário de estado.

    @param motor_ou_estado Instância de `Engine` ou dict retornado por `state()`.
    @return Nome/ID real do modelo ativo (ex.: `Qwen3.8-Flash-Next`, `Qwen3.8-Flash-Next-fast`, `Qwen4-35B-A3B` ou `Qwen4-35B-A3B-fast`).
    @llmdoc Nunca retorna `"mk395"` quando há nome real; prioriza `active_model.id` e tenta resolver todos os
            candidatos no catálogo antes de cair num nome customizado fora do catálogo. Do objeto, lê
            `model_metadata()` quando existir (as chaves de modelo do `state()`, sem montar o estado inteiro:
            o `active_model` do `MotorReal` traz o `gdn_mxfp4_mode`) e `state()` nos demais.
            O erro dessa leitura sobe para quem chama: o ID nunca vira o modelo padrão por causa de uma falha.
    @throws o que `model_metadata()` ou `state()` levantar (por exemplo ValueError de `gdn_mxfp4_mode` inválido);
            ValueError campos do modo `-fast` inválidos no estado (`modo_gdn_mxfp4_do_estado`).
    """
    estado = motor_ou_estado
    if not isinstance(estado, dict):
        obter = getattr(motor_ou_estado, "model_metadata", None)
        if obter is None:
            obter = getattr(motor_ou_estado, "state", None)
        if obter is not None:
            estado = obter()
    modo_gdn = modo_gdn_mxfp4_do_estado(estado)
    if isinstance(estado, dict):
        ativo = estado.get("active_model")
        candidatos = [
            ativo.get("id") if isinstance(ativo, dict) else None,
            estado.get("model"),
            estado.get("model_name"),
            ativo.get("name") if isinstance(ativo, dict) else None,
        ]
        primeiro_fallback: str | None = None
        for candidato in candidatos:
            if not candidato:
                continue
            texto = str(candidato).strip()
            if not texto or texto.lower() == "mk395":
                continue
            if primeiro_fallback is None:
                primeiro_fallback = texto
            entrada = resolver_entrada_catalogo(texto)
            if entrada is not None:
                if modo_gdn != 0 and entrada["gdn_mxfp4_mode"] == 0:
                    return id_no_modo_gdn(entrada["id"], modo_gdn)
                return entrada["id"]
        if primeiro_fallback is not None:
            return primeiro_fallback
    return id_no_modo_gdn(MODELO_PADRAO, modo_gdn) if modo_gdn != 0 else MODELO_PADRAO


def _id_publico(familia: str, modo: str) -> str | None:
    """Id de MODELOS_CATALOGO de um modelo do catálogo dos modelos num modo.

    @param familia Id do catálogo dos modelos (`qwen4-35b-a3b`), a `familia` de MODELOS_CATALOGO.
    @param modo `normal` ou `fast`.
    @return str | None Id público (`Qwen4-35B-A3B-fast`), ou None sem entrada.
    """
    rapido = modo == "fast"
    return next((m["id"] for m in MODELOS_CATALOGO
                 if m["family"] == familia and (m["gdn_mxfp4_mode"] != 0) == rapido), None)


def _unificada_do_catalogo_publico(dados: dict[str, Any]) -> dict[str, Any]:
    """Converte o catálogo público do `napkin serve` na forma interna que o controlador lê.

    @param dados Conteúdo do catálogo público (`formato` FORMATO_CATALOGO_PUBLICO): `producoes` com `familia`, `modo`,
           `vagas`, `contexto`, `motor_dll`, `cabe` e `motivo` de cada código, e `padroes` (`<familia>:<modo>` →
           código).
    @return dict `{formato, producoes, producao_padrao_por_modelo}`; cada produção ganha `modelo` (id público) e
            `lado` LADO_PUBLICO.
    @throws ValueError produção com campo obrigatório ausente ou de tipo errado: o catálogo é gerado pela CLI, e um
            arquivo fora da forma é erro, não lista vazia.
    @llmdoc Produção de família ou modo sem entrada em MODELOS_CATALOGO fica de fora, com o motivo no stderr.
    """
    producoes: dict[str, dict[str, Any]] = {}
    for codigo, cfg in (dados.get("producoes") or {}).items():
        if (not isinstance(cfg, dict) or not isinstance(cfg.get("vagas"), int)
                or not isinstance(cfg.get("contexto"), int) or not isinstance(cfg.get("motor_dll"), str)
                or cfg.get("cabe") not in (True, False, None)):
            raise ValueError(f"public switch catalog: production {codigo!r} is malformed: {cfg!r}")
        modelo = _id_publico(str(cfg.get("familia")), str(cfg.get("modo")))
        if modelo is None:
            print(f"catalogo_modelos: public production {codigo} has no model in the catalog", file=sys.stderr)
            continue
        producoes[codigo] = dict(cfg, modelo=modelo, lado=LADO_PUBLICO)
    padroes = {}
    for chave, codigo in (dados.get("padroes") or {}).items():
        familia, _, modo = str(chave).partition(":")
        modelo = _id_publico(familia, modo)
        if modelo is not None and codigo in producoes:
            padroes[modelo] = codigo
    return {"formato": FORMATO_CATALOGO_PUBLICO, "producoes": producoes, CHAVE_PRODUCAO_PADRAO: padroes}


def _perfis_do_catalogo_publico(dados: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """Perfis de cada modelo pelo catálogo público, na forma de `ControladorTrocaModelo._perfis_catalogo`.

    @param dados Saída de `_unificada_do_catalogo_publico`.
    @return dict `{id_modelo: {perfis, indisponiveis, producao_padrao, dll_por_producao}}`.
    @llmdoc O perfil que não cabe na memória livre (`cabe` falso, só calculado para o modelo carregado) vai a
            `indisponiveis` com o motivo da CLI; o de modelo não carregado (`cabe` None) é oferecido, e a conferência
            de memória acontece depois da carga, no `napkin serve`, que volta à origem se ele não couber. Modelo sem
            nenhuma produção (não baixado, ou sem o motor instalado) fica indisponível com o comando que resolve.
    """
    producoes = dados["producoes"]
    padroes = dados[CHAVE_PRODUCAO_PADRAO]
    resultado: dict[str, dict[str, Any]] = {}
    for base in MODELOS_CATALOGO:
        padrao = padroes.get(base["id"])
        perfis: list[dict[str, Any]] = []
        indisponiveis: list[dict[str, Any]] = []
        dlls: dict[str, tuple[str, str] | None] = {}
        for codigo in sorted(c for c, cfg in producoes.items() if cfg["modelo"] == base["id"]):
            cfg = producoes[codigo]
            dlls[codigo] = chave_dll(cfg["motor_dll"])
            if cfg["cabe"] is False:
                indisponiveis.append({"production": codigo, "reason": cfg.get("motivo") or "does not fit the free "
                                                                                          "memory"})
                continue
            perfis.append({"id": id_perfil(cfg["vagas"], cfg["contexto"]), "slots": cfg["vagas"],
                           "context": cfg["contexto"], "label": profile_label(cfg["vagas"], cfg["contexto"]),
                           "production": codigo, "side": LADO_PUBLICO, "switchable": True, "on_trial": False,
                           "default": codigo == padrao})
        if not perfis and not indisponiveis:
            indisponiveis.append({"production": None, "reason": f"not downloaded, or its engine is not installed: run "
                                                              f"'napkin pull {base['family']}'"})
        perfis.sort(key=lambda p: (p["context"], p["slots"]))
        if padrao is not None and not any(p["production"] == padrao for p in perfis):
            padrao = None
        resultado[base["id"]] = {"profiles": perfis, "unavailable": indisponiveis, "default_production": padrao,
                                 "dll_por_producao": dlls}
    return resultado


class ControladorTrocaModelo:
    """Expõe o catálogo real de modelos Qwen e coordena o chaveamento autenticado no HTTP 8080.

    @llmdoc Sob o `napkin serve`, usa o catálogo público (FORMATO_CATALOGO_PUBLICO) e `_disparar_troca_publica`, 100%
            Windows; em testes em CPU recebe catálogo, arquivo de estado e executor falsos sem tocar GPU nem processos
            do sistema.
    """

    def __init__(
        self,
        caminho_catalogo: Path | str | None = None,
        caminho_estado: Path | str | None = None,
        executor: Callable[[dict[str, Any], str, str, Path], None] | None = None,
        habilitar_troca: bool | None = None,
    ) -> None:
        """Inicializa o controlador com caminhos e executor opcionais.

        @param caminho_catalogo Caminho do catálogo público da troca (None usa `NAPKIN_CATALOG_PATH`).
        @param caminho_estado Caminho para `troca-modelo-estado.json` (None usa o padrão do clone).
        @param executor Callback `(entrada, rotulo, pasta_exec, caminho_estado) -> None` para lançar a troca; None
               encerra o servidor para o `napkin serve` a fazer (`_disparar_troca_publica`).
        @param habilitar_troca Força habilitar/desabilitar a troca; None habilita no Windows, quando há executor ou sob
               o `napkin serve` (VARIAVEL_LANCADOR).
        @return None
        @llmdoc Protegido por `threading.RLock` contra pedidos concorrentes de troca e leituras durante a reserva.
                `_conclusao_vista` guarda a troca (`producao`, `rotulo`) que este processo já deu como concluída, para
                a conclusão não voltar atrás se o motor entrar em erro antes de o `napkin serve` regravar o arquivo.
        """
        self._caminho_catalogo = Path(caminho_catalogo) if caminho_catalogo is not None else _caminho_catalogo_padrao()
        self._caminho_estado = Path(caminho_estado) if caminho_estado is not None else _caminho_estado_padrao()
        self._executor = executor
        if habilitar_troca is None:
            self.enabled = executor is not None or os.name == "nt" or os.environ.get(VARIAVEL_LANCADOR) == "1"
        else:
            self.enabled = bool(habilitar_troca)
        self.timeout_s = EXPIRACAO_TROCA_S
        self._trava = threading.RLock()
        self._controle: ServerControl | None = None
        self._fila_reservada = False
        self._cache_perfis: tuple[Any, float, dict[str, dict[str, Any]]] | None = None
        self._leitura_vazia: tuple[float, dict[str, dict[str, Any]]] | None = None
        self._troca_pedida: dict[str, Any] | None = None
        self._conclusao_vista: tuple[Any, Any] | None = None
        self._modelos_por_producao: dict[str, tuple[Any, str | None, tuple[str, str] | None,
                                                    dict[str, Any] | None]] = {}

    def bind(self, controle: ServerControl) -> None:
        """Recebe o controle do servidor, uma vez, antes de ele atender.

        @param controle Estado do motor, reserva da fila e encerramento.
        """
        self._controle = controle

    def refuse_model(self, modelo: str, estado: dict[str, Any]) -> str | None:
        """Recusa em inglês do `model` que este servidor não atende, ou None para aceitá-lo.

        @param modelo Nome pedido pelo cliente.
        @param estado Campos de modelo do motor.
        """
        return recusa_modelo_legado(modelo) or recusa_modelo_nao_servido(modelo, estado, self)

    def _disparar_troca_publica(self, entrada: dict[str, Any], rotulo: str, pasta_exec: str,
                                caminho_estado: Path) -> None:
        """Encerra o servidor para o `napkin serve` trocar residente e configuração.

        @param entrada Entrada validada do catálogo. @param rotulo Nome da troca.
        @param pasta_exec Não usado (a troca pública registra no console do `napkin serve`).
        @param caminho_estado Arquivo de estado já gravado pelo `solicitar` com o destino.
        @throws ErroTrocaModelo 501 servidor que não roda sob o `napkin serve`.
        @llmdoc O `napkin serve` (o processo da CLI no console de quem o abriu) lê o destino do arquivo de estado, para e
                sobe o residente quando o modelo ou o modo mudam, monta a configuração do perfil e sobe o servidor de novo
                no mesmo console, gravando as fases no mesmo arquivo. A resposta 202 sai antes do encerramento, que passa
                pela saída comum do servidor e fecha a sessão com o residente.
        """
        if self._controle is None or os.environ.get(VARIAVEL_LANCADOR) != "1":
            raise ModelSwitchError(501, "This server was not started by 'napkin serve', so it cannot switch models; "
                                       "start it with 'napkin serve'.")
        print("napkin.server: model switch requested; handing over to napkin serve ...", flush=True)
        self._controle.request_stop(CODIGO_SAIDA_TROCA)

    def _perfis_catalogo(self, somente_cache: bool = False) -> dict[str, dict[str, Any]]:
        """Monta, por modelo do catálogo, os perfis de vagas que o catálogo público traz.

        @param somente_cache True devolve a última leitura boa sem tocar no disco; sem nenhuma, lê o disco no máximo
               uma vez a cada VALIDADE_PERFIS_S (entre as tentativas devolve a última leitura vazia); usado pelo
               `/api/state`, pelo SSE e pela reconciliação, que rodam a cada segundo.
        @return dict `{id_modelo: {"perfis": [perfil...], "indisponiveis": [{"producao", "motivo"}...],
                "producao_padrao": str | None}}`; cada perfil é `{id, vagas, contexto, rotulo, producao, lado, trocavel,
                em_prova, padrao}`, em ordem de contexto crescente.
        @llmdoc Os perfis saem do catálogo público (`_perfis_do_catalogo_publico`): cada produção do modelo é um
                perfil, a que não cabe na memória livre fica em `indisponiveis` com o motivo, e a padrão é a dos
                `padroes` do catálogo. Cache de VALIDADE_PERFIS_S, invalidado quando o `mtime` do arquivo do catálogo
                muda; a leitura que falha (vazia: arquivo ausente, ilegível ou de outro formato) nunca entra no cache:
                não substitui uma leitura boa anterior e, sem nenhuma, fica guardada à parte (`_leitura_vazia`) só para
                espaçar as novas tentativas do `somente_cache` em VALIDADE_PERFIS_S, sem congelar o catálogo vazio.
        """
        cache = self._cache_perfis
        agora = time.monotonic()
        if somente_cache and cache is not None:
            return cache[2]
        vazia = self._leitura_vazia
        if somente_cache and vazia is not None and agora - vazia[0] < VALIDADE_PERFIS_S:
            return vazia[1]
        try:
            marca = self._caminho_catalogo.stat().st_mtime_ns
        except OSError:
            marca = None
        if cache is not None and cache[0] == marca and agora - cache[1] < VALIDADE_PERFIS_S:
            return cache[2]
        dados_catalogo = self._ler_unificada()
        if dados_catalogo.get("formato") == FORMATO_CATALOGO_PUBLICO:
            resultado_publico = _perfis_do_catalogo_publico(dados_catalogo)
            self._cache_perfis = (marca, agora, resultado_publico)
            self._leitura_vazia = None
            return resultado_publico
        if cache is not None:
            return cache[2]
        resultado = {base["id"]: {"profiles": [], "unavailable": [], "default_production": None, "dll_por_producao": {}}
                     for base in MODELOS_CATALOGO}
        self._leitura_vazia = (agora, resultado)
        return resultado

    def perfis_do_modelo(self, id_modelo: str, somente_cache: bool = False) -> list[dict[str, Any]]:
        """Perfis de vagas de um modelo do catálogo.

        @param id_modelo ID público do modelo (ex.: `Qwen4-35B-A3B-fast`).
        @param somente_cache repassado a `_perfis_catalogo`.
        @return list de perfis (`_perfis_catalogo`), vazia para modelo fora do catálogo ou sem produção legível.
        @llmdoc Cópias rasas: quem chama pode marcar `ativo` sem mexer no cache.
        """
        entrada = self._perfis_catalogo(somente_cache).get(id_modelo)
        return [dict(p) for p in entrada["profiles"]] if entrada else []

    def active_profile(self, estado_motor: dict | None, somente_cache: bool = True) -> dict[str, Any]:
        """Perfil de vagas que o motor vivo está servindo, casado com o catálogo quando existir.

        @param estado_motor Dicionário de `state()` (usa `slots` e `max_context`).
        @param somente_cache repassado a `_perfis_catalogo` (o `/api/state` não relê o disco enquanto houver uma
               leitura boa).
        @return dict `{id, vagas, contexto, rotulo, producao, catalogado, casado_por_dll}`; `producao` é None e
                `catalogado` False quando nenhuma produção do modelo serve o perfil vivo; `casado_por_dll` diz se o
                motor publicou a DLL e o casamento a exigiu; com o estado sem os dois números, todos os campos
                numéricos saem None.
        @llmdoc A verdade é o estado do motor, não o catálogo: um perfil que subiu fora do catálogo aparece como
                está, para a interface mostrar e nunca esconder a mudança. A produção viva é a do modelo vivo (que já
                distingue o `-fast` pelo `gdn_mxfp4`) com o mesmo perfil e, quando o motor publica a DLL em
                `active_model` (`dll_pasta` e `dll`, o `MotorReal`), a mesma DLL (`chave_dll` do `motor_dll` da
                produção). É identificação, não recusa: sem casamento, `producao` sai None, e a troca pedida para o
                modelo dispara em vez de responder "já ativo" para a produção errada. Motor sem DLL publicada
                (simulado) casa só pelo perfil.
        """
        vagas = estado_motor.get("slots") if isinstance(estado_motor, dict) else None
        contexto = estado_motor.get("max_context") if isinstance(estado_motor, dict) else None
        if not isinstance(vagas, int) or not isinstance(contexto, int):
            return {"id": None, "slots": None, "context": None, "label": None, "production": None,
                    "cataloged": False, "matched_by_dll": False}
        identificador = id_perfil(vagas, contexto)
        dll_viva = chave_dll_viva(estado_motor)
        modelo = id_modelo_ativo(estado_motor)
        dados = self._perfis_catalogo(somente_cache).get(modelo, {})
        dlls = dados.get("dll_por_producao", {})
        casado = next((p for p in dados.get("profiles", [])
                       if p["id"] == identificador and (dll_viva is None or dlls.get(p["production"]) == dll_viva)),
                      None)
        return {"id": identificador, "slots": vagas, "context": contexto, "label": profile_label(vagas, contexto),
                "production": casado["production"] if casado else None, "cataloged": casado is not None,
                "matched_by_dll": dll_viva is not None}

    def context_hint(self, estado_motor: dict | None, tokens_necessarios: int) -> str:
        """Explica, em inglês, o limite do perfil ativo e qual perfil caberia no pedido recusado.

        @param estado_motor Dicionário de `state()` do motor vivo.
        @param tokens_necessarios Contexto que o pedido precisa (prompt mais `max_tokens`).
        @return str com o modelo, o perfil ativo e o tamanho pedido, seguidos do perfil do mesmo modelo que caberia
                (com o comando da troca) ou, sem nenhum, do maior perfil do modelo e do perfil de outro modelo que
                caberia; ou de que nenhum perfil registrado cabe.
        @llmdoc Usada pela fila na recusa `context_exceeded`. Entre os perfis
                trocáveis do mesmo modelo que cabem, aponta o de menor contexto e, no empate, o de mais vagas
                (`_melhor_perfil`). Sem nenhum que caiba, diz o maior perfil do modelo e procura um perfil trocável nos
                outros modelos do catálogo (`_perfil_de_outro_modelo`). Lê os perfis do cache, sem tocar no disco.
        """
        modelo = id_modelo_ativo(estado_motor)
        ativo = self.active_profile(estado_motor, somente_cache=True)
        partes = [f"Active profile of {modelo}: {ativo['label'] or 'unknown'} per slot; this request needs "
                  f"{tokens_necessarios:,} tokens."]
        perfis = [p for p in self.perfis_do_modelo(modelo, somente_cache=True) if p["id"] != ativo["id"]]
        cabem = [p for p in perfis if p["context"] >= tokens_necessarios]
        trocavel = _melhor_perfil([p for p in cabem if p["switchable"]])
        if trocavel is not None:
            partes.append(f"The profile {trocavel['label']} of the same model fits: choose it in the profile "
                          f"selector of /chat or send POST /api/model/switch "
                          f"{{\"modelo\": \"{modelo}\", \"perfil\": \"{trocavel['id']}\"}}.")
            return " ".join(partes)
        if perfis:
            maior = max(perfis, key=lambda p: p["context"])
            partes.append(f"No other profile of {modelo} fits it; the largest is {maior['label']}.")
        else:
            partes.append(f"{modelo} has no other profile registered.")
        outro = self._perfil_de_outro_modelo(modelo, tokens_necessarios)
        if outro is None:
            partes.append("No registered profile of any other model fits it either: shorten the conversation or "
                          "lower max_tokens.")
        else:
            id_outro, perfil = outro
            partes.append(f"The profile {perfil['label']} of the model {id_outro} fits: choose that model and "
                          f"profile in /chat or send POST /api/model/switch "
                          f"{{\"modelo\": \"{id_outro}\", \"perfil\": \"{perfil['id']}\"}}.")
        return " ".join(partes)

    def _perfil_de_outro_modelo(self, modelo: str, tokens_necessarios: int) -> tuple[str, dict[str, Any]] | None:
        """Perfil trocável de outro modelo do catálogo em que o pedido recusado caberia.

        @param modelo ID do modelo ativo (fica de fora da busca).
        @param tokens_necessarios Contexto que o pedido precisa.
        @return tupla `(id do modelo, perfil)` ou None quando nenhum perfil trocável de outro modelo cabe.
        @llmdoc Prefere a mesma família (`familia` de MODELOS_CATALOGO, o mesmo modelo no outro modo de pesos, `-fast`
                ou padrão) e, dentro dela e depois nas outras, o perfil de menor contexto que cabe e, no empate, o de
                mais vagas; o empate que sobra fica com a ordem de MODELOS_CATALOGO. Lê os perfis do cache.
        """
        familia = next((m["family"] for m in MODELOS_CATALOGO if m["id"] == modelo), None)
        candidatos: list[tuple[int, int, int, int, str, dict[str, Any]]] = []
        for ordem, base in enumerate(MODELOS_CATALOGO):
            if base["id"] == modelo:
                continue
            for perfil in self.perfis_do_modelo(base["id"], somente_cache=True):
                if perfil["switchable"] and perfil["context"] >= tokens_necessarios:
                    candidatos.append((0 if base["family"] == familia else 1, perfil["context"], -perfil["slots"],
                                       ordem, base["id"], perfil))
        if not candidatos:
            return None
        escolhido = min(candidatos, key=lambda c: c[:4])
        return escolhido[4], escolhido[5]

    def _producao_padrao(self, id_modelo: str) -> str | None:
        """Produção padrão de um modelo pelo catálogo (CHAVE_PRODUCAO_PADRAO, dos `padroes` do catálogo público).

        @param id_modelo ID público do modelo (ex.: `Qwen4-35B-A3B-fast`).
        @return str código da produção, ou None sem produção padrão oferecida.
        @llmdoc Lida com os perfis (`_perfis_catalogo`, que relê o disco quando o catálogo mudou); quem precisa dela
                para trocar recusa o None com erro explícito.
        """
        return self._perfis_catalogo().get(id_modelo, {}).get("default_production")

    def _destino_da_producao(self, producao: str | None,
                             somente_cache: bool = True) -> tuple[str | None, dict[str, Any] | None]:
        """Modelo e perfil de destino de uma produção, pelos perfis lidos do catálogo.

        @param producao Código da produção (ex.: `QWEN435BA3B`).
        @param somente_cache repassado a `_perfis_catalogo`: True na reconciliação (cache, a cada tique), False no
               pedido de troca (`_resolver_destino`), que precisa do catálogo em vigor no disco.
        @return tupla `(id_modelo, perfil)`; `(None, None)` para produção desconhecida. Fora dos perfis (a produção
                que não cabe na memória livre), o perfil é só `{id, rotulo}`, sem `producao` nem `trocavel`: serve à
                reconciliação, e o `_resolver_destino` recusa trocar para ele.
        @llmdoc O arquivo de estado é regravado pelo `napkin serve` com `producao`; daí vêm o modelo e o perfil que a
                reconciliação compara com o motor vivo. O modelo de uma produção sai dos perfis (a padrão de um modelo
                é sempre um dos perfis dele, `_perfis_catalogo`) e, para a que não é perfil, da entrada dela no
                catálogo (`_modelo_e_dll_da_producao`); nunca de tabela no código.
        """
        if not producao:
            return None, None
        catalogo = self._perfis_catalogo(somente_cache=somente_cache)
        for id_modelo, dados in catalogo.items():
            for perfil in dados["profiles"]:
                if perfil["production"].lower() == str(producao).lower():
                    return id_modelo, dict(perfil)
        modelo, _dll, perfil = self._modelo_e_dll_da_producao(str(producao))
        return modelo, (dict(perfil) if perfil is not None else None)

    def _modelo_e_dll_da_producao(self, producao: str) -> tuple[str | None, tuple[str, str] | None,
                                                               dict[str, Any] | None]:
        """Modelo, DLL e perfil de uma produção qualquer do catálogo, tirados da entrada dela.

        @param producao código da produção.
        @return tupla `(id_modelo, dll, perfil)`; `perfil` é `{id, rotulo}`; os três None quando a produção não está
                no catálogo.
        @llmdoc `modelo`, `chave_dll` do `motor_dll` e `vagas` e `contexto` da produção no catálogo público: a
                reconciliação compara modelo, perfil e DLL, porque perfis irmãos do mesmo modelo usam a mesma DLL.
                Guardado por produção (`_modelos_por_producao`) até o `mtime` do arquivo do catálogo mudar, porque o
                arquivo de estado da troca guarda a produção depois de ela concluir e a reconciliação roda a cada
                tique.
        """
        try:
            marca = self._caminho_catalogo.stat().st_mtime_ns
        except OSError:
            marca = None
        guardado = self._modelos_por_producao.get(producao)
        if guardado is not None and guardado[0] == marca:
            return guardado[1], guardado[2], guardado[3]
        modelo = dll = perfil = None
        cfg = self._ler_producoes_unificada().get(producao)
        if isinstance(cfg, dict) and cfg.get("lado") == LADO_PUBLICO:
            modelo, dll = cfg["modelo"], chave_dll(cfg["motor_dll"])
            perfil = {"id": id_perfil(cfg["vagas"], cfg["contexto"]),
                      "label": profile_label(cfg["vagas"], cfg["contexto"])}
        self._modelos_por_producao[producao] = (marca, modelo, dll, perfil)
        return modelo, dll, perfil

    def switch_state(self, estado_motor: dict) -> dict[str, Any]:
        """Lê o estado da troca reconciliado com o motor vivo: modelo, perfil, DLL e saúde.

        @param estado_motor Dicionário de `state()` da fila.
        @return dict o de `ler_estado_troca`.
        @throws TypeError estado do motor que não é dicionário (`motor_saudavel`); OSError leitura do arquivo de
                estado que falhou (`ler_estado_troca`).
        @llmdoc Ponto único da reconciliação para todas as rotas (`/api/state`, SSE `/api/metrics`,
                `/api/model/switch`, `/api/models`) e para a conferência de troca concorrente do `solicitar`:
                a mesma troca nunca aparece concluída numa rota e em andamento noutra.
        """
        perfil_ativo_atual = self.active_profile(estado_motor)["id"]
        return self.ler_estado_troca(id_modelo_ativo(estado_motor), perfil_ativo_atual, chave_dll_viva(estado_motor),
                                     saudavel=motor_saudavel(estado_motor))

    def _ler_unificada(self) -> dict[str, Any]:
        """Lê o catálogo público da troca inteiro quando disponível no disco.

        @return Dicionário do catálogo na forma interna (`_unificada_do_catalogo_publico`), ou `{}` se o arquivo não
                existir, não ler ou não for do formato FORMATO_CATALOGO_PUBLICO.
        @llmdoc Leitura somente-consulta; falha de leitura não derruba `/v1/models` nem `/api/models`. Uma leitura
                só dá as produções e a produção padrão de cada modelo (CHAVE_PRODUCAO_PADRAO) do mesmo instante.
        """
        try:
            if self._caminho_catalogo.is_file():
                dados = json.loads(self._caminho_catalogo.read_text(encoding="utf-8"))
                if isinstance(dados, dict) and dados.get("formato") == FORMATO_CATALOGO_PUBLICO:
                    return _unificada_do_catalogo_publico(dados)
        except (OSError, ValueError, TypeError):
            pass
        return {}

    def _ler_producoes_unificada(self) -> dict[str, dict[str, Any]]:
        """Lê a seção `producoes` do catálogo da troca quando disponível no disco.

        @return Dicionário `{codigo_producao: metadados}` ou `{}` se o arquivo não existir.
        @llmdoc Recorte de `_ler_unificada`.
        """
        return self._ler_unificada().get("producoes") or {}

    def ler_estado_troca(self, modelo_ativo_atual: str | None = None,
                         perfil_ativo_atual: str | None = None,
                         dll_viva: tuple[str, str] | None = None, *, saudavel: bool) -> dict[str, Any]:
        """Lê o estado persistente da troca de modelo ou de perfil (ou devolve ocioso).

        @param modelo_ativo_atual ID real do modelo atualmente vivo no servidor, para reconciliar pós-reinício.
        @param perfil_ativo_atual ID do perfil vivo (`id_perfil`, ex.: `4x131072`), ou None quando quem chama não o
               conhece (a reconciliação então só compara o modelo).
        @param dll_viva DLL do motor vivo (`chave_dll_viva`), ou None quando o motor não a publica: com ela, a troca
               só conclui quando a DLL viva é a da produção do arquivo (`_modelo_e_dll_da_producao`), a mesma regra do
               `perfil_ativo`.
        @param saudavel Saúde do motor vivo (`motor_saudavel`), obrigatória: sem valor padrão, a saúde nunca é
               presumida. Falsa, a troca com o destino já no ar fica em `aguardando_saude`, salvo a troca que este
               processo já deu como concluída (`_conclusao_vista`), que não volta atrás.
        @return Dicionário `{em_andamento, fase, modelo, producao, perfil, perfil_rotulo, rotulo, erro,
                atualizado_em}`.
        @throws OSError leitura do arquivo de estado que falhou: a reserva da fila fica como está.
        @llmdoc Protegida por `self._trava` (RLock) para nunca liberar a reserva da fila durante a janela entre
                `reserve_switch` e `_gravar_estado_troca` em `solicitar`. As rotas chamam pelo
                `estado_troca`, que dá os quatro dados vivos de uma vez. Se o arquivo indicar `em_andamento` e o
                modelo, o perfil e a DLL ativos já forem o destino com o motor saudável, devolve `concluido`; com o
                motor em erro, a troca segue em andamento na fase `aguardando_saude` até ele sair do erro, o
                `napkin serve` regravar o arquivo ou a marca expirar. A conclusão é conferida antes da expiração, para
                uma troca concluída e lenta não aparecer como expirada. Arquivo cujo conteúdo não é um objeto JSON em
                UTF-8, ou com troca em andamento sem `atualizado_em` ISO-8601 (que nunca expiraria), sai como
                `fase="erro"` com o motivo, sem a troca em andamento, e libera a reserva da fila: o `napkin serve` e
                `_gravar_estado_troca` gravam por arquivo temporário e troca atômica, então conteúdo ilegível é arquivo
                estragado, não gravação pela metade. O modelo e o perfil de destino vêm da `producao` do arquivo
                (`_destino_da_producao`), a referência que o `napkin serve` mantém ao regravá-lo: numa troca de perfil
                do mesmo modelo, o modelo vivo já é o destino antes da troca e só o perfil diz que ela concluiu. Se o
                catálogo não resolver o perfil dessa produção, vale o perfil guardado em memória pelo `solicitar`
                deste processo (o que segura a reserva da fila), para a reserva nunca cair só porque o modelo bate.
        """
        base = {
            "in_progress": False,
            "phase": "idle",
            "model": None,
            "production": None,
            "profile": None,
            "profile_label": None,
            "label": None,
            "error": None,
            "updated_at": None,
        }
        with self._trava:
            if not self._caminho_estado.is_file():
                self._liberar_fila_se_reservada()
                return base
            conteudo = self._caminho_estado.read_bytes()
            try:
                bruto = json.loads(conteudo.decode("utf-8"))
                if not isinstance(bruto, dict):
                    raise ValueError(f"top-level {type(bruto).__name__}, not an object")
                if bruto.get("em_andamento"):
                    self._instante_troca(bruto.get("atualizado_em"))
                motivo_ilegivel = None
            except ValueError as erro:
                motivo_ilegivel = str(erro)
            if motivo_ilegivel is not None:
                self._liberar_fila_se_reservada()
                return dict(base, phase="error",
                            error=f"Unreadable model switch state file {self._caminho_estado}: {motivo_ilegivel}; "
                                 "the switch state is unknown, check the engine on the dashboard before switching.")

            modelo_destino, perfil_destino = self._destino_da_producao(bruto.get("producao"))
            pedida = self._troca_pedida
            if (perfil_destino is None and pedida is not None and pedida["profile"]
                    and pedida["production"] == bruto.get("producao")):
                perfil_destino = {"id": pedida["profile"], "label": pedida["profile_label"]}
            if modelo_destino is None:
                entrada = resolver_entrada_catalogo(bruto.get("modelo"))
                modelo_destino = entrada["id"] if entrada is not None else bruto.get("modelo")
            estado = {
                "in_progress": bool(bruto.get("em_andamento")),
                "phase": _FASES_PUBLICAS.get(bruto.get("fase"), str(bruto.get("fase") or "idle")),
                "model": modelo_destino,
                "production": bruto.get("producao"),
                "profile": perfil_destino["id"] if perfil_destino else None,
                "profile_label": perfil_destino["label"] if perfil_destino else None,
                "label": bruto.get("rotulo"),
                "error": bruto.get("erro"),
                "updated_at": bruto.get("atualizado_em"),
            }
            mesmo_perfil = (perfil_destino is None or perfil_ativo_atual is None
                            or perfil_ativo_atual == perfil_destino["id"])
            dll_destino = (self._modelo_e_dll_da_producao(bruto["producao"])[1]
                           if dll_viva is not None and bruto.get("producao") else None)
            mesma_producao = dll_viva is None or dll_destino == dll_viva
            if estado["in_progress"]:
                destino_no_ar = bool(modelo_ativo_atual and modelo_destino and mesmo_perfil and mesma_producao
                                     and modelo_ativo_atual.lower() == str(modelo_destino).lower())
                identidade = (bruto.get("producao"), bruto.get("rotulo"))
                if destino_no_ar and (saudavel or self._conclusao_vista == identidade):
                    estado["in_progress"] = False
                    estado["phase"] = "done"
                    self._conclusao_vista = identidade
                    self._liberar_fila_se_reservada()
                elif self._troca_expirada(estado.get("updated_at")):
                    estado["in_progress"] = False
                    estado["phase"] = "expired"
                    estado["error"] = estado["error"] or "The previous model switch expired without confirmation."
                    self._liberar_fila_se_reservada()
                elif destino_no_ar:
                    estado["phase"] = "waiting_for_health"
                    estado["error"] = estado["error"] or ("The target model and profile are up, but the engine is in "
                                                        "an error state; the switch is not done yet.")
            else:
                self._liberar_fila_se_reservada()
            return estado

    def _liberar_fila_se_reservada(self) -> None:
        """Libera a reserva da fila de geração quando a troca termina, falha ou expira.

        @return None
        @llmdoc Idempotente; usada no caminho de erro de `solicitar` e na reconciliação de `ler_estado_troca`.
        """
        reservada, self._fila_reservada = self._fila_reservada, False
        if reservada:
            self._controle.release_switch()

    @staticmethod
    def _instante_troca(instante_iso: Any) -> datetime:
        """Lê o `atualizado_em` de uma troca em andamento.

        @param instante_iso Valor de `atualizado_em` do arquivo de estado.
        @return datetime com fuso (sem fuso no texto, vale UTC, como o `isoformat` do servidor antigo gravava).
        @throws ValueError instante ausente ou fora do ISO-8601: sem ele a troca não poderia expirar.
        @llmdoc O servidor e o `napkin serve` gravam `datetime.isoformat()` em UTC, lido por
                `datetime.fromisoformat`; um instante com outro fuso (`2026-12-10T15:28:14-03:00`) também é aceito.
        """
        if not isinstance(instante_iso, str) or not instante_iso:
            raise ValueError(f"switch in progress without atualizado_em ({instante_iso!r})")
        instante = datetime.fromisoformat(instante_iso)
        return instante if instante.tzinfo is not None else instante.replace(tzinfo=timezone.utc)

    def _troca_expirada(self, instante_iso: Any) -> bool:
        """Verifica se o instante da troca ultrapassou `EXPIRACAO_TROCA_S`.

        @param instante_iso `atualizado_em` da troca em andamento, já validado na leitura (`_instante_troca`).
        @return True se a marca estiver vencida.
        @throws ValueError instante ausente ou inválido (`_instante_troca`).
        @llmdoc Evita travamento permanente se um processo externo for interrompido antes do trap EXIT.
        """
        idade = datetime.now(timezone.utc) - self._instante_troca(instante_iso).astimezone(timezone.utc)
        return idade.total_seconds() > EXPIRACAO_TROCA_S

    def _gravar_estado_troca(self, dados: dict[str, Any]) -> None:
        """Grava o JSON de estado da troca de forma atômica.

        @param dados Dicionário de estado.
        @return None
        @llmdoc Usa arquivo temporário + `os.replace` para nunca expor JSON parcial durante sondagem HTTP.
        """
        self._caminho_estado.parent.mkdir(parents=True, exist_ok=True)
        temporario = self._caminho_estado.with_suffix(f".tmp.{os.getpid()}")
        temporario.write_text(json.dumps(dados, ensure_ascii=False, indent=2), encoding="utf-8")
        os.replace(temporario, self._caminho_estado)

    def catalog(self, estado_motor: dict | None = None) -> list[dict[str, Any]]:
        """Monta a lista completa de modelos reais com indicação do modelo ativo e disponibilidade.

        @param estado_motor Dicionário retornado por `motor.state()` (opcional).
        @return Lista de dicionários de modelos reais, com o modelo ativo sempre na primeira posição.
        @llmdoc Nunca inclui `"mk395"` na lista. Metadados do modelo ativo vêm enriquecidos com o estado vivo. Cada
                item leva `profiles` (os do catálogo, com `active` marcado no perfil vivo do modelo ativo),
                `active_profile` (o ID do perfil vivo no modelo ativo, mesmo fora do catálogo; None nos outros) e
                `unavailable_profiles` (produções do modelo que não são oferecidas, com o motivo). `max_context` e
                `slots` são os vivos no modelo ativo e, nos outros, os do perfil padrão do catálogo (os declarados
                em MODELOS_CATALOGO sem ele). `production` é a produção padrão do modelo no catálogo
                (CHAVE_PRODUCAO_PADRAO) e `cradle`, o berço dela quando a entrada o traz; sem produção padrão, os dois
                saem None e o modelo só fica `available` se for o ativo.
        """
        ativo_id = id_modelo_ativo(estado_motor)
        ativo_modo = modo_gdn_mxfp4_do_estado(estado_motor)
        ativo_info = estado_motor.get("active_model") if isinstance(estado_motor, dict) else None
        producoes = self._ler_producoes_unificada()
        perfis_catalogo = self._perfis_catalogo()
        perfil_vivo = self.active_profile(estado_motor, somente_cache=False)
        itens: list[dict[str, Any]] = []
        encontrou_ativo = False

        for base in MODELOS_CATALOGO:
            eh_ativo = ativo_id.lower() == base["id"].lower() and _modo_pertence_a_entrada(ativo_modo, base)
            if eh_ativo:
                encontrou_ativo = True
            dados_perfis = perfis_catalogo.get(base["id"],
                                               {"profiles": [], "unavailable": [], "default_production": None})
            producao_padrao = dados_perfis["default_production"]
            prod_cfg = producoes.get(producao_padrao) if producao_padrao is not None else None
            disponivel = bool(eh_ativo or prod_cfg is not None)
            perfis = [dict(p, active=eh_ativo and p["id"] == perfil_vivo["id"]) for p in dados_perfis["profiles"]]
            padrao = next((p for p in perfis if p["default"]), None)
            contexto = (
                int(estado_motor["max_context"])
                if eh_ativo and isinstance(estado_motor, dict) and estado_motor.get("max_context")
                else (padrao["context"] if padrao else base["max_context"])
            )
            vagas = (
                int(estado_motor["slots"])
                if eh_ativo and isinstance(estado_motor, dict) and estado_motor.get("slots")
                else (padrao["slots"] if padrao else base["slots"])
            )
            item: dict[str, Any] = {
                "id": base["id"],
                "name": base["name"],
                "family": base["family"],
                "owned_by": base["owned_by"],
                "production": producao_padrao,
                "cradle": prod_cfg.get("berco") if isinstance(prod_cfg, dict) else None,
                "description": base["description"],
                "active": eh_ativo,
                "available": disponivel,
                "layers": base["layers"],
                "hidden": base["hidden"],
                "experts": base["experts"],
                "top_k": base["top_k"],
                "max_context": contexto,
                "slots": vagas,
                "gdn_mxfp4": (ativo_modo if eh_ativo else base["gdn_mxfp4_mode"]) != 0,
                "gdn_mxfp4_mode": ativo_modo if eh_ativo else base["gdn_mxfp4_mode"],
                "profiles": perfis,
                "active_profile": perfil_vivo["id"] if eh_ativo else None,
                "unavailable_profiles": [dict(i) for i in dados_perfis["unavailable"]],
            }
            if eh_ativo and isinstance(ativo_info, dict):
                item["active_model"] = dict(ativo_info)
            itens.append(item)

        if not encontrou_ativo and ativo_id:
            itens.insert(0, {
                "id": ativo_id,
                "name": ativo_id,
                "family": ativo_id.lower().replace(" ", "-"),
                "owned_by": "qwen",
                "production": None,
                "cradle": None,
                "description": "Active model loaded in the engine",
                "active": True,
                "available": True,
                "max_context": estado_motor.get("max_context") if isinstance(estado_motor, dict) else None,
                "slots": estado_motor.get("slots") if isinstance(estado_motor, dict) else None,
                "gdn_mxfp4": ativo_modo != 0,
                "gdn_mxfp4_mode": ativo_modo,
                "active_model": dict(ativo_info) if isinstance(ativo_info, dict) else None,
                "profiles": [],
                "active_profile": perfil_vivo["id"],
                "unavailable_profiles": [],
            })

        itens.sort(key=lambda m: (0 if m["active"] else 1))
        return itens

    def openai_models(self, estado_motor: dict | None = None) -> list[dict[str, Any]]:
        """Formata o catálogo de modelos reais no esquema da rota `GET /v1/models` da OpenAI.

        @param estado_motor Dicionário retornado por `motor.state()` (opcional).
        @return Lista `data` compatível com OpenAI (`id`, `object`, `created`, `owned_by` + metadados reais).
        @llmdoc Sem troca configurada (`troca_de_modelo_configurada`), só o modelo ativo é listado. O modelo ativo
                sempre aparece primeiro; cada item leva `active`, `production`, `max_context` e `name`,
                mais os campos extras `profiles` (`id`, `slots`, `context`, `production`, `active`, `switchable`,
                `on_trial`) e
                `active_profile`; clientes OpenAI ignoram os campos que não conhecem.
        """
        agora = int(time.time())
        saida: list[dict[str, Any]] = []
        itens = self.catalog(estado_motor)
        if not troca_de_modelo_configurada(self):
            itens = [item for item in itens if item["active"]]
        for item in itens:
            entrada = {
                "id": item["id"],
                "object": "model",
                "created": agora,
                "owned_by": item["owned_by"],
                "name": item["name"],
                "active": item["active"],
                "available": item["available"],
                "production": item["production"],
                "max_context": item["max_context"],
                "slots": item["slots"],
                "gdn_mxfp4": item.get("gdn_mxfp4", False),
                "gdn_mxfp4_mode": item.get("gdn_mxfp4_mode", 0),
                "profiles": [{chave: perfil[chave] for chave in ("id", "slots", "context", "production", "active",
                                                               "switchable", "on_trial")} for perfil in item["profiles"]],
                "active_profile": item["active_profile"],
            }
            if item.get("active_model"):
                ativo_limpo = {
                    k: v for k, v in item["active_model"].items()
                    if k not in ("weights_dir", "dll", "dll_dir")
                }
                entrada["active_model"] = ativo_limpo
            saida.append(entrada)
        return saida

    def request_switch(self, corpo: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        """Valida e dispara a troca do modelo ativo (pelo `napkin serve`, com o catálogo público).

        @param corpo JSON `{model?: str, production?: str, profile?: str, slots?: int, context?: int}` enviado por
               `POST /api/model/switch`; `profile` é o ID do perfil (`4x131072`), alternativa a `slots` e/ou
               `context`.
        @return Tupla `(status_http, corpo_json)`: 200 se modelo e perfil já ativos, 202 se troca disparada; o corpo
                traz `model`, `production`, `profile` e `profile_label` do destino.
        @throws ErroTrocaModelo 400 (modelo, perfil ou produção inválidos, ou modelo sem produção padrão no
                catálogo, em qualquer perfil), 409 (motor ocupado ou troca em curso), 501 (troca desabilitada, ou
                servidor fora do `napkin serve`), 500 (falha).
        @llmdoc Nunca executa troca se houver geração em curso (`in_flight > 0`), fila pendente ou troca concorrente.
                Trocar de perfil é trocar de produção (`_resolver_destino`): o mesmo disparo, a mesma reserva da fila
                (503 nos pedidos durante a troca) e a mesma reconciliação (`switch_state`), que só conclui com o
                modelo, o perfil e a DLL vivos iguais aos do destino e o motor saudável. Sem perfil no pedido, outro
                modelo vai ao perfil padrão dele, e o mesmo modelo responde "já ativo". Falha na gravação do estado
                ou no disparo desfaz a reserva da fila e grava a troca como `erro` (`_registrar_falha_disparo`).
        """
        if not isinstance(corpo, dict):
            raise ModelSwitchError(400, "Invalid JSON body; send {\"model\": \"Qwen4-35B-A3B\"}.")
        entrada, perfil_pedido = self._resolver_destino(corpo)
        producao_padrao = self._producao_padrao(entrada["id"])
        if producao_padrao is None:
            motivos = "; ".join(f"{item['production'] or CHAVE_PRODUCAO_PADRAO}: {item['reason']}"
                                for item in self._perfis_catalogo().get(entrada["id"], {}).get("unavailable", []))
            raise ModelSwitchError(
                400,
                f"No usable default production for {entrada['id']} in the switch catalog; "
                f"the model cannot be switched to in any profile. Unavailable: {motivos or 'none listed'}.",
            )

        with self._trava:
            estado_motor = self._controle.state()
            ativo_id = id_modelo_ativo(estado_motor)
            ativo_modo = modo_gdn_mxfp4_do_estado(estado_motor)
            perfil_vivo = self.active_profile(estado_motor, somente_cache=False)
            mesmo_modelo = ativo_id.lower() == entrada["id"].lower() and _modo_pertence_a_entrada(ativo_modo, entrada)
            # Já ativo só com a mesma produção viva quando o motor publica a DLL (`casado_por_dll`): sem perfil pedido,
            # a viva tem de ser um perfil do catálogo do modelo; com perfil pedido, a produção dele. Sem DLL publicada
            # (motor simulado), vale só o perfil.
            por_dll = perfil_vivo["matched_by_dll"]
            if mesmo_modelo and (
                    (perfil_pedido is None and (perfil_vivo["cataloged"] or not por_dll))
                    or (perfil_pedido is not None and perfil_pedido["id"] == perfil_vivo["id"]
                        and (not por_dll or perfil_pedido["production"] == perfil_vivo["production"]))):
                return 200, {
                    "already_active": True,
                    "accepted": False,
                    "in_progress": False,
                    "model": entrada["id"],
                    "production": perfil_vivo["production"] or producao_padrao,
                    "profile": perfil_vivo["id"],
                    "profile_label": perfil_vivo["label"],
                    "gdn_mxfp4_mode": ativo_modo,
                }
            if perfil_pedido is None:
                perfil_pedido = next((p for p in self.perfis_do_modelo(entrada["id"]) if p["default"]), None)
                if perfil_pedido is None:
                    raise ModelSwitchError(
                        400,
                        f"The default production {producao_padrao} of {entrada['id']} is not among its profiles; "
                        "reload the model list and try again.",
                    )
            producao_destino = perfil_pedido["production"]

            if not self.enabled:
                raise ModelSwitchError(501, "On-demand model switching is not enabled on this instance.")

            producoes = self._ler_producoes_unificada()
            if producao_destino not in producoes:
                raise ModelSwitchError(
                    400,
                    f"Production {producao_destino} ({entrada['id']}) is not registered in the switch catalog.",
                )

            if (estado_motor.get("state") not in ("idle", "error") or estado_motor.get("queue")
                    or estado_motor.get("in_flight") or estado_motor.get("current_request") is not None):
                raise ModelSwitchError(409, MENSAGEM_MOTOR_OCUPADO)

            atual_troca = self.switch_state(estado_motor)
            if atual_troca.get("in_progress"):
                raise ModelSwitchError(
                    409,
                    f"A model switch to {atual_troca.get('model') or atual_troca.get('production')} is already in "
                    "progress.",
                )

            if not self._controle.reserve_switch():
                raise ModelSwitchError(409, MENSAGEM_MOTOR_OCUPADO)
            self._fila_reservada = True

            destino = dict(entrada, production=producao_destino)
            perfil_id = perfil_pedido["id"]
            perfil_rotulo = perfil_pedido["label"]
            carimbo = datetime.now(timezone.utc).strftime("%Y%m%d%H%M%S")
            rotulo = f"chat{producao_destino.lower()}{carimbo[-6:]}-volta"
            pasta_exec = f"/tmp/troca-modelo-{rotulo}"
            registro_estado = {
                "em_andamento": True,
                "fase": "iniciando",
                "modelo": entrada["id"],
                "producao": producao_destino,
                "perfil": perfil_id,
                "origem": ativo_id,
                "perfil_origem": perfil_vivo["id"],
                "rotulo": rotulo,
                "erro": None,
                "atualizado_em": datetime.now(timezone.utc).isoformat(),
            }
            try:
                self._gravar_estado_troca(registro_estado)
            except Exception as erro:
                self._liberar_fila_se_reservada()
                raise ModelSwitchError(500, f"Failed to write the model switch state: {erro}") from erro
            self._troca_pedida = {"production": producao_destino, "profile": perfil_id, "profile_label": perfil_rotulo}

            executor = self._executor if self._executor is not None else self._disparar_troca_publica

        try:
            executor(destino, rotulo, pasta_exec, self._caminho_estado)
        except Exception as erro:
            with self._trava:
                try:
                    complemento = self._registrar_falha_disparo(registro_estado, str(erro))
                finally:
                    self._liberar_fila_se_reservada()
            if isinstance(erro, ModelSwitchError):
                if not complemento:
                    raise
                raise ModelSwitchError(erro.status, erro.message + complemento) from erro
            raise ModelSwitchError(500, f"Failed to start the model switch: {erro}{complemento}") from erro

        return 202, {
            "accepted": True,
            "already_active": False,
            "in_progress": True,
            "model": entrada["id"],
            "production": producao_destino,
            "profile": perfil_id,
            "profile_label": perfil_rotulo,
            "gdn_mxfp4_mode": entrada["gdn_mxfp4_mode"],
            "label": rotulo,
        }

    def _registrar_falha_disparo(self, registro_estado: dict[str, Any], motivo: str) -> str:
        """Grava a troca que não começou como `fase="erro"`, ou apaga o registro em andamento se não conseguir.

        @param registro_estado Registro gravado no início da troca (alterado aqui para o de erro).
        @param motivo Erro do disparo.
        @return str complemento da mensagem do erro devolvido ao cliente: vazio quando o estado de erro foi gravado;
                senão, a falha da gravação e o que foi feito com o arquivo.
        @llmdoc Chamado sob `self._trava`. Se o estado de erro não grava, o arquivo ainda diz `em_andamento` com a fase
                `iniciando`, o que recusaria toda troca com 409 até a expiração sem nenhuma troca rodando: ele é
                apagado (arquivo ausente é troca ociosa). Se nem isso der, as duas falhas vão na mensagem.
        """
        registro_estado["em_andamento"] = False
        registro_estado["fase"] = "erro"
        registro_estado["erro"] = motivo
        registro_estado["atualizado_em"] = datetime.now(timezone.utc).isoformat()
        try:
            self._gravar_estado_troca(registro_estado)
            return ""
        except OSError as erro_gravacao:
            try:
                self._caminho_estado.unlink(missing_ok=True)
            except OSError as erro_remocao:
                return (f"; the error state could not be written ({erro_gravacao}) and the in-progress state file "
                        f"{self._caminho_estado} could not be removed ({erro_remocao})")
            return (f"; the error state could not be written ({erro_gravacao}), so the in-progress state file was "
                    "removed")

    def _resolver_destino(self, corpo: dict) -> tuple[dict[str, Any], dict[str, Any] | None]:
        """Resolve o modelo e o perfil pedidos em `POST /api/model/switch`.

        @param corpo JSON do pedido: `model` (ou `id`), ou `production`; e, opcional, `profile` (`4x131072`) ou `slots`
               e/ou `context`.
        @return tupla `(entrada do catálogo, perfil ou None)`; perfil None quando o pedido não escolhe perfil.
        @throws ErroTrocaModelo 400 modelo ou produção desconhecidos, produção que não é perfil oferecido do modelo
                dela, `production` junto de `model` ou de perfil (`profile`, `slots` ou `context`), perfil malformado,
                perfil pedido com mais de uma vaga e contexto acima de 262.144 (`motivo_regra_contexto`), ou perfil
                que o modelo não tem (a mensagem lista os perfis do modelo).
        @llmdoc Uma `production` que é perfil de um modelo já escolhe modelo e perfil, lida do catálogo em vigor no disco
                (não do cache, que pode ser anterior a uma regravação do catálogo); uma produção do catálogo fora dos
                perfis (a que não cabe na memória livre) é recusada, em vez de virar a padrão. Pedido contraditório (`production`
                com `model`, ou com perfil) é recusado, em vez de uma escolha descartar a outra. Com
                `slots` e `context` juntos o perfil é `<vagas>x<contexto>`; com um só, o único perfil do modelo com
                aquele valor (dois ou mais é pedido ambíguo, 400). Um perfil pedido (`profile` na forma
                `<vagas>x<contexto>`, ou `slots` e `context` juntos) que fere a regra do contexto acima de 262.144 é
                recusado com ela dita, antes da busca nos perfis do modelo.
        """
        alvo = corpo.get("model") or corpo.get("id")
        pedido_perfil = corpo.get("profile")
        vagas, contexto = corpo.get("slots"), corpo.get("context")
        producao_pedida = corpo.get("production")
        if producao_pedida is not None and alvo:
            raise ModelSwitchError(400, "Send either model or production, not both: a production already chooses the "
                                       "model and its profile.")
        if producao_pedida is not None and (pedido_perfil is not None or vagas is not None or contexto is not None):
            raise ModelSwitchError(400, "A production already chooses its profile; send production without profile, "
                                       "vagas or contexto.")
        if not alvo:
            id_modelo, perfil_da_producao = self._destino_da_producao(producao_pedida, somente_cache=False)
            entrada = resolver_entrada_catalogo(id_modelo) if id_modelo else None
            if entrada is not None and (perfil_da_producao is None or "production" not in perfil_da_producao):
                raise ModelSwitchError(400, f"Production {producao_pedida} is not a profile offered for "
                                           f"{entrada['id']} in the switch catalog; it cannot be switched to from the "
                                           f"HTTP server.")
            if entrada is not None:
                return entrada, perfil_da_producao
            alvo = producao_pedida
        else:
            entrada = resolver_entrada_catalogo(alvo)
        if entrada is None:
            permitidos = ", ".join(item["id"] for item in MODELOS_CATALOGO)
            raise ModelSwitchError(400, f"Unknown model: {alvo!r}. Available models: {permitidos}.")
        if pedido_perfil is None and vagas is None and contexto is None:
            return entrada, None
        for nome, valor in (("slots", vagas), ("context", contexto)):
            if valor is not None and (isinstance(valor, bool) or not isinstance(valor, int) or valor < 1):
                raise ModelSwitchError(400, f"Invalid {nome}: {valor!r}; send a positive integer.")
        if pedido_perfil is not None and not isinstance(pedido_perfil, str):
            raise ModelSwitchError(400, f"Invalid profile: {pedido_perfil!r}; send a profile id such as \"4x131072\".")
        forma = re.fullmatch(r"(\d+)x(\d+)", pedido_perfil.strip().lower()) if pedido_perfil is not None else None
        vagas_pedidas, contexto_pedido = (int(forma[1]), int(forma[2])) if forma else (vagas, contexto)
        perfis = self.perfis_do_modelo(entrada["id"])
        if pedido_perfil is not None:
            candidatos = [p for p in perfis if p["id"] == pedido_perfil.strip().lower()]
        else:
            candidatos = [p for p in perfis if (vagas is None or p["slots"] == vagas)
                          and (contexto is None or p["context"] == contexto)]
        if len(candidatos) == 1:
            return entrada, candidatos[0]
        if not candidatos and vagas_pedidas is not None and contexto_pedido is not None:
            sufixo = f"-{vagas_pedidas}x{contexto_pedido}"
            indisponiveis = self._perfis_catalogo().get(entrada["id"], {}).get("unavailable", [])
            for item in indisponiveis:
                prod = item.get("production")
                if ((isinstance(prod, str) and prod.endswith(sufixo))
                        or (item.get("slots") == vagas_pedidas and item.get("context") == contexto_pedido)):
                    motivo_indisp = item.get("reason") or "does not fit the free memory"
                    raise ModelSwitchError(400, f"Profile {vagas_pedidas}x{contexto_pedido} is not available for "
                                               f"{entrada['id']}: {motivo_indisp}")
            if vagas_pedidas != 1 and contexto_pedido > CONTEXTO_MAXIMO_VARIAS_VAGAS:
                raise ModelSwitchError(400, motivo_regra_contexto(vagas_pedidas, contexto_pedido) + ".")
        disponiveis = ", ".join(f"{p['id']} ({p['label']})" for p in perfis) or "none registered"
        pedido = pedido_perfil if pedido_perfil is not None else " ".join(
            f"{nome}={valor}" for nome, valor in (("slots", vagas), ("context", contexto)) if valor is not None)
        motivo = "matches more than one profile" if candidatos else "is not available"
        raise ModelSwitchError(400, f"Profile {pedido} {motivo} for {entrada['id']}. Available profiles: "
                                   f"{disponiveis}.")
