"""Catálogo multi-modelo real e orquestração segura da troca entre modelos Qwen no HTTP 8080.

Responsabilidades:
- Fixar os nomes/IDs reais dos modelos servidos (`Qwen3.8-Flash-Next` e `Qwen4-35B-A3B`, cada um também no modo
  `-fast`, `gdn_mxfp4_modo` 1 ou 6 no Flash-Next e 3 no Qwen4), eliminando `mk395` como identificador de modelo em
  `/v1/models`, `/api/estado`, `/api/modelos` e respostas da API.
- Recusar o id antigo `mk395` quando um cliente o pede em `model` (`recusa_modelo_legado`): os tradutores devolvem
  404 com a lista dos ids válidos, em inglês, sem mapeamento silencioso para o modelo ativo.
- Sob o `napkin serve`, ler o catálogo público que ele grava (FORMATO_CATALOGO_PUBLICO: modelos baixados com o motor
  instalado, modos e combinações medidas no molde, só as que cabem na memória livre no modelo carregado) e trocar
  encerrando o servidor com CODIGO_SAIDA_TROCA para o `napkin serve` trocar residente e configuração, 100% Windows.
- Sem catálogo nenhum (o servidor subido direto, sem o `napkin serve`), tratar o servidor como de modelo
  único: listar só o modelo ativo e recusar com 404 o pedido de outro modelo (`recusa_modelo_nao_servido`).
- Saber, pelo catálogo público, a produção padrão de cada modelo (`padroes` do catálogo, convertido para a chave
  interna CHAVE_PRODUCAO_PADRAO) e quais produções estão disponíveis para troca sob demanda.
- Reservar a fila durante a troca (`reservar_troca_modelo` da `FilaMultiplexada`) e liberá-la quando a troca
  conclui, falha ou expira (`_liberar_fila_se_reservada`). A troca só conclui com o destino no ar e o motor vivo
  saudável (`motor_saudavel`, o mesmo predicado do `GET /health`), pela mesma reconciliação em todas as rotas
  (`estado_troca_vivo`). As mensagens devolvidas ao cliente são em inglês.
- Serializar solicitações de troca (`POST /api/modelo/trocar`), recusar troca durante geração/fila ativa ou
  troca concorrente, registrar estado persistente em arquivo JSON e disparar a troca pelo `napkin serve`
  (`_disparar_troca_publica`).
- Listar, por modelo, os perfis de vagas e contexto que o catálogo público traz (cada perfil é uma produção do
  modelo, com vagas, contexto por vaga e DLL do motor), e dizer qual está ativo pelo estado vivo do motor (vagas e
  contexto por vaga e, quando o motor a publica, a DLL), sem número fixo no código; a produção que não cabe na
  memória livre fica indisponível, com o motivo.
- Trocar de perfil pelo mesmo caminho da troca de modelo (`solicitar_troca` com `perfil`, ou `vagas` e `contexto`):
  perfil diferente é produção diferente, com a mesma reserva da fila, o mesmo disparo e a mesma reconciliação.
- Explicar a recusa por estouro de contexto (`dica_contexto`): o limite do perfil ativo e o perfil do mesmo modelo que
  caberia ou, sem nenhum dele que caiba, o perfil de outro modelo que caberia, em inglês.
- Aplicar a regra do contexto acima de 262.144 (só com 1 vaga e até o `max_position_embeddings` dos pesos,
  `motor.real.conferir_contexto_do_perfil`) aos perfis pedidos na troca, com recusa explícita
  (`motivo_regra_contexto`).

@package napkin.server.nucleo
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

from ...troca import FORMATO_CATALOGO_PUBLICO, VARIAVEL_CATALOGO, VARIAVEL_LANCADOR
from ..motor.base import MODELO_PADRAO, id_no_modo_gdn, interpretar_modo_gdn_mxfp4
from ..motor.real import CONTEXTO_MAXIMO_VARIAS_VAGAS

CAMINHO_CATALOGO_LINUX = os.environ.get(VARIAVEL_CATALOGO, "")
"""Caminho do catálogo público da troca (`NAPKIN_CATALOG_PATH`, posto pelo `napkin serve`); vazio sem a variável, e o
servidor é então de modelo único (`troca_de_modelo_configurada`)."""
# Estado da troca de modelo: padrão em `dados\troca-modelo-estado.json` do próprio clone (o mesmo arquivo visto
# do Windows e do WSL); as variáveis de ambiente apontam outro lugar.
_ESTADO_TROCA_PADRAO = Path(__file__).resolve().parents[3] / "dados" / "troca-modelo-estado.json"
CAMINHO_ESTADO_TROCA_WIN = os.environ.get("NAPKIN_SWITCH_STATE_WIN", str(_ESTADO_TROCA_PADRAO))
CAMINHO_ESTADO_TROCA_LINUX = os.environ.get("NAPKIN_SWITCH_STATE_LINUX", str(_ESTADO_TROCA_PADRAO))
EXPIRACAO_TROCA_S = 600.0
VALIDADE_PERFIS_S = 30.0
"""Por quanto tempo a leitura dos perfis do catálogo vale sem reler o disco; o `/api/estado` e o SSE consultam o
perfil ativo a cada segundo, e a mudança do arquivo do catálogo invalida antes."""
CHAVE_PRODUCAO_PADRAO = "producao_padrao_por_modelo"
"""Chave interna, na forma lida do catálogo público (`_unificada_do_catalogo_publico`), com a produção padrão de cada
modelo: `{"<id do modelo>": "<produção>"}`, tirada dos `padroes` do catálogo. Um modelo de MODELOS_CATALOGO sem
entrada aqui não pode ser trocado."""

LADO_PUBLICO = "publico"
"""Lado dos perfis do catálogo público (FORMATO_CATALOGO_PUBLICO, gravado pelo `napkin serve` em
`dados\\motor\\catalogo-troca.json` e passado por `NAPKIN_CATALOG_PATH`): trocáveis pelo HTTP, pelo `napkin serve`
(`_disparar_troca_publica`)."""
ATRASO_ENCERRAMENTO_TROCA_S = 0.5
"""Espera entre aceitar a troca pública e encerrar o servidor, para a resposta 202 sair antes."""
_encerrar_para_troca: Callable[[], None] | None = None
"""Encerramento do servidor registrado pelo `__main__` quando ele roda sob o `napkin serve`
(`registrar_encerramento_para_troca`); None fora dele."""

MODELOS_CATALOGO: tuple[dict[str, Any], ...] = (
    {
        "id": "Qwen3.8-Flash-Next",
        "nome": "Qwen3.8-Flash-Next",
        "familia": "qwen3.8-flash-next",
        "owned_by": "qwen",
        "descricao": "48 layers · hidden 2560 · 512 experts top-10 · batch 4×65k · NPU input",
        "camadas": 48,
        "oculto": 2560,
        "especialistas": 512,
        "top_k": 10,
        "contexto_max": 65536,
        "vagas": 4,
        "gdn_mxfp4_modo": 0,
        "aliases": ("qwen3.8-flash-next", "flash-next"),
    },
    {
        "id": "Qwen3.8-Flash-Next-fast",
        "nome": "Qwen3.8-Flash-Next-fast",
        "familia": "qwen3.8-flash-next",
        "owned_by": "qwen",
        "descricao": "Fast mode (gdn_mxfp4=6): GDN sem_ab + QSA + MTP dense in MXFP4 W4A16 · Delta-E8M0 · batch 4×65k · NPU input",
        "camadas": 48,
        "oculto": 2560,
        "especialistas": 512,
        "top_k": 10,
        "contexto_max": 65536,
        "vagas": 4,
        "gdn_mxfp4_modo": 1,
        "gdn_mxfp4_modos": (1, 6),
        "aliases": ("qwen3.8-flash-next-fast", "flash-next-fast"),
    },
    {
        "id": "Qwen4-35B-A3B",
        "nome": "Qwen4-35B-A3B",
        "familia": "qwen4-35b-a3b",
        "owned_by": "qwen",
        "descricao": "40 layers · hidden 2048 · 256 experts top-8 · batch 4×131k · pruned3 · NPU input · M8C=0",
        "camadas": 40,
        "oculto": 2048,
        "especialistas": 256,
        "top_k": 8,
        "contexto_max": 131072,
        "vagas": 4,
        "gdn_mxfp4_modo": 0,
        "aliases": ("qwen4-35b-a3b", "qwen4"),
    },
    {
        "id": "Qwen4-35B-A3B-fast",
        "nome": "Qwen4-35B-A3B-fast",
        "familia": "qwen4-35b-a3b",
        "owned_by": "qwen",
        "descricao": "Fast mode (gdn_mxfp4=3): GDN out_proj L00..L39 in MXFP4 W4A16 · batch 4×131k · pruned3 · NPU input",
        "camadas": 40,
        "oculto": 2048,
        "especialistas": 256,
        "top_k": 8,
        "contexto_max": 131072,
        "vagas": 4,
        "gdn_mxfp4_modo": 3,
        "aliases": ("qwen4-35b-a3b-fast", "qwen4-fast"),
    },
    {
        "id": "Mistral-5-Nano",
        "nome": "Mistral-5-Nano",
        "familia": "mistral-5-nano",
        "owned_by": "mistral",
        "descricao": "44 physical blocks (32 GDP + 8 DSA + 28 Latent MoE + 4 Dense) · hidden 3072 · 512 experts top-10 · FP8 KV · Pixtral 30L vision",
        "camadas": 44,
        "oculto": 3072,
        "especialistas": 512,
        "top_k": 10,
        "contexto_max": 65536,
        "vagas": 1,
        "gdn_mxfp4_modo": 0,
        "aliases": ("mistral-5-nano", "nemochonk", "nemochonk-nano"),
    },
    {
        "id": "Mistral-5-Nano-fast",
        "nome": "Mistral-5-Nano-fast",
        "familia": "mistral-5-nano",
        "owned_by": "mistral",
        "descricao": "Fast mode (gdn_mxfp4=6): GDP/DSA/FFN/Shared in MXFP4 W4A16 + lm_head INT8 · Delta-E8M0 · FP8 KV · Pixtral 30L vision",
        "camadas": 44,
        "oculto": 3072,
        "especialistas": 512,
        "top_k": 10,
        "contexto_max": 65536,
        "vagas": 1,
        "gdn_mxfp4_modo": 6,
        "gdn_mxfp4_modos": (6,),
        "aliases": ("mistral-5-nano-fast", "nemochonk-fast"),
    },
)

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
    modos = entrada.get("gdn_mxfp4_modos")
    if isinstance(modos, tuple):
        return modo in modos
    return modo == entrada["gdn_mxfp4_modo"]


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
    return next((item["familia"] for item in MODELOS_CATALOGO if item["id"].lower() == alvo), None)


def recusa_modelo_nao_servido(modelo: Any, motor: Any,
                              controlador: "ControladorTrocaModelo | None" = None) -> str | None:
    """Diz se o `model` pedido não é o modelo carregado neste servidor de modelo único e devolve a recusa.

    @param modelo Valor cru do campo `model` do corpo.
    @param motor Motor do servidor (lido por `id_modelo_ativo`).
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
    ativo = id_modelo_ativo(motor)
    if _familia_do_id(ativo) == pedida:
        return None
    return (f"model: '{modelo}' is not loaded on this server, which serves '{ativo}' (see GET /v1/models). To serve "
            "another model: napkin resident --stop, napkin resident --model <id>, napkin serve --model <id>")


class ErroTrocaModelo(Exception):
    """Erro explícito de validação ou execução na troca de modelo.

    @llmdoc Carrega o código HTTP apropriado (400, 409, 501 ou 500) e a mensagem legível em inglês, mostrada pelo chat.
    """

    def __init__(self, status: int, mensagem: str) -> None:
        """Guarda status HTTP e mensagem.

        @param status Código HTTP do erro.
        @param mensagem Descrição legível.
        @return None
        @llmdoc Sem valores padrão silenciosos.
        """
        super().__init__(mensagem)
        self.status = status
        self.mensagem = mensagem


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
    @llmdoc É o valor do campo `perfil` em `POST /api/modelo/trocar`.
    """
    return f"{vagas}x{contexto}"


def rotulo_perfil(vagas: int, contexto: int) -> str:
    """Texto em inglês de um perfil de vagas, para mensagens e para a interface.

    @param vagas Número de vagas.
    @param contexto Contexto por vaga, em tokens.
    @return str como `4 slots × 131,072 tokens` ou `1 slot × 262,144 tokens`.
    @llmdoc Mesmo texto no chat, no painel e nas mensagens de recusa.
    """
    return f"{vagas} slot{'' if vagas == 1 else 's'} × {contexto:,} tokens"


def _melhor_perfil(perfis: list[dict[str, Any]]) -> dict[str, Any] | None:
    """O perfil de menor contexto e, no empate, o de mais vagas.

    @param perfis perfis que cabem no pedido (`_perfis_catalogo`).
    @return dict do perfil escolhido, ou None com a lista vazia.
    @llmdoc Critério único das dicas: o menor contexto que cabe deixa mais vagas livres, e no mesmo contexto mais
            vagas servem mais pedidos ao mesmo tempo (o 2 × 262.144 antes do 1 × 262.144).
    """
    return min(perfis, key=lambda p: (p["contexto"], -p["vagas"])) if perfis else None


def motivo_regra_contexto(vagas: int, contexto: int, limite_pesos: int | None = None) -> str:
    """Texto em inglês da recusa de um perfil pela regra do contexto acima de 262.144.

    @param vagas número de vagas do perfil recusado.
    @param contexto contexto por vaga do perfil recusado.
    @param limite_pesos `max_position_embeddings` dos pesos quando é ele o motivo; None quando o motivo é ter mais
           de uma vaga.
    @return str com o perfil e a regra.
    @llmdoc Texto do 400 da troca pedida com `vagas` e `contexto` (ou `perfil`) fora da regra. A regra é a de
            `motor.real.conferir_contexto_do_perfil`.
    """
    if limite_pesos is None:
        return (f"profile {rotulo_perfil(vagas, contexto)} is refused: contexts above "
                f"{CONTEXTO_MAXIMO_VARIAS_VAGAS:,} tokens per slot are served only with 1 slot")
    return (f"profile {rotulo_perfil(vagas, contexto)} is refused: the context is above the "
            f"max_position_embeddings of the weights ({limite_pesos:,} tokens)")


def chave_dll(motor_dll: str | None) -> tuple[str, str] | None:
    """Chave de comparação de uma DLL do motor: pasta e nome do arquivo, em minúsculas.

    @param motor_dll caminho Windows ou POSIX da DLL, ou None.
    @return tupla `(pasta, nome)` ou None sem caminho.
    @llmdoc A mesma divisão do `modelo_ativo` do motor vivo (`dll_pasta` e `dll`, por `identificar_modelo_ativo`), que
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
    """DLL do motor vivo, pela `modelo_ativo.dll_pasta` e `modelo_ativo.dll` do estado.

    @param estado_motor dict de `estado()` (ou None).
    @return `chave_dll` da DLL viva, ou None quando o motor não a publica (motor simulado ou estado sem `modelo_ativo`).
    @llmdoc O `MotorReal` publica a DLL da troca (a do perfil de lote, inclusive o de uma vaga do perfil "1") por
            `identificar_modelo_ativo`.
    """
    ativo = estado_motor.get("modelo_ativo") if isinstance(estado_motor, dict) else None
    if not isinstance(ativo, dict) or not ativo.get("dll"):
        return None
    return chave_dll("%s/%s" % (ativo.get("dll_pasta") or "", ativo["dll"]))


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
        if chave in (item["id"].lower(), item["nome"].lower(), *item["aliases"]):
            return dict(item)
    return None


def modo_gdn_mxfp4_do_estado(estado_motor: Any) -> int:
    """Extrai o código `gdn_mxfp4_modo` (0..6) do estado vivo do motor ou de uma instância de motor.

    @param estado_motor Dicionário retornado por `motor.estado()`, ou instância com `.estado()`.
    @return int Código numérico 0..6 (0 quando ausente e modelo em modo padrão INT8).
    @throws ValueError Se um campo `gdn_mxfp4_modo`/`gdn_mxfp4` explícito contiver valor inválido.
    @llmdoc Usa `modelo_ativo.gdn_mxfp4_modo`, depois `gdn_mxfp4_modo` de topo e `gdn_mxfp4` booleano legado.
            Nunca engole erro de valor inválido (fail-loud). Quando nenhum campo explícito está presente mas
            o ID ativo já resolve para uma entrada `-fast` do catálogo, devolve o modo da entrada catalogada.
    """
    estado = estado_motor
    if not isinstance(estado, dict) and hasattr(estado_motor, "estado"):
        try:
            estado = estado_motor.estado()
        except Exception:
            estado = None
    if isinstance(estado, dict):
        ativo = estado.get("modelo_ativo")
        candidatos = [
            ativo.get("gdn_mxfp4_modo") if isinstance(ativo, dict) else None,
            estado.get("gdn_mxfp4_modo"),
            ativo.get("gdn_mxfp4") if isinstance(ativo, dict) else None,
            estado.get("gdn_mxfp4"),
        ]
        for candidato in candidatos:
            if candidato is None or candidato == "":
                continue
            return interpretar_modo_gdn_mxfp4(candidato)
        for texto in (
            ativo.get("id") if isinstance(ativo, dict) else None,
            estado.get("modelo"),
            estado.get("modelo_nome"),
            ativo.get("nome") if isinstance(ativo, dict) else None,
        ):
            entrada = resolver_entrada_catalogo(texto)
            if entrada is not None:
                return entrada["gdn_mxfp4_modo"]
    return 0


def motor_saudavel(estado_motor: Any) -> bool:
    """Diz se o motor vivo está saudável, pelo `estado` do dicionário de `estado()`.

    @param estado_motor Dicionário retornado por `estado()` do motor ou da fila.
    @return bool False quando o motor está no estado `erro`; True nos demais.
    @throws TypeError estado que não é dicionário: a saúde nunca é presumida.
    @llmdoc Predicado único da saúde do motor: o `GET /health` responde 503 com ele falso, e a reconciliação da troca
            de modelo ou de perfil (`ControladorTrocaModelo.estado_troca_vivo`) não conclui uma troca enquanto ele for
            falso, mesmo com o modelo, o perfil e a DLL do destino já no ar.
    """
    if not isinstance(estado_motor, dict):
        raise TypeError("engine health needs the estado() dictionary, got %r" % (type(estado_motor).__name__,))
    return estado_motor.get("estado") != "erro"


def id_modelo_ativo(motor_ou_estado: Any) -> str:
    """Obtém o ID real do modelo ativo a partir de um motor ou dicionário de estado.

    @param motor_ou_estado Instância de `Motor`/`FilaMultiplexada` ou dict retornado por `estado()`.
    @return Nome/ID real do modelo ativo (ex.: `Qwen3.8-Flash-Next`, `Qwen3.8-Flash-Next-fast`, `Qwen4-35B-A3B` ou `Qwen4-35B-A3B-fast`).
    @llmdoc Nunca retorna `"mk395"` quando há nome real; prioriza `modelo_ativo.id` e tenta resolver todos os
            candidatos no catálogo antes de cair num nome customizado fora do catálogo. Do objeto, lê
            `metadados_modelo()` quando existir (as chaves de modelo do `estado()`, sem montar o estado inteiro:
            `FilaMultiplexada` e `MotorReal`; o `modelo_ativo` dela traz o `gdn_mxfp4_modo`) e `estado()` nos demais.
            O erro dessa leitura sobe para quem chama: o ID nunca vira o modelo padrão por causa de uma falha.
    @throws o que `metadados_modelo()` ou `estado()` levantar (por exemplo ValueError de `gdn_mxfp4_modo` inválido);
            ValueError campos do modo `-fast` inválidos no estado (`modo_gdn_mxfp4_do_estado`).
    """
    estado = motor_ou_estado
    if not isinstance(estado, dict):
        obter = getattr(motor_ou_estado, "metadados_modelo", None)
        if obter is None:
            obter = getattr(motor_ou_estado, "estado", None)
        if obter is not None:
            estado = obter()
    modo_gdn = modo_gdn_mxfp4_do_estado(estado)
    if isinstance(estado, dict):
        ativo = estado.get("modelo_ativo")
        candidatos = [
            ativo.get("id") if isinstance(ativo, dict) else None,
            estado.get("modelo"),
            estado.get("modelo_nome"),
            ativo.get("nome") if isinstance(ativo, dict) else None,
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
                if modo_gdn != 0 and entrada["gdn_mxfp4_modo"] == 0:
                    return id_no_modo_gdn(entrada["id"], modo_gdn)
                return entrada["id"]
        if primeiro_fallback is not None:
            return primeiro_fallback
    return id_no_modo_gdn(MODELO_PADRAO, modo_gdn) if modo_gdn != 0 else MODELO_PADRAO


def registrar_encerramento_para_troca(funcao: Callable[[], None] | None) -> None:
    """Registra como o servidor encerra para o `napkin serve` fazer a troca pública.

    @param funcao Encerra o `serve_forever` e marca a saída com CODIGO_SAIDA_TROCA; None desfaz o registro.
    @return None
    @llmdoc Chamado pelo `__main__` só quando ele roda sob o `napkin serve` (`NAPKIN_SWITCH_LAUNCHER=1`), o processo
            que espera a saída do servidor e faz a troca.
    """
    global _encerrar_para_troca
    _encerrar_para_troca = funcao


def _disparar_troca_publica(entrada: dict[str, Any], rotulo: str, pasta_exec: str, caminho_estado: Path) -> None:
    """Dispara a troca pública: encerra o servidor para o `napkin serve` trocar residente e configuração.

    @param entrada Entrada validada do catálogo (`producao`, `id`). @param rotulo Nome da troca.
    @param pasta_exec Não usado (a troca pública registra no console do `napkin serve`).
    @param caminho_estado Arquivo de estado já gravado pelo `solicitar_troca` com o destino.
    @return None
    @throws ErroTrocaModelo 501 servidor que não roda sob o `napkin serve` (nenhum encerramento registrado).
    @llmdoc 100% Windows: o `napkin serve` (o processo da CLI no console de quem o abriu) lê o
            destino do arquivo de estado, para e sobe o residente quando o modelo ou o modo mudam, monta a configuração
            do perfil e sobe o servidor de novo no mesmo console, gravando as fases no mesmo arquivo. O encerramento
            espera ATRASO_ENCERRAMENTO_TROCA_S para a resposta 202 sair, e sai pelo mesmo `finally` do Ctrl+C, que
            fecha a sessão com o residente.
    """
    if _encerrar_para_troca is None:
        raise ErroTrocaModelo(501, "This server was not started by 'napkin serve', so it cannot switch models; "
                                   "start it with 'napkin serve'.")
    temporizador = threading.Timer(ATRASO_ENCERRAMENTO_TROCA_S, _encerrar_para_troca)
    temporizador.daemon = True
    temporizador.start()


def _id_publico(familia: str, modo: str) -> str | None:
    """Id de MODELOS_CATALOGO de um modelo do catálogo dos modelos num modo.

    @param familia Id do catálogo dos modelos (`qwen4-35b-a3b`), a `familia` de MODELOS_CATALOGO.
    @param modo `normal` ou `fast`.
    @return str | None Id público (`Qwen4-35B-A3B-fast`), ou None sem entrada.
    """
    rapido = modo == "fast"
    return next((m["id"] for m in MODELOS_CATALOGO
                 if m["familia"] == familia and (m["gdn_mxfp4_modo"] != 0) == rapido), None)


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
                indisponiveis.append({"producao": codigo, "motivo": cfg.get("motivo") or "does not fit the free "
                                                                                          "memory"})
                continue
            perfis.append({"id": id_perfil(cfg["vagas"], cfg["contexto"]), "vagas": cfg["vagas"],
                           "contexto": cfg["contexto"], "rotulo": rotulo_perfil(cfg["vagas"], cfg["contexto"]),
                           "producao": codigo, "lado": LADO_PUBLICO, "trocavel": True, "em_prova": False,
                           "padrao": codigo == padrao})
        if not perfis and not indisponiveis:
            indisponiveis.append({"producao": None, "motivo": f"not downloaded, or its engine is not installed: run "
                                                              f"'napkin pull {base['familia']}'"})
        perfis.sort(key=lambda p: (p["contexto"], p["vagas"]))
        if padrao is not None and not any(p["producao"] == padrao for p in perfis):
            padrao = None
        resultado[base["id"]] = {"perfis": perfis, "indisponiveis": indisponiveis, "producao_padrao": padrao,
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
               usa `_disparar_troca_publica`.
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
            self._habilitado = executor is not None or os.name == "nt" or os.environ.get(VARIAVEL_LANCADOR) == "1"
        else:
            self._habilitado = bool(habilitar_troca)
        self._trava = threading.RLock()
        self._motor_reservado: Any = None
        self._cache_perfis: tuple[Any, float, dict[str, dict[str, Any]]] | None = None
        self._leitura_vazia: tuple[float, dict[str, dict[str, Any]]] | None = None
        self._troca_pedida: dict[str, Any] | None = None
        self._conclusao_vista: tuple[Any, Any] | None = None
        self._modelos_por_producao: dict[str, tuple[Any, str | None, tuple[str, str] | None,
                                                    dict[str, Any] | None]] = {}

    def _perfis_catalogo(self, somente_cache: bool = False) -> dict[str, dict[str, Any]]:
        """Monta, por modelo do catálogo, os perfis de vagas que o catálogo público traz.

        @param somente_cache True devolve a última leitura boa sem tocar no disco; sem nenhuma, lê o disco no máximo
               uma vez a cada VALIDADE_PERFIS_S (entre as tentativas devolve a última leitura vazia); usado pelo
               `/api/estado`, pelo SSE e pela reconciliação, que rodam a cada segundo.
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
        resultado = {base["id"]: {"perfis": [], "indisponiveis": [], "producao_padrao": None, "dll_por_producao": {}}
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
        return [dict(p) for p in entrada["perfis"]] if entrada else []

    def perfil_ativo(self, estado_motor: dict | None, somente_cache: bool = False) -> dict[str, Any]:
        """Perfil de vagas que o motor vivo está servindo, casado com o catálogo quando existir.

        @param estado_motor Dicionário de `estado()` (usa `vagas` e `contexto_max`).
        @param somente_cache repassado a `_perfis_catalogo` (o `/api/estado` não relê o disco enquanto houver uma
               leitura boa).
        @return dict `{id, vagas, contexto, rotulo, producao, catalogado, casado_por_dll}`; `producao` é None e
                `catalogado` False quando nenhuma produção do modelo serve o perfil vivo; `casado_por_dll` diz se o
                motor publicou a DLL e o casamento a exigiu; com o estado sem os dois números, todos os campos
                numéricos saem None.
        @llmdoc A verdade é o estado do motor, não o catálogo: um perfil que subiu fora do catálogo aparece como
                está, para a interface mostrar e nunca esconder a mudança. A produção viva é a do modelo vivo (que já
                distingue o `-fast` pelo `gdn_mxfp4`) com o mesmo perfil e, quando o motor publica a DLL em
                `modelo_ativo` (`dll_pasta` e `dll`, o `MotorReal`), a mesma DLL (`chave_dll` do `motor_dll` da
                produção). É identificação, não recusa: sem casamento, `producao` sai None, e a troca pedida para o
                modelo dispara em vez de responder "já ativo" para a produção errada. Motor sem DLL publicada
                (simulado) casa só pelo perfil.
        """
        vagas = estado_motor.get("vagas") if isinstance(estado_motor, dict) else None
        contexto = estado_motor.get("contexto_max") if isinstance(estado_motor, dict) else None
        if not isinstance(vagas, int) or not isinstance(contexto, int):
            return {"id": None, "vagas": None, "contexto": None, "rotulo": None, "producao": None,
                    "catalogado": False, "casado_por_dll": False}
        identificador = id_perfil(vagas, contexto)
        dll_viva = chave_dll_viva(estado_motor)
        modelo = id_modelo_ativo(estado_motor)
        dados = self._perfis_catalogo(somente_cache).get(modelo, {})
        dlls = dados.get("dll_por_producao", {})
        casado = next((p for p in dados.get("perfis", [])
                       if p["id"] == identificador and (dll_viva is None or dlls.get(p["producao"]) == dll_viva)),
                      None)
        return {"id": identificador, "vagas": vagas, "contexto": contexto, "rotulo": rotulo_perfil(vagas, contexto),
                "producao": casado["producao"] if casado else None, "catalogado": casado is not None,
                "casado_por_dll": dll_viva is not None}

    def dica_contexto(self, estado_motor: dict | None, tokens_necessarios: int) -> str:
        """Explica, em inglês, o limite do perfil ativo e qual perfil caberia no pedido recusado.

        @param estado_motor Dicionário de `estado()` do motor vivo.
        @param tokens_necessarios Contexto que o pedido precisa (prompt mais `max_tokens`).
        @return str com o modelo, o perfil ativo e o tamanho pedido, seguidos do perfil do mesmo modelo que caberia
                (com o comando da troca) ou, sem nenhum, do maior perfil do modelo e do perfil de outro modelo que
                caberia; ou de que nenhum perfil registrado cabe.
        @llmdoc Usada pela fila na recusa `contexto_excedido` (`FilaMultiplexada.definir_dica_contexto`). Entre os perfis
                trocáveis do mesmo modelo que cabem, aponta o de menor contexto e, no empate, o de mais vagas
                (`_melhor_perfil`). Sem nenhum que caiba, diz o maior perfil do modelo e procura um perfil trocável nos
                outros modelos do catálogo (`_perfil_de_outro_modelo`). Lê os perfis do cache, sem tocar no disco.
        """
        modelo = id_modelo_ativo(estado_motor)
        ativo = self.perfil_ativo(estado_motor, somente_cache=True)
        partes = [f"Active profile of {modelo}: {ativo['rotulo'] or 'unknown'} per slot; this request needs "
                  f"{tokens_necessarios:,} tokens."]
        perfis = [p for p in self.perfis_do_modelo(modelo, somente_cache=True) if p["id"] != ativo["id"]]
        cabem = [p for p in perfis if p["contexto"] >= tokens_necessarios]
        trocavel = _melhor_perfil([p for p in cabem if p["trocavel"]])
        if trocavel is not None:
            partes.append(f"The profile {trocavel['rotulo']} of the same model fits: choose it in the profile "
                          f"selector of /chat or send POST /api/modelo/trocar "
                          f"{{\"modelo\": \"{modelo}\", \"perfil\": \"{trocavel['id']}\"}}.")
            return " ".join(partes)
        if perfis:
            maior = max(perfis, key=lambda p: p["contexto"])
            partes.append(f"No other profile of {modelo} fits it; the largest is {maior['rotulo']}.")
        else:
            partes.append(f"{modelo} has no other profile registered.")
        outro = self._perfil_de_outro_modelo(modelo, tokens_necessarios)
        if outro is None:
            partes.append("No registered profile of any other model fits it either: shorten the conversation or "
                          "lower max_tokens.")
        else:
            id_outro, perfil = outro
            partes.append(f"The profile {perfil['rotulo']} of the model {id_outro} fits: choose that model and "
                          f"profile in /chat or send POST /api/modelo/trocar "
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
        familia = next((m["familia"] for m in MODELOS_CATALOGO if m["id"] == modelo), None)
        candidatos: list[tuple[int, int, int, int, str, dict[str, Any]]] = []
        for ordem, base in enumerate(MODELOS_CATALOGO):
            if base["id"] == modelo:
                continue
            for perfil in self.perfis_do_modelo(base["id"], somente_cache=True):
                if perfil["trocavel"] and perfil["contexto"] >= tokens_necessarios:
                    candidatos.append((0 if base["familia"] == familia else 1, perfil["contexto"], -perfil["vagas"],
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
        return self._perfis_catalogo().get(id_modelo, {}).get("producao_padrao")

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
            for perfil in dados["perfis"]:
                if perfil["producao"].lower() == str(producao).lower():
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
                      "rotulo": rotulo_perfil(cfg["vagas"], cfg["contexto"])}
        self._modelos_por_producao[producao] = (marca, modelo, dll, perfil)
        return modelo, dll, perfil

    def estado_publico(self, estado_motor: dict) -> dict[str, Any]:
        """Estado do motor acrescido do perfil ativo e do estado da troca, para `/api/estado` e o SSE.

        @param estado_motor Dicionário de `estado()` da fila.
        @return dict cópia do estado com `perfil_ativo` (`perfil_ativo`) e `troca_modelo` (`estado_troca_vivo`).
        @throws OSError leitura do arquivo de estado da troca que falhou (`ler_estado_troca`).
        @llmdoc Nenhuma troca de modelo ou de perfil passa sem aparecer aqui: o perfil vem do motor vivo e a troca do
                arquivo de estado da troca, reconciliado com o modelo, o perfil, a DLL e a saúde vivos (a mesma
                reconciliação do `/api/modelo/troca` e do `/api/modelos`). Os perfis vêm do cache (com uma
                leitura boa, o disco só é relido pelo `/api/modelos`; sem nenhuma, no máximo uma vez a cada
                VALIDADE_PERFIS_S), para o `/api/estado` responder rápido a quem o consulta com prazo curto.
        """
        estado = dict(estado_motor)
        estado["perfil_ativo"] = self.perfil_ativo(estado_motor, somente_cache=True)
        estado["troca_modelo"] = self.estado_troca_vivo(estado_motor, estado["perfil_ativo"]["id"])
        return estado

    def estado_troca_vivo(self, estado_motor: dict, perfil_ativo_atual: str) -> dict[str, Any]:
        """Lê o estado da troca reconciliado com o motor vivo: modelo, perfil, DLL e saúde.

        @param estado_motor Dicionário de `estado()` da fila.
        @param perfil_ativo_atual ID do perfil vivo (`perfil_ativo(...)["id"]`); quem chama escolhe se o perfil vem
               do cache (`estado_publico`) ou do disco.
        @return dict o de `ler_estado_troca`.
        @throws TypeError estado do motor que não é dicionário (`motor_saudavel`); OSError leitura do arquivo de
                estado que falhou (`ler_estado_troca`).
        @llmdoc Ponto único da reconciliação para todas as rotas (`/api/estado`, SSE `/api/metricas`,
                `/api/modelo/troca`, `/api/modelos`) e para a conferência de troca concorrente do `solicitar_troca`:
                a mesma troca nunca aparece concluída numa rota e em andamento noutra.
        """
        return self.ler_estado_troca(id_modelo_ativo(estado_motor), perfil_ativo_atual, chave_dll_viva(estado_motor),
                                     saudavel=motor_saudavel(estado_motor))

    def _ler_unificada(self) -> dict[str, Any]:
        """Lê o catálogo público da troca inteiro quando disponível no disco.

        @return Dicionário do catálogo na forma interna (`_unificada_do_catalogo_publico`), ou `{}` se o arquivo não
                existir, não ler ou não for do formato FORMATO_CATALOGO_PUBLICO.
        @llmdoc Leitura somente-consulta; falha de leitura não derruba `/v1/models` nem `/api/modelos`. Uma leitura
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
                `reservar_troca_modelo` e `_gravar_estado_troca` em `solicitar_troca`. As rotas chamam pelo
                `estado_troca_vivo`, que dá os quatro dados vivos de uma vez. Se o arquivo indicar `em_andamento` e o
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
                catálogo não resolver o perfil dessa produção, vale o perfil guardado em memória pelo `solicitar_troca`
                deste processo (o que segura a reserva da fila), para a reserva nunca cair só porque o modelo bate.
        """
        base = {
            "em_andamento": False,
            "fase": "ocioso",
            "modelo": None,
            "producao": None,
            "perfil": None,
            "perfil_rotulo": None,
            "rotulo": None,
            "erro": None,
            "atualizado_em": None,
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
                return dict(base, fase="erro",
                            erro=f"Unreadable model switch state file {self._caminho_estado}: {motivo_ilegivel}; "
                                 "the switch state is unknown, check the engine on the dashboard before switching.")

            modelo_destino, perfil_destino = self._destino_da_producao(bruto.get("producao"))
            pedida = self._troca_pedida
            if (perfil_destino is None and pedida is not None and pedida["perfil"]
                    and pedida["producao"] == bruto.get("producao")):
                perfil_destino = {"id": pedida["perfil"], "rotulo": pedida["perfil_rotulo"]}
            if modelo_destino is None:
                entrada = resolver_entrada_catalogo(bruto.get("modelo"))
                modelo_destino = entrada["id"] if entrada is not None else bruto.get("modelo")
            estado = {
                "em_andamento": bool(bruto.get("em_andamento")),
                "fase": str(bruto.get("fase") or "ocioso"),
                "modelo": modelo_destino,
                "producao": bruto.get("producao"),
                "perfil": perfil_destino["id"] if perfil_destino else None,
                "perfil_rotulo": perfil_destino["rotulo"] if perfil_destino else None,
                "rotulo": bruto.get("rotulo"),
                "erro": bruto.get("erro"),
                "atualizado_em": bruto.get("atualizado_em"),
            }
            mesmo_perfil = (perfil_destino is None or perfil_ativo_atual is None
                            or perfil_ativo_atual == perfil_destino["id"])
            dll_destino = (self._modelo_e_dll_da_producao(bruto["producao"])[1]
                           if dll_viva is not None and bruto.get("producao") else None)
            mesma_producao = dll_viva is None or dll_destino == dll_viva
            if estado["em_andamento"]:
                destino_no_ar = bool(modelo_ativo_atual and modelo_destino and mesmo_perfil and mesma_producao
                                     and modelo_ativo_atual.lower() == str(modelo_destino).lower())
                identidade = (bruto.get("producao"), bruto.get("rotulo"))
                if destino_no_ar and (saudavel or self._conclusao_vista == identidade):
                    estado["em_andamento"] = False
                    estado["fase"] = "concluido"
                    self._conclusao_vista = identidade
                    self._liberar_fila_se_reservada()
                elif self._troca_expirada(estado.get("atualizado_em")):
                    estado["em_andamento"] = False
                    estado["fase"] = "expirado"
                    estado["erro"] = estado["erro"] or "The previous model switch expired without confirmation."
                    self._liberar_fila_se_reservada()
                elif destino_no_ar:
                    estado["fase"] = "aguardando_saude"
                    estado["erro"] = estado["erro"] or ("The target model and profile are up, but the engine is in "
                                                        "an error state; the switch is not done yet.")
            elif self._motor_reservado is not None:
                self._liberar_fila_se_reservada()
            return estado

    def _liberar_fila_se_reservada(self) -> None:
        """Libera a reserva da fila de geração quando a troca termina, falha ou expira.

        @return None
        @llmdoc Idempotente; usada no caminho de erro de `solicitar_troca` e na reconciliação de `ler_estado_troca`.
        """
        motor_ant = self._motor_reservado
        self._motor_reservado = None
        if motor_ant is not None and hasattr(motor_ant, "liberar_troca_modelo"):
            try:
                motor_ant.liberar_troca_modelo()
            except Exception:
                pass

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

    def listar_modelos(self, estado_motor: dict | None = None) -> list[dict[str, Any]]:
        """Monta a lista completa de modelos reais com indicação do modelo ativo e disponibilidade.

        @param estado_motor Dicionário retornado por `motor.estado()` (opcional).
        @return Lista de dicionários de modelos reais, com o modelo ativo sempre na primeira posição.
        @llmdoc Nunca inclui `"mk395"` na lista. Metadados do modelo ativo vêm enriquecidos com o estado vivo. Cada
                item leva `perfis` (os do catálogo, com `ativo` marcado no perfil vivo do modelo ativo),
                `perfil_ativo` (o ID do perfil vivo no modelo ativo, mesmo fora do catálogo; None nos outros) e
                `perfis_indisponiveis` (produções do modelo que não são oferecidas, com o motivo). `contexto_max` e
                `vagas` são os vivos no modelo ativo e, nos outros, os do perfil padrão do catálogo (os declarados
                em MODELOS_CATALOGO sem ele). `producao` é a produção padrão do modelo no catálogo
                (CHAVE_PRODUCAO_PADRAO) e `berco`, o berço dela quando a entrada o traz; sem produção padrão, os dois
                saem None e o modelo só fica `disponivel` se for o ativo.
        """
        ativo_id = id_modelo_ativo(estado_motor)
        ativo_modo = modo_gdn_mxfp4_do_estado(estado_motor)
        ativo_info = estado_motor.get("modelo_ativo") if isinstance(estado_motor, dict) else None
        producoes = self._ler_producoes_unificada()
        perfis_catalogo = self._perfis_catalogo()
        perfil_vivo = self.perfil_ativo(estado_motor)
        itens: list[dict[str, Any]] = []
        encontrou_ativo = False

        for base in MODELOS_CATALOGO:
            eh_ativo = ativo_id.lower() == base["id"].lower() and _modo_pertence_a_entrada(ativo_modo, base)
            if eh_ativo:
                encontrou_ativo = True
            dados_perfis = perfis_catalogo.get(base["id"],
                                               {"perfis": [], "indisponiveis": [], "producao_padrao": None})
            producao_padrao = dados_perfis["producao_padrao"]
            prod_cfg = producoes.get(producao_padrao) if producao_padrao is not None else None
            disponivel = bool(eh_ativo or prod_cfg is not None)
            perfis = [dict(p, ativo=eh_ativo and p["id"] == perfil_vivo["id"]) for p in dados_perfis["perfis"]]
            padrao = next((p for p in perfis if p["padrao"]), None)
            contexto = (
                int(estado_motor["contexto_max"])
                if eh_ativo and isinstance(estado_motor, dict) and estado_motor.get("contexto_max")
                else (padrao["contexto"] if padrao else base["contexto_max"])
            )
            vagas = (
                int(estado_motor["vagas"])
                if eh_ativo and isinstance(estado_motor, dict) and estado_motor.get("vagas")
                else (padrao["vagas"] if padrao else base["vagas"])
            )
            item: dict[str, Any] = {
                "id": base["id"],
                "nome": base["nome"],
                "familia": base["familia"],
                "owned_by": base["owned_by"],
                "producao": producao_padrao,
                "berco": prod_cfg.get("berco") if isinstance(prod_cfg, dict) else None,
                "descricao": base["descricao"],
                "ativo": eh_ativo,
                "disponivel": disponivel,
                "camadas": base["camadas"],
                "oculto": base["oculto"],
                "especialistas": base["especialistas"],
                "top_k": base["top_k"],
                "contexto_max": contexto,
                "vagas": vagas,
                "gdn_mxfp4": (ativo_modo if eh_ativo else base["gdn_mxfp4_modo"]) != 0,
                "gdn_mxfp4_modo": ativo_modo if eh_ativo else base["gdn_mxfp4_modo"],
                "perfis": perfis,
                "perfil_ativo": perfil_vivo["id"] if eh_ativo else None,
                "perfis_indisponiveis": [dict(i) for i in dados_perfis["indisponiveis"]],
            }
            if eh_ativo and isinstance(ativo_info, dict):
                item["modelo_ativo"] = dict(ativo_info)
            itens.append(item)

        if not encontrou_ativo and ativo_id:
            itens.insert(0, {
                "id": ativo_id,
                "nome": ativo_id,
                "familia": ativo_id.lower().replace(" ", "-"),
                "owned_by": "qwen",
                "producao": None,
                "berco": None,
                "descricao": "Active model loaded in the engine",
                "ativo": True,
                "disponivel": True,
                "contexto_max": estado_motor.get("contexto_max") if isinstance(estado_motor, dict) else None,
                "vagas": estado_motor.get("vagas") if isinstance(estado_motor, dict) else None,
                "gdn_mxfp4": ativo_modo != 0,
                "gdn_mxfp4_modo": ativo_modo,
                "modelo_ativo": dict(ativo_info) if isinstance(ativo_info, dict) else None,
                "perfis": [],
                "perfil_ativo": perfil_vivo["id"],
                "perfis_indisponiveis": [],
            })

        itens.sort(key=lambda m: (0 if m["ativo"] else 1))
        return itens

    def listar_modelos_openai(self, estado_motor: dict | None = None) -> list[dict[str, Any]]:
        """Formata o catálogo de modelos reais no esquema da rota `GET /v1/models` da OpenAI.

        @param estado_motor Dicionário retornado por `motor.estado()` (opcional).
        @return Lista `data` compatível com OpenAI (`id`, `object`, `created`, `owned_by` + metadados reais).
        @llmdoc Sem troca configurada (`troca_de_modelo_configurada`), só o modelo ativo é listado. O modelo ativo
                sempre aparece primeiro; cada item leva `ativo`, `producao`, `contexto_max` e `nome`,
                mais os campos extras `perfis` (`id`, `vagas`, `contexto`, `producao`, `ativo`, `trocavel`,
                `em_prova`) e
                `perfil_ativo`; clientes OpenAI ignoram os campos que não conhecem.
        """
        agora = int(time.time())
        saida: list[dict[str, Any]] = []
        itens = self.listar_modelos(estado_motor)
        if not troca_de_modelo_configurada(self):
            itens = [item for item in itens if item["ativo"]]
        for item in itens:
            entrada = {
                "id": item["id"],
                "object": "model",
                "created": agora,
                "owned_by": item["owned_by"],
                "nome": item["nome"],
                "ativo": item["ativo"],
                "disponivel": item["disponivel"],
                "producao": item["producao"],
                "contexto_max": item["contexto_max"],
                "vagas": item["vagas"],
                "gdn_mxfp4": item.get("gdn_mxfp4", False),
                "gdn_mxfp4_modo": item.get("gdn_mxfp4_modo", 0),
                "perfis": [{chave: perfil[chave] for chave in ("id", "vagas", "contexto", "producao", "ativo",
                                                               "trocavel", "em_prova")} for perfil in item["perfis"]],
                "perfil_ativo": item["perfil_ativo"],
            }
            if item.get("modelo_ativo"):
                ativo_limpo = {
                    k: v for k, v in item["modelo_ativo"].items()
                    if k not in ("pasta_pesos", "dll", "dll_pasta")
                }
                entrada["modelo_ativo"] = ativo_limpo
            saida.append(entrada)
        return saida

    def catalogo_api(self, estado_motor: dict) -> dict[str, Any]:
        """Monta o corpo completo de `GET /api/modelos` para o `/chat`.

        @param estado_motor Dicionário retornado por `motor.estado()`.
        @return Dicionário com `modelo_ativo`, `perfil_ativo` (`perfil_ativo`), `modelos`, `troca` e
                `troca_habilitada`.
        @throws TypeError estado que não é dicionário; OSError leitura do arquivo de estado da troca que falhou.
        @llmdoc Usado pelos seletores de modelo e de perfil do cabeçalho do `/chat` e do painel. A `troca` é a do
                `estado_troca_vivo`, a mesma do `/api/estado` e do `/api/modelo/troca`.
        """
        ativo_id = id_modelo_ativo(estado_motor)
        perfil = self.perfil_ativo(estado_motor)
        return {
            "modelo_ativo": ativo_id,
            "perfil_ativo": perfil,
            "modelos": self.listar_modelos(estado_motor),
            "troca": self.estado_troca_vivo(estado_motor, perfil["id"]),
            "troca_habilitada": self._habilitado,
        }

    def solicitar_troca(self, corpo: Any, motor_ou_estado: Any) -> tuple[int, dict[str, Any]]:
        """Valida e dispara a troca do modelo ativo (pelo `napkin serve`, com o catálogo público).

        @param corpo JSON `{modelo?: str, producao?: str, perfil?: str, vagas?: int, contexto?: int}` enviado por
               `POST /api/modelo/trocar`; `perfil` é o ID do perfil (`4x131072`), alternativa a `vagas` e/ou
               `contexto`.
        @param motor_ou_estado Instância do motor/fila (reinspecionada sob trava) ou dict de `estado()`.
        @return Tupla `(status_http, corpo_json)`: 200 se modelo e perfil já ativos, 202 se troca disparada; o corpo
                traz `modelo`, `producao`, `perfil` e `perfil_rotulo` do destino.
        @throws ErroTrocaModelo 400 (modelo, perfil ou produção inválidos, ou modelo sem produção padrão no
                catálogo, em qualquer perfil), 409 (motor ocupado ou troca em curso), 501 (troca desabilitada, ou
                servidor fora do `napkin serve`), 500 (falha).
        @llmdoc Nunca executa troca se houver geração em curso (`em_curso > 0`), fila pendente ou troca concorrente.
                Trocar de perfil é trocar de produção (`_resolver_destino`): o mesmo disparo, a mesma reserva da fila
                (503 nos pedidos durante a troca) e a mesma reconciliação (`estado_troca_vivo`), que só conclui com o
                modelo, o perfil e a DLL vivos iguais aos do destino e o motor saudável. Sem perfil no pedido, outro
                modelo vai ao perfil padrão dele, e o mesmo modelo responde "já ativo". Falha na gravação do estado
                ou no disparo desfaz a reserva da fila e grava a troca como `erro` (`_registrar_falha_disparo`).
        """
        if not isinstance(corpo, dict):
            raise ErroTrocaModelo(400, "Invalid JSON body; send {\"modelo\": \"Qwen4-35B-A3B\"}.")
        entrada, perfil_pedido = self._resolver_destino(corpo)
        producao_padrao = self._producao_padrao(entrada["id"])
        if producao_padrao is None:
            motivos = "; ".join(f"{item['producao'] or CHAVE_PRODUCAO_PADRAO}: {item['motivo']}"
                                for item in self._perfis_catalogo().get(entrada["id"], {}).get("indisponiveis", []))
            raise ErroTrocaModelo(
                400,
                f"No usable default production for {entrada['id']} in the switch catalog; "
                f"the model cannot be switched to in any profile. Unavailable: {motivos or 'none listed'}.",
            )

        def _ler_estado() -> dict | None:
            if isinstance(motor_ou_estado, dict):
                return motor_ou_estado
            if hasattr(motor_ou_estado, "estado"):
                return motor_ou_estado.estado()
            return None

        with self._trava:
            estado_motor = _ler_estado()
            ativo_id = id_modelo_ativo(estado_motor)
            ativo_modo = modo_gdn_mxfp4_do_estado(estado_motor)
            perfil_vivo = self.perfil_ativo(estado_motor)
            mesmo_modelo = ativo_id.lower() == entrada["id"].lower() and _modo_pertence_a_entrada(ativo_modo, entrada)
            # Já ativo só com a mesma produção viva quando o motor publica a DLL (`casado_por_dll`): sem perfil pedido,
            # a viva tem de ser um perfil do catálogo do modelo; com perfil pedido, a produção dele. Sem DLL publicada
            # (motor simulado), vale só o perfil.
            por_dll = perfil_vivo["casado_por_dll"]
            if mesmo_modelo and (
                    (perfil_pedido is None and (perfil_vivo["catalogado"] or not por_dll))
                    or (perfil_pedido is not None and perfil_pedido["id"] == perfil_vivo["id"]
                        and (not por_dll or perfil_pedido["producao"] == perfil_vivo["producao"]))):
                return 200, {
                    "ja_ativo": True,
                    "aceito": False,
                    "em_andamento": False,
                    "modelo": entrada["id"],
                    "producao": perfil_vivo["producao"] or producao_padrao,
                    "perfil": perfil_vivo["id"],
                    "perfil_rotulo": perfil_vivo["rotulo"],
                    "gdn_mxfp4_modo": ativo_modo,
                }
            if perfil_pedido is None:
                perfil_pedido = next((p for p in self.perfis_do_modelo(entrada["id"]) if p["padrao"]), None)
                if perfil_pedido is None:
                    raise ErroTrocaModelo(
                        400,
                        f"The default production {producao_padrao} of {entrada['id']} is not among its profiles; "
                        "reload the model list and try again.",
                    )
            producao_destino = perfil_pedido["producao"]

            if not self._habilitado:
                raise ErroTrocaModelo(501, "On-demand model switching is not enabled on this instance.")

            producoes = self._ler_producoes_unificada()
            if producao_destino not in producoes:
                raise ErroTrocaModelo(
                    400,
                    f"Production {producao_destino} ({entrada['id']}) is not registered in the switch catalog.",
                )

            if isinstance(estado_motor, dict):
                situacao = estado_motor.get("estado")
                fila = int(estado_motor.get("fila") or 0)
                em_curso = int(estado_motor.get("em_curso") or 0)
                req_atual = estado_motor.get("requisicao_atual")
                if situacao not in (None, "ocioso", "erro") or fila > 0 or em_curso > 0 or req_atual is not None:
                    raise ErroTrocaModelo(
                        409,
                        "The engine has a generation or queue in progress; wait for it to finish before switching "
                        "models.",
                    )

            atual_troca = self.estado_troca_vivo(estado_motor, perfil_vivo["id"])
            if atual_troca.get("em_andamento"):
                raise ErroTrocaModelo(
                    409,
                    f"A model switch to {atual_troca.get('modelo') or atual_troca.get('producao')} is already in "
                    "progress.",
                )

            reservou_fila = False
            if hasattr(motor_ou_estado, "reservar_troca_modelo"):
                if not motor_ou_estado.reservar_troca_modelo():
                    raise ErroTrocaModelo(
                        409,
                        "The engine has a generation or queue in progress; wait for it to finish before switching "
                        "models.",
                    )
                reservou_fila = True
                self._motor_reservado = motor_ou_estado

            def _desfazer_reserva() -> None:
                if reservou_fila:
                    self._liberar_fila_se_reservada()

            destino = dict(entrada, producao=producao_destino)
            perfil_id = perfil_pedido["id"]
            perfil_rotulo = perfil_pedido["rotulo"]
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
                _desfazer_reserva()
                raise ErroTrocaModelo(500, f"Failed to write the model switch state: {erro}") from erro
            self._troca_pedida = {"producao": producao_destino, "perfil": perfil_id, "perfil_rotulo": perfil_rotulo}

            executor = self._executor if self._executor is not None else _disparar_troca_publica

        try:
            executor(destino, rotulo, pasta_exec, self._caminho_estado)
        except Exception as erro:
            with self._trava:
                try:
                    complemento = self._registrar_falha_disparo(registro_estado, str(erro))
                finally:
                    _desfazer_reserva()
            if isinstance(erro, ErroTrocaModelo):
                if not complemento:
                    raise
                raise ErroTrocaModelo(erro.status, erro.mensagem + complemento) from erro
            raise ErroTrocaModelo(500, f"Failed to start the model switch: {erro}{complemento}") from erro

        return 202, {
            "aceito": True,
            "ja_ativo": False,
            "em_andamento": True,
            "modelo": entrada["id"],
            "producao": producao_destino,
            "perfil": perfil_id,
            "perfil_rotulo": perfil_rotulo,
            "gdn_mxfp4_modo": entrada["gdn_mxfp4_modo"],
            "rotulo": rotulo,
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
        """Resolve o modelo e o perfil pedidos em `POST /api/modelo/trocar`.

        @param corpo JSON do pedido: `modelo` (ou `id`), ou `producao`; e, opcional, `perfil` (`4x131072`) ou `vagas`
               e/ou `contexto`.
        @return tupla `(entrada do catálogo, perfil ou None)`; perfil None quando o pedido não escolhe perfil.
        @throws ErroTrocaModelo 400 modelo ou produção desconhecidos, produção que não é perfil oferecido do modelo
                dela, `producao` junto de `modelo` ou de perfil (`perfil`, `vagas` ou `contexto`), perfil malformado,
                perfil pedido com mais de uma vaga e contexto acima de 262.144 (`motivo_regra_contexto`), ou perfil
                que o modelo não tem (a mensagem lista os perfis do modelo).
        @llmdoc Uma `producao` que é perfil de um modelo já escolhe modelo e perfil, lida do catálogo em vigor no disco
                (não do cache, que pode ser anterior a uma regravação do catálogo); uma produção do catálogo fora dos
                perfis (a que não cabe na memória livre) é recusada, em vez de virar a padrão. Pedido contraditório (`producao`
                com `modelo`, ou com perfil) é recusado, em vez de uma escolha descartar a outra. Com
                `vagas` e `contexto` juntos o perfil é `<vagas>x<contexto>`; com um só, o único perfil do modelo com
                aquele valor (dois ou mais é pedido ambíguo, 400). Um perfil pedido (`perfil` na forma
                `<vagas>x<contexto>`, ou `vagas` e `contexto` juntos) que fere a regra do contexto acima de 262.144 é
                recusado com ela dita, antes da busca nos perfis do modelo.
        """
        alvo = corpo.get("modelo") or corpo.get("id")
        pedido_perfil = corpo.get("perfil")
        vagas, contexto = corpo.get("vagas"), corpo.get("contexto")
        producao_pedida = corpo.get("producao")
        if producao_pedida is not None and alvo:
            raise ErroTrocaModelo(400, "Send either modelo or producao, not both: a production already chooses the "
                                       "model and its profile.")
        if producao_pedida is not None and (pedido_perfil is not None or vagas is not None or contexto is not None):
            raise ErroTrocaModelo(400, "A production already chooses its profile; send producao without perfil, "
                                       "vagas or contexto.")
        if not alvo:
            id_modelo, perfil_da_producao = self._destino_da_producao(producao_pedida, somente_cache=False)
            entrada = resolver_entrada_catalogo(id_modelo) if id_modelo else None
            if entrada is not None and (perfil_da_producao is None or "producao" not in perfil_da_producao):
                raise ErroTrocaModelo(400, f"Production {producao_pedida} is not a profile offered for "
                                           f"{entrada['id']} in the switch catalog; it cannot be switched to from the "
                                           f"HTTP server.")
            if entrada is not None:
                return entrada, perfil_da_producao
            alvo = producao_pedida
        else:
            entrada = resolver_entrada_catalogo(alvo)
        if entrada is None:
            permitidos = ", ".join(item["id"] for item in MODELOS_CATALOGO)
            raise ErroTrocaModelo(400, f"Unknown model: {alvo!r}. Available models: {permitidos}.")
        if pedido_perfil is None and vagas is None and contexto is None:
            return entrada, None
        for nome, valor in (("vagas", vagas), ("contexto", contexto)):
            if valor is not None and (isinstance(valor, bool) or not isinstance(valor, int) or valor < 1):
                raise ErroTrocaModelo(400, f"Invalid {nome}: {valor!r}; send a positive integer.")
        if pedido_perfil is not None and not isinstance(pedido_perfil, str):
            raise ErroTrocaModelo(400, f"Invalid perfil: {pedido_perfil!r}; send a profile id such as \"4x131072\".")
        forma = re.fullmatch(r"(\d+)x(\d+)", pedido_perfil.strip().lower()) if pedido_perfil is not None else None
        vagas_pedidas, contexto_pedido = (int(forma[1]), int(forma[2])) if forma else (vagas, contexto)
        perfis = self.perfis_do_modelo(entrada["id"])
        if pedido_perfil is not None:
            candidatos = [p for p in perfis if p["id"] == pedido_perfil.strip().lower()]
        else:
            candidatos = [p for p in perfis if (vagas is None or p["vagas"] == vagas)
                          and (contexto is None or p["contexto"] == contexto)]
        if len(candidatos) == 1:
            return entrada, candidatos[0]
        if not candidatos and vagas_pedidas is not None and contexto_pedido is not None:
            sufixo = f"-{vagas_pedidas}x{contexto_pedido}"
            indisponiveis = self._perfis_catalogo().get(entrada["id"], {}).get("indisponiveis", [])
            for item in indisponiveis:
                prod = item.get("producao")
                if ((isinstance(prod, str) and prod.endswith(sufixo))
                        or (item.get("vagas") == vagas_pedidas and item.get("contexto") == contexto_pedido)):
                    motivo_indisp = item.get("motivo") or "does not fit the free memory"
                    raise ErroTrocaModelo(400, f"Profile {vagas_pedidas}x{contexto_pedido} is not available for "
                                               f"{entrada['id']}: {motivo_indisp}")
            if vagas_pedidas != 1 and contexto_pedido > CONTEXTO_MAXIMO_VARIAS_VAGAS:
                raise ErroTrocaModelo(400, motivo_regra_contexto(vagas_pedidas, contexto_pedido) + ".")
        disponiveis = ", ".join(f"{p['id']} ({p['rotulo']})" for p in perfis) or "none registered"
        pedido = pedido_perfil if pedido_perfil is not None else " ".join(
            f"{nome}={valor}" for nome, valor in (("vagas", vagas), ("contexto", contexto)) if valor is not None)
        motivo = "matches more than one profile" if candidatos else "is not available"
        raise ErroTrocaModelo(400, f"Profile {pedido} {motivo} for {entrada['id']}. Available profiles: "
                                   f"{disponiveis}.")
