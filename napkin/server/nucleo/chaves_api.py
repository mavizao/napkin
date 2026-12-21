"""Nomes em inglês das chaves JSON e dos valores enumerados das respostas do painel (`/api/*`, o SSE de
`/api/metricas`, `/health` e os extras de `/v1/models`).

Responsabilidades:
- Guardar o mapa único chave interna (português) → chave pública (inglês) das respostas do painel, com o mesmo nome em
  inglês para a mesma chave em qualquer ponto do corpo.
- Converter recursivamente um corpo de resposta pronto (dicionários, listas e tuplas) para as chaves públicas.
- Guardar o mapa único dos valores enumerados (estado do motor, fase da troca, motivo da requisição, sessão e modo do
  motor real, modo e motivo de invalidação do cache de prefixo, categoria e extrator do anexo) → valor público em
  inglês, e traduzir esses valores só nos caminhos conhecidos de cada corpo (`valores_em_ingles`).

O código do servidor continua com as chaves e os valores internos em português: o estado do motor, a fila, o catálogo,
o Registro (que grava nomes de métrica, colunas e o `motivo` da requisição no SQLite), os arquivos de estado da troca
(escritos e lidos também por `napkin/troca.py` e pelas ferramentas de troca) e o protocolo com o executável C++. A
conversão acontece só na saída HTTP (`nucleo.servidor.registrar_rotas_api`, `tradutores.openai.saude` e
`tradutores.openai.modelos`), então nenhuma comparação interna, arquivo já gravado em disco nem protocolo muda.

@package napkin.server.nucleo.chaves_api
@llmdoc Chave fora do mapa sai como está (as que já estão em inglês, como `id`, `status`, `prompt`, `top_k`). Os
        nomes de métrica (`fila`, `ram_usada_gb`...) e de tabela do Registro (`amostras_segundo`...) aparecem como chaves de
        `metricas`, do histórico, de `fontes_sistema` e do armazenamento, e por isso também estão no mapa. Os valores
        enumerados são traduzidos por caminho (CAMINHOS_*), nunca por nome de chave solto, porque a mesma chave
        interna (`estado`, `fase`, `modo`, `motivo`) carrega domínios diferentes em pontos diferentes do corpo; valor
        fora do mapa (identificador, texto livre, valor de configuração) sai como está.
"""

from __future__ import annotations

from typing import Any

CHAVES_API: dict[str, str] = {
    # Estado do motor e da fila (`GET /api/estado` e `estado` do SSE).
    "estado": "state",
    "fila": "queue",
    "em_curso": "in_flight",
    "contexto": "context",
    "contexto_usado": "context_used",
    "contexto_max": "max_context",
    "modelo": "model",
    "modelos": "models",
    "modelo_nome": "model_name",
    "modelo_ativo": "active_model",
    "vaga": "slot",
    "vagas": "slots",
    "requisicao_atual": "current_request",
    "motor_real": "real_engine",
    "cache_prefixo": "prefix_cache",
    "sequencias": "sequences",
    "lote": "batch",
    "partida_motor": "engine_start",
    "gdn_mxfp4_modo": "gdn_mxfp4_mode",
    "gdn_mxfp4_modos": "gdn_mxfp4_modes",
    # Requisição atual e sequências do lote.
    "progresso": "progress",
    "consumidos": "consumed",
    "tokens_prompt": "prompt_tokens",
    "tokens_saida": "output_tokens",
    "passos": "steps",
    "drafts_aceitos": "accepted_drafts",
    "aceitacao": "acceptance",
    "idade_ms": "age_ms",
    "encerrando": "closing",
    # Modelo ativo e catálogo (`GET /api/modelos`).
    "nome": "name",
    "familia": "family",
    "familia_ui": "ui_family",
    "arquitetura": "architecture",
    "camadas": "layers",
    "oculto": "hidden",
    "especialistas": "experts",
    "hc_posto": "hc_rank",
    "pasta_pesos": "weights_dir",
    "dll_pasta": "dll_dir",
    "modo": "mode",
    "rota_lote": "batch_route",
    "descricao": "description",
    "ativo": "active",
    "disponivel": "available",
    "berco": "cradle",
    "producao": "production",
    "perfis": "profiles",
    "perfis_indisponiveis": "unavailable_profiles",
    "indisponiveis": "unavailable",
    "padrao": "default",
    "producao_padrao": "default_production",
    "lado": "side",
    "trocavel": "switchable",
    "em_prova": "on_trial",
    # Perfil de vagas e troca de modelo ou de perfil.
    "perfil": "profile",
    "perfil_ativo": "active_profile",
    "perfil_rotulo": "profile_label",
    "perfil_origem": "profile_origin",
    "rotulo": "label",
    "catalogado": "cataloged",
    "casado_por_dll": "matched_by_dll",
    "troca": "switch",
    "troca_modelo": "model_switch",
    "troca_habilitada": "switch_enabled",
    "em_andamento": "in_progress",
    "fase": "phase",
    "erro": "error",
    "motivo": "reason",
    "atualizado_em": "updated_at",
    "ja_ativo": "already_active",
    "aceito": "accepted",
    # Detalhe do motor real (`motor_real`).
    "sessao": "session",
    "residente_pid": "resident_pid",
    "contaminado": "contaminated",
    "ultimo_erro": "last_error",
    "trava_gpu": "gpu_lock",
    "requisicoes_na_troca": "requests_in_switch",
    "liberar_apos_ocioso_s": "release_after_idle_s",
    "intervalo_cessao_s": "yield_interval_s",
    "cessao": "yield",
    "instante": "timestamp",
    "opcoes_retiradas_lote": "batch_removed_options",
    "programas_justapostos": "juxtaposed_programs",
    # Cache de prefixo e prefixo por vaga do lote.
    "posicao_guardada": "saved_position",
    "reaproveitamentos": "reuses",
    "reaproveitamentos_radix_cross_vaga": "radix_cross_slot_reuses",
    "tokens_reaproveitados": "reused_tokens",
    "invalidacoes": "invalidations",
    "ultimo_motivo_invalidacao": "last_invalidation_reason",
    "origem": "origin",
    "prefixo": "prefix",
    "posicoes_por_vaga": "positions_per_slot",
    "nos_radix": "radix_nodes",
    # Telemetria do lote.
    "capacidade": "capacity",
    "ocupadas": "occupied",
    "passos_lote": "batch_steps",
    "sequencias_por_passo": "sequences_per_step",
    "linhas": "rows",
    "falha": "failure",
    "politica_lote_npu": "npu_batch_policy",
    "blocos_agrupados_d0": "grouped_blocks_d0",
    # SSE de `/api/metricas`.
    "instantaneo": "snapshot",
    "razao_tokens": "token_ratio",
    "tempo_no_ar_s": "uptime_s",
    "fontes_sistema": "system_sources",
    "vazao_ao_vivo": "live_throughput",
    "agora": "now",
    "metricas": "metrics",
    "agregados": "aggregates",
    "armazenamento": "storage",
    "erro_gravacao": "write_error",
    "ultimo": "last",
    "serie": "series",
    "amostra": "sample_count",
    "requisicoes_por_minuto": "requests_per_minute",
    "taxa_reaproveitamento_cache": "cache_reuse_rate",
    "taxa_reingestao": "reingestion_rate",
    "mtp_aceitacao_media": "mtp_acceptance_mean",
    "linhas_ultimas_24h": "rows_last_24h",
    "crescimento_bytes_dia": "growth_bytes_per_day",
    "retencao_s": "retention_s",
    "medido_em": "measured_at",
    "amostras_segundo": "samples_second",
    "amostras_minuto": "samples_minute",
    "amostras_hora": "samples_hour",
    "requisicoes": "requests",
    "carga": "loaded_at",
    "ultima_hora": "last_hour",
    "ultimas_24h": "last_24h",
    "desde_carga": "since_load",
    "gerados": "generated",
    "prefill_novo": "new_prefill",
    "em_cache": "cached",
    "fonte": "source",
    "intervalo_s": "interval_s",
    "pedidos": "requests",
    "inicio": "start",
    "fim": "end",
    # Nomes de métrica (chaves de `metricas`, do histórico e de `fontes_sistema`) e colunas das requisições.
    "ram_usada_gb": "ram_used_gb",
    "gpu_uso_pct": "gpu_usage_pct",
    "gpu_mem_dedicada_gb": "gpu_mem_dedicated_gb",
    "gpu_mem_compartilhada_gb": "gpu_mem_shared_gb",
    "potencia_w": "power_w",
    "disco_leitura_mb_s": "disk_read_mb_s",
    "disco_escrita_mb_s": "disk_write_mb_s",
    "npu_uso_pct": "npu_usage_pct",
    "tempo_por_token_ms": "time_per_token_ms",
    "mtp_aceitacao": "mtp_acceptance",
    "duracao_ms": "duration_ms",
    "engram_faltas": "engram_misses",
    "engram_espera_ms": "engram_wait_ms",
    "preparo_ms": "setup_ms",
    "ttft_com_preparo_ms": "ttft_with_setup_ms",
    "hora": "time",
    "reaproveitado": "reused",
    "saida": "output",
    "espera_entrada_ms": "entry_wait_ms",
    "diagnostico_ferramentas": "tool_diagnostics",
    "preaquecimento_engram": "engram_prewarm",
    # Recibo do preaquecimento Engram (`PreaquecimentoEngram.recibo`), nos extras da linha de `/api/requisicoes`.
    "pedacos": "chunks",
    "pedacos_feitos": "chunks_done",
    "cancelado": "cancelled",
    "adiante": "ahead",
    "por_pedaco": "per_chunk",
    "indice": "index",
    "ids_distintos": "distinct_ids",
    "faixas": "ranges",
    "fatias": "slices",
    "fatias_recusadas": "refused_slices",
    "codigo_recusa": "refusal_code",
    "liberado_ms": "released_ms",
    "inicio_ms": "start_ms",
    "ids_ms": "ids_ms",
    "fim_ms": "end_ms",
    # Extração de anexo (`POST /api/anexos/extrair`).
    "categoria": "category",
    "extensao": "extension",
    "linguagem": "language",
    "tamanho_bytes": "size_bytes",
    "paginas": "pages",
    "caracteres": "characters",
    "caracteres_originais": "original_characters",
    "truncado": "truncated",
    "tokens_estimados": "estimated_tokens",
    "extrator": "extractor",
    "texto": "text",
}
"""Mapa único chave interna → chave pública das respostas do painel. Dois nomes internos só dividem o mesmo nome
público quando nunca aparecem no mesmo dicionário (`requisicoes` e `pedidos` → `requests`)."""


def chaves_em_ingles(objeto: Any) -> Any:
    """Converte as chaves de um corpo de resposta do painel para os nomes públicos em inglês.

    @param objeto Corpo pronto para `json.dumps` (dicionário, lista, tupla ou valor simples).
    @return Cópia com cada chave de dicionário trocada pelo nome de `CHAVES_API` (as ausentes ficam como estão);
            tuplas viram listas, como o `json.dumps` já as escreveria; valores simples voltam iguais.
    @llmdoc Recursiva em toda a profundidade, porque o estado do motor leva dicionários aninhados (`motor_real`,
            `cache_prefixo`, `lote`, `requisicao_atual`). Nunca altera o objeto recebido, que pode ser o estado
            interno compartilhado.
    """
    if isinstance(objeto, dict):
        return {(CHAVES_API.get(chave, chave) if isinstance(chave, str) else chave): chaves_em_ingles(valor)
                for chave, valor in objeto.items()}
    if isinstance(objeto, (list, tuple)):
        return [chaves_em_ingles(valor) for valor in objeto]
    return objeto


VALORES_PUBLICOS_EN: dict[str, dict[str, str]] = {
    # `estado` do motor (`state` de `/api/estado` e do SSE, `engine` do `/health`) e de cada item de `sequencias`
    # (`ESTADOS` de `motor/base.py` e `ESTADOS_SEQUENCIA` de `motor/condutor_lote.py`).
    "estado_motor": {
        "ocioso": "idle",
        "lendo": "reading",
        "gerando": "generating",
        "fila": "queued",
        "erro": "error",
        "entrando": "admitting",
        "concluindo": "finishing",
    },
    # `fase` da troca de modelo ou de perfil (`troca_modelo` de `/api/estado` e do SSE, `troca` de `/api/modelos`,
    # corpo de `/api/modelo/troca`): as do controlador (`catalogo_modelos.py`), as do `napkin serve` (`troca.py`) e as
    # do roteiro de troca de produção; as do orquestrador do REDLINE ficam no mapa com os mesmos nomes de lá.
    "fase_troca": {
        "ocioso": "idle",
        "iniciando": "starting",
        "preparando": "preparing",
        "pausando_atual": "pausing_current",
        "instalando_destino": "installing_target",
        "subindo_destino": "starting_target",
        "trocando": "switching",
        "aguardando_saude": "waiting_for_health",
        "concluido": "done",
        "erro": "error",
        "expirado": "expired",
        "preparando_config": "preparing_config",
        "reiniciando_worker": "restarting_worker",
        "aguardando_worker": "waiting_for_worker",
        "reiniciando_http": "restarting_http",
    },
    # `motivo` da linha de `/api/requisicoes` (`MOTIVOS_FIM`, mais `erro` e `cancelada` da fila).
    "motivo_requisicao": {
        "fim_turno": "end_turn",
        "max_tokens": "max_tokens",
        "parada": "stop_sequence",
        "chamada": "tool_call",
        "erro": "error",
        "cancelada": "cancelled",
    },
    # `motor_real.sessao` do estado do motor real.
    "sessao_motor_real": {"ausente": "absent", "preparando": "preparing", "pronta": "ready"},
    # `motor_real.modo` e `modelo_ativo.modo` (`MODOS` de `motor/real.py`).
    "modo_motor": {
        "sessao_continua": "continuous_session",
        "troca_por_requisicao": "session_per_request",
        "sessao_aberta": "open_session",
        "lote": "batch",
    },
    # `cache_prefixo.modo` do estado do motor.
    "modo_cache_prefixo": {"vaga": "slot", "sessao": "session"},
    # `ultimo_motivo_invalidacao` do cache de prefixo (sessão aberta e prefixo por vaga do lote).
    "motivo_invalidacao": {
        "erro": "error",
        "troca_nova": "new_exchange",
        "base_zero": "base_zero",
        "recusa": "refusal",
        "interrupcao": "interruption",
        "fim_troca": "exchange_end",
        "radix_externo": "external_radix",
    },
    # `categoria` e `extrator` de `POST /api/anexos/extrair` (`pdf`, `pypdf` e `pdftotext` já estão em inglês).
    "categoria_anexo": {"codigo": "code", "texto": "text"},
    "extrator_anexo": {"texto": "text", "interno": "internal"},
}
"""Valor público (inglês) de cada valor enumerado interno, por campo. Os mesmos nomes do REDLINE
(`redline/server/backend/base.py`) para os mesmos valores."""

Caminhos = tuple[tuple[tuple[str, ...], str], ...]
"""Pares (caminho de chaves internas, campo de VALORES_PUBLICOS_EN); `[]` no caminho é cada item de uma lista."""

CAMINHOS_ESTADO: Caminhos = (
    (("estado",), "estado_motor"),
    (("sequencias", "[]", "estado"), "estado_motor"),
    (("motor_real", "sessao"), "sessao_motor_real"),
    (("motor_real", "modo"), "modo_motor"),
    (("modelo_ativo", "modo"), "modo_motor"),
    (("cache_prefixo", "modo"), "modo_cache_prefixo"),
    (("cache_prefixo", "ultimo_motivo_invalidacao"), "motivo_invalidacao"),
    (("lote", "prefixo", "ultimo_motivo_invalidacao"), "motivo_invalidacao"),
    (("troca_modelo", "fase"), "fase_troca"),
)
"""Caminhos dos valores enumerados no estado público do motor (`GET /api/estado`)."""
CAMINHOS_SSE: Caminhos = tuple((("estado",) + caminho, campo) for caminho, campo in CAMINHOS_ESTADO)
"""Os de CAMINHOS_ESTADO dentro do `estado` de cada evento `metricas` do SSE de `/api/metricas`."""
CAMINHOS_CATALOGO: Caminhos = (
    (("troca", "fase"), "fase_troca"),
    (("modelos", "[]", "modelo_ativo", "modo"), "modo_motor"),
)
"""Caminhos em `GET /api/modelos` (`ControladorTrocaModelo.catalogo_api`)."""
CAMINHOS_TROCA: Caminhos = ((("fase",), "fase_troca"),)
"""Caminho em `GET /api/modelo/troca` (`ControladorTrocaModelo.estado_troca_vivo`)."""
CAMINHOS_REQUISICOES: Caminhos = ((("[]", "motivo"), "motivo_requisicao"),)
"""Caminho em `GET /api/requisicoes` (lista de linhas do Registro)."""
CAMINHOS_ANEXO: Caminhos = (
    (("categoria",), "categoria_anexo"),
    (("extrator",), "extrator_anexo"),
)
"""Caminhos em `POST /api/anexos/extrair` (`anexos.extrair_anexo`)."""
CAMINHOS_MODELOS_OPENAI: Caminhos = ((("[]", "modelo_ativo", "modo"), "modo_motor"),)
"""Caminho na lista `data` de `GET /v1/models` (`ControladorTrocaModelo.listar_modelos_openai`)."""


def valor_publico_en(campo: str, valor: Any) -> Any:
    """Devolve o valor público (inglês) de um valor enumerado interno.

    @param campo Nome do campo em `VALORES_PUBLICOS_EN` (por exemplo `estado_motor`).
    @param valor Valor interno (em português) como o código o guarda e compara.
    @return O valor em inglês; texto fora do mapa e valor que não é texto (None, número, dicionário) voltam iguais.
    @throws KeyError Campo fora de `VALORES_PUBLICOS_EN` (erro de programação, nunca de dado).
    @llmdoc Ponto único da tradução de valores enumerados nas respostas; só deve ser chamado na saída, nunca antes de
            uma comparação interna.
    """
    mapa = VALORES_PUBLICOS_EN[campo]
    return mapa.get(valor, valor) if isinstance(valor, str) else valor


def _traduzir_caminho(objeto: Any, caminho: tuple[str, ...], campo: str) -> Any:
    """Traduz o valor no fim de um caminho, copiando só os contêineres do caminho.

    @param objeto Dicionário, lista ou valor do ponto atual do corpo.
    @param caminho Passos restantes: nome de chave interna, ou `[]` para cada item de uma lista ou tupla.
    @param campo Campo de `VALORES_PUBLICOS_EN` do valor no fim do caminho.
    @return O objeto com o valor traduzido (cópia rasa de cada dicionário e lista do caminho); o próprio objeto quando
            o caminho não existe nele.
    @llmdoc Nunca altera o objeto recebido, que pode ser o estado interno compartilhado do motor ou do controlador.
    """
    if not caminho:
        return valor_publico_en(campo, objeto)
    passo, resto = caminho[0], caminho[1:]
    if passo == "[]":
        if isinstance(objeto, (list, tuple)):
            return [_traduzir_caminho(item, resto, campo) for item in objeto]
        return objeto
    if isinstance(objeto, dict) and passo in objeto:
        copia = dict(objeto)
        copia[passo] = _traduzir_caminho(objeto[passo], resto, campo)
        return copia
    return objeto


def valores_em_ingles(objeto: Any, caminhos: Caminhos) -> Any:
    """Traduz os valores enumerados de um corpo de resposta, ainda com as chaves internas, nos caminhos dados.

    @param objeto Corpo montado pela rota, com as chaves internas em português.
    @param caminhos Um dos CAMINHOS_* deste módulo.
    @return Cópia com os valores dos caminhos em inglês (`valor_publico_en`); o resto do corpo é o mesmo objeto.
    @llmdoc Chamada antes de `chaves_em_ingles`, porque os caminhos usam as chaves internas. Corpo de erro
            (`{"erro": ...}`) não tem os caminhos e passa igual.
    """
    for caminho, campo in caminhos:
        objeto = _traduzir_caminho(objeto, caminho, campo)
    return objeto
