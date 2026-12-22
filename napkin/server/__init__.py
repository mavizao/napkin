"""Servidor HTTP local do NAPKIN: o motor, a troca de modelo e a montagem sobre o pacote `llm_http_server`.

Responsabilidades:
- Agrupar os adaptadores do motor (`motor/`), o catálogo e a troca de modelo (`catalogo_modelos.py`) e o leitor das
  métricas do Windows (`metricas/`).
- Ser executado com `python -m napkin.server --engine-config <JSON>` ou `--simulated`.

As rotas, as APIs OpenAI e Anthropic, a fila, o registro de métricas, o painel e o chat são do `llm_http_server`.

@package napkin.server
@llmdoc O contrato entre o motor e o servidor está em `llm_http_server.contract`; o ponto de entrada, em `__main__.py`.
"""
