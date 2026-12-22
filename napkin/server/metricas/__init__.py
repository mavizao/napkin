"""Métricas de sistema próprias do NAPKIN para o servidor HTTP.

Responsabilidades:
- Agrupar o leitor do Windows (`sistema.py`: typeperf, ADL e memória) e o registrador de relógio que ele usa.

O registro, o histórico, o coletor e a vazão ao vivo são do pacote `llm_http_server`.

@package napkin.server.metricas
@llmdoc Sem importações implícitas: quem usa importa `napkin.server.metricas.sistema`.
"""
