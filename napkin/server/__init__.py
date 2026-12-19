"""Servidor HTTP local do motor de inferência megakernel no Ryzen 395.

Responsabilidades:
- Agrupar o núcleo HTTP, os adaptadores do motor, os tradutores das APIs Anthropic e OpenAI,
  o registro de métricas e os arquivos estáticos do painel e do chat.
- Ser executado com `python -m napkin.server --porta 8080 --motor simulado|real`.

@package napkin.server
@llmdoc Pacote raiz do servidor HTTP do mk395; o contrato entre os módulos está em
        `SERVIDOR-HTTP-20261119/CONTRATO.md` e o ponto de entrada em `__main__.py`.
"""
