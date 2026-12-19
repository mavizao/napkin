"""Núcleo HTTP do servidor mk395.

Responsabilidades:
- Expor a tabela de rotas (`rotas`), o envoltório que serializa o motor (`fila`),
  a entrega dos arquivos estáticos (`estaticos`), o servidor HTTP com despacho e SSE (`servidor`) e a admissão
  das requisições com o fechamento cooperativo (`admissao`).

@package napkin.server.nucleo
@llmdoc Pacote do núcleo; os tradutores só dependem de `rotas.registrar(metodo, caminho, funcao)`.
"""
