"""Troca de modelo pública do `napkin serve`: o catálogo que o servidor oferece e a troca pedida pelo `/chat`.

Responsabilidades:
- Gravar o catálogo da troca (`dados\\motor\\catalogo-troca.json`): os modelos baixados com o motor instalado, cada
  um nos modos do catálogo dos modelos, com as combinações medidas no molde; no modelo carregado, só as que cabem na
  memória livre ficam trocáveis.
- Fazer a troca quando o servidor sai com CODIGO_SAIDA_TROCA: ler o destino do arquivo de estado, parar e subir o
  residente quando o modelo ou o modo mudam, montar a configuração do perfil e devolver ao `napkin serve` o que ele
  precisa para subir o servidor de novo, gravando as fases no mesmo arquivo que o modal do `/chat` acompanha.
- Voltar à origem, com o erro gravado, quando a troca falha (por exemplo um perfil que não cabe depois da carga).

100% Windows: nada de WSL nem roteiro; é o próprio processo do `napkin serve`, no console de quem o abriu.

@package napkin.troca
@llmdoc As constantes do protocolo entre a CLI e o servidor (código de saída, variável do lançador, formato do
        catálogo e arquivos) moram aqui, num módulo sem dependências pesadas, e o servidor as importa daqui.
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .plataforma import memoria_host_livre

RAIZ = Path(__file__).resolve().parent.parent
CODIGO_SAIDA_TROCA = 75
"""Código de saída do servidor que pede ao `napkin serve` a troca gravada no arquivo de estado."""
VARIAVEL_LANCADOR = "NAPKIN_SWITCH_LAUNCHER"
"""Variável de ambiente que o `napkin serve` põe em 1 para o servidor: ele roda sob o `napkin serve`."""
VARIAVEL_CATALOGO = "NAPKIN_CATALOG_PATH"
"""Variável de ambiente com o caminho do catálogo da troca, lida pelo servidor (`catalogo_modelos`)."""
FORMATO_CATALOGO_PUBLICO = "napkin-troca-publica-1"
"""Valor de `formato` do catálogo da troca pública."""
CAMINHO_CATALOGO = RAIZ / "dados" / "motor" / "catalogo-troca.json"
"""Catálogo da troca, regravado a cada subida do servidor pelo `napkin serve`."""
CAMINHO_ESTADO = RAIZ / "dados" / "troca-modelo-estado.json"
"""Estado da troca: o servidor grava o pedido, o `napkin serve` grava as fases."""


def codigo_producao(modelo_id: str, modo: str, vagas: int, contexto: int) -> str:
    """Código de uma combinação no catálogo da troca.

    @param modelo_id Id do catálogo dos modelos. @param modo `normal` ou `fast`.
    @param vagas Vagas. @param contexto Tokens por vaga.
    @return str `<id>:<modo>:<vagas>x<contexto>`.
    """
    return f"{modelo_id}:{modo}:{vagas}x{contexto}"


def ler_codigo_producao(codigo: Any) -> tuple[str, str, int, int]:
    """Lê um código de `codigo_producao`.

    @param codigo Código gravado no arquivo de estado.
    @return tuple `(modelo_id, modo, vagas, contexto)`.
    @throws SystemExit Código fora da forma.
    """
    partes = str(codigo).split(":")
    perfil = partes[2].split("x") if len(partes) == 3 else []
    if len(perfil) != 2 or partes[1] not in ("normal", "fast") or not all(p.isdigit() for p in perfil):
        raise SystemExit(f"the switch state has an unknown target {codigo!r}")
    return partes[0], partes[1], int(perfil[0]), int(perfil[1])


def modelo_carregado() -> tuple[str, str] | None:
    """Modelo e modo do residente vivo.

    @return tuple `(modelo_id, modo)` ou None sem residente vivo.
    @throws SystemExit Registro sem `gdn_mxfp4_modo` (residente de outra versão).
    """
    from . import cli
    from . import residente as modulo_residente
    registro = cli.PASTA_DADOS_RESIDENTE / modulo_residente.NOME_REGISTRO
    if modulo_residente.residente_registrado_vivo(registro) is None:
        return None
    dados = json.loads(registro.read_text(encoding="utf-8"))
    estado = dados.get("estado") or {}
    if "gdn_mxfp4_modo" not in estado:
        raise SystemExit(f"the registry {registro} has no gdn_mxfp4_modo: restart the resident with this version")
    return dados["modelo"], ("normal" if estado["gdn_mxfp4_modo"] == 0 else "fast")


def _lembrar_pesos_do_residente(argumentos: argparse.Namespace) -> dict[str, str]:
    """Guarda a pasta de pesos do residente vivo nas opções do `napkin serve`.

    @param argumentos Opções do `napkin serve` (`pesos_servidos` é criado e atualizado aqui).
    @return dict[str, str] Id do modelo -> pasta que o residente carregou nesta sessão.
    @llmdoc Um residente subido com `--weights` (um ajuste de `napkin convert`, por exemplo) não usa `weights\\<id>`:
            sem isto, trocar de modo ou ir a outro modelo e voltar carregaria os pesos do catálogo sem avisar.
    """
    from . import cli
    from . import residente as modulo_residente
    lembrados = getattr(argumentos, "pesos_servidos", None) or {}
    registro = cli.PASTA_DADOS_RESIDENTE / modulo_residente.NOME_REGISTRO
    if modulo_residente.residente_registrado_vivo(registro) is not None:
        dados = json.loads(registro.read_text(encoding="utf-8"))
        pesos = (dados.get("contrato_carga") or {}).get("pesos")
        if pesos:
            lembrados[dados["modelo"]] = pesos
    argumentos.pesos_servidos = lembrados
    return lembrados


def escrever_catalogo(vagas_atuais: int, *, kv_cache: str | None = None, kv_pool: int | None = None,
                      usar_yarn: bool = False) -> Path:
    """Grava o catálogo da troca para o servidor que vai subir.

    @param vagas_atuais Vagas do servidor que vai subir: o perfil padrão de cada modelo é o de mesmas vagas com o maior
           contexto (sem ele, o de mais vagas que houver, com o maior contexto).
    @param kv_cache Formato do KV cache da sessão viva (`"bf16"`/`"fp8"` ou None = padrão de cada molde).
    @param kv_pool Capacidade do pool KV da sessão viva em tokens (`--kv-pool`), aplicada apenas ao modelo carregado.
    @param usar_yarn Verdadeiro quando `--yarn` está ativo na sessão viva, aplicado apenas ao modelo carregado.
    @return Path CAMINHO_CATALOGO.
    @throws SystemExit Sem residente vivo, ou registro sem a memória livre da GPU.
    @llmdoc Entra o modelo carregado e cada um com os pesos em `weights\\<id>`, com o molde e o motor instalado completo
            (`pacote.conferir_pacote`), nos modos `normal` e, com `fast_mode` no catálogo, `fast`. No modelo e modo
            carregados, cada combinação medida leva `cabe` pelo mesmo critério do `serve` (`pacote.escolher_combinacao`
            com a GPU livre do registro, a RAM livre agora e as flags ativas de KV/pool/YaRN) e, sem caber, o motivo;
            nos outros, `cabe` fica None (e `--kv-pool`/`--yarn` do modelo carregado não vazam para outros modelos): a
            memória deles só se sabe depois da carga, e a troca confere de novo (`configuracao_do_modelo`).
    """
    from . import cli, pacote
    from . import residente as modulo_residente
    carregado = modelo_carregado()
    if carregado is None:
        raise SystemExit("no resident is running: the switch catalog needs the loaded model")
    registro = json.loads((cli.PASTA_DADOS_RESIDENTE / modulo_residente.NOME_REGISTRO).read_text(encoding="utf-8"))
    livre_gpu = ((registro.get("estado") or {}).get("pronto") or {}).get("livre_GPU")
    if not isinstance(livre_gpu, int):
        raise SystemExit("the resident registry has no free GPU memory (estado.pronto.livre_GPU): restart the "
                         "resident with this version")
    livre_host = memoria_host_livre()
    producoes: dict[str, dict[str, Any]] = {}
    padroes: dict[str, str] = {}
    raiz_pesos = cli.pasta_pesos_raiz()
    for modelo in cli.carregar_catalogo():
        modelo_id = modelo["id"]
        if (not (raiz_pesos / modelo_id).is_dir() and modelo_id != carregado[0]) or not pacote.caminho_molde(modelo_id).is_file():
            continue
        molde = pacote.carregar_molde(modelo_id)
        pasta_pacote = cli.PASTA_KERNELS_PADRAO / modelo_id
        if pacote.conferir_pacote(molde, pasta_pacote):
            continue
        suportados = pacote.kv_caches_suportados(molde)
        kv_efetivo = kv_cache if (kv_cache is not None and kv_cache in suportados) else pacote.kv_cache_padrao(molde)
        eh_modelo_carregado = (modelo_id == carregado[0])
        pool_efetivo = kv_pool if eh_modelo_carregado else None
        yarn_efetivo = bool(usar_yarn) if eh_modelo_carregado else False
        for modo in ("normal", "fast") if modelo.get("fast_mode") is not None else ("normal",):
            oferecidas = []
            for vagas, contexto in pacote.combinacoes_medidas(molde, kv_cache=kv_efetivo,
                                                              kv_pool_tokens=pool_efetivo,
                                                              incluir_yarn=yarn_efetivo):
                cabe, motivo = None, None
                if carregado == (modelo_id, modo):
                    try:
                        pacote.escolher_combinacao(molde, vagas, contexto, livre_gpu, livre_host,
                                                   kv_cache=kv_efetivo, kv_pool_tokens=pool_efetivo,
                                                   incluir_yarn=yarn_efetivo)
                        cabe = True
                    except SystemExit as erro:
                        cabe, motivo = False, str(erro)
                codigo = codigo_producao(modelo_id, modo, vagas, contexto)
                producoes[codigo] = {"familia": modelo_id, "modo": modo, "vagas": vagas, "contexto": contexto,
                                     "motor_dll": str(pasta_pacote / pacote.NOME_DLL_MOTOR), "cabe": cabe,
                                     "motivo": motivo}
                if cabe is not False:
                    oferecidas.append((vagas, contexto, codigo))
            if oferecidas:
                mesmas = [o for o in oferecidas if o[0] == vagas_atuais]
                padroes[f"{modelo_id}:{modo}"] = max(mesmas or oferecidas, key=lambda o: (o[1], o[0]))[2]
    pacote.gravar_json(CAMINHO_CATALOGO, {"formato": FORMATO_CATALOGO_PUBLICO, "producoes": producoes,
                                          "padroes": padroes})
    return CAMINHO_CATALOGO


def _gravar_fase(estado: dict[str, Any] | None, fase: str, **campos: Any) -> None:
    """Grava uma fase da troca no arquivo de estado, que o modal do `/chat` acompanha.

    @param estado Registro da troca lido do arquivo (alterado aqui), ou None na volta à origem (nada é gravado).
    @param fase Fase (`preparando`, `pausando_atual`, `instalando_destino`, `subindo_destino`, `erro`).
    @param campos Outros campos a regravar (`em_andamento`, `erro`).
    @return None
    @llmdoc `atualizado_em` renova a cada fase: a expiração do servidor (600 s) conta da última.
    """
    if estado is None:
        return
    from . import pacote
    estado.update(campos, fase=fase, atualizado_em=datetime.now(timezone.utc).isoformat())
    pacote.gravar_json(CAMINHO_ESTADO, estado)


def _carregar(estado: dict[str, Any] | None, modelo_id: str, modo: str, vagas: int | None, contexto: int | None,
              argumentos: argparse.Namespace) -> None:
    """Põe no ar o modelo, o modo e o perfil pedidos e atualiza as opções do `napkin serve`.

    @param estado Registro da troca (as fases são gravadas nele) ou None na volta à origem.
    @param modelo_id Id do catálogo dos modelos. @param modo `normal` ou `fast`.
    @param vagas Vagas (None = as do molde). @param contexto Tokens por vaga (None = o maior que cabe).
    @param argumentos Opções do `napkin serve`: `modelo_servido`, `motor_configuracao`, `vagas` e `contexto` saem
           atualizados; `kv_cache`, `no_memory_check` e `no_npu` são mantidos (quando o modelo destino não aceita o
           `kv_cache` da sessão, aplica `kv_cache_padrao` do molde destino sem alterar `argumentos.kv_cache`).
    @return None
    @throws SystemExit Falha ao parar ou subir o residente, ou combinação que não cabe (`configuracao_do_modelo`).
    @llmdoc O residente só é parado e subido quando o modelo ou o modo mudam; a troca de perfil do mesmo modelo só
            monta a configuração nova.
    """
    from . import cli, pacote
    from . import residente as modulo_residente
    if modelo_carregado() != (modelo_id, modo):
        pesos = _lembrar_pesos_do_residente(argumentos).get(modelo_id)
        _gravar_fase(estado, "pausando_atual")
        if modulo_residente.parar_residente(cli.PASTA_DADOS_RESIDENTE) != 0:
            raise SystemExit("the resident did not stop")
        _gravar_fase(estado, "instalando_destino")
        opcoes = ["resident", "--model", modelo_id] + (["--fast"] if modo == "fast" else [])
        if pesos and Path(pesos) != cli.pasta_pesos_raiz() / modelo_id:
            opcoes += ["--weights", pesos]
        codigo = cli.resident(cli.montar_argumentos().parse_args(opcoes))
        if codigo != 0:
            raise SystemExit(f"the resident of {modelo_id} did not start (code {codigo})")
    _gravar_fase(estado, "subindo_destino")
    molde_destino = pacote.carregar_molde(modelo_id)
    suportados = pacote.kv_caches_suportados(molde_destino)
    padrao_destino = pacote.kv_cache_padrao(molde_destino)
    if argumentos.kv_cache is not None and argumentos.kv_cache not in suportados:
        aviso_kv = (f"napkin: notice: {modelo_id} only supports {', '.join(suportados)} KV cache; "
                    f"using {padrao_destino} instead of {argumentos.kv_cache} for this model.")
        print(aviso_kv, file=sys.stderr, flush=True)
        _gravar_fase(estado, "subindo_destino", kv_cache_adaptado=padrao_destino)
        kv_destino = padrao_destino
    else:
        kv_destino = argumentos.kv_cache if argumentos.kv_cache is not None else padrao_destino
    mesmo_modelo = (modelo_id == getattr(argumentos, "modelo_servido", None))
    kv_pool_atual = getattr(argumentos, "kv_pool", None)
    yarn_atual = bool(getattr(argumentos, "yarn", False))
    if mesmo_modelo:
        kv_pool_destino = kv_pool_atual
        yarn_destino = yarn_atual
    else:
        kv_pool_destino = None
        yarn_destino = False
        if kv_pool_atual is not None or yarn_atual:
            descartadas = []
            if kv_pool_atual is not None:
                descartadas.append(f"--kv-pool {kv_pool_atual}")
            if yarn_atual:
                descartadas.append("--yarn")
            print(f"napkin: notice: dropping {', '.join(descartadas)} when switching to {modelo_id} "
                  "(model-specific options are not carried across different models).",
                  file=sys.stderr, flush=True)
    configuracao, vagas_servidas = cli.configuracao_do_modelo(
        modelo_id, vagas, contexto, not argumentos.no_memory_check, kv_cache=kv_destino,
        no_npu=bool(getattr(argumentos, "no_npu", False)),
        kv_pool=kv_pool_destino,
        usar_yarn=yarn_destino)
    argumentos.modelo_servido = modelo_id
    argumentos.motor_configuracao = configuracao
    argumentos.vagas = vagas_servidas
    argumentos.contexto = contexto
    argumentos.kv_pool = kv_pool_destino
    argumentos.yarn = yarn_destino


def _modo_origem_config(configuracao: Path) -> str:
    """Recupera o modo (`normal` ou `fast`) da configuração atual quando o residente morreu antes da troca.

    @param configuracao Configuração do servidor que acabou de sair (`pacote.montar_configuracao`).
    @return str `"fast"` ou `"normal"`.
    @throws SystemExit Configuração ou manifesto ausente, ilegível ou sem `gdn_mxfp4=`.
    @llmdoc Lê `gdn_mxfp4=` do manifesto referenciado (`0` é normal). Todo molde tem essa opção.
    """
    from .residente import opcoes_argv
    try:
        manifesto = json.loads(configuracao.read_text(encoding="utf-8"))["manifesto_referencia"]
        argv = json.loads(Path(manifesto).read_text(encoding="utf-8"))["argumentos_HOST"]
        gdn = opcoes_argv(argv)["gdn_mxfp4"]
    except (OSError, ValueError, KeyError) as erro:
        raise SystemExit(f"cannot tell the mode of the model being replaced from {configuracao}: "
                         f"{type(erro).__name__}: {erro}") from None
    return "normal" if gdn == "0" else "fast"


def executar_troca(argumentos: argparse.Namespace) -> None:
    """Faz a troca pedida pelo `/chat` depois que o servidor saiu com CODIGO_SAIDA_TROCA.

    @param argumentos Opções do `napkin serve`, atualizadas para subir o servidor de novo (destino, ou a origem
           quando a troca falha).
    @return None
    @throws SystemExit Arquivo de estado sem troca em andamento; residente morto e modo de origem ilegível; troca e volta
            à origem que falham as duas.
    @llmdoc A troca que falha grava `fase="erro"` com o motivo e sem `em_andamento` (o modal mostra o erro quando o
            servidor volta) e põe de volta o modelo, o modo e o perfil de origem; só a volta que também falha encerra o
            `napkin serve`. O servidor de destino dá a troca por concluída quando o motor vivo é o destino
            (`ControladorTrocaModelo.estado_troca`).
    """
    if not CAMINHO_ESTADO.is_file():
        raise SystemExit(f"the server stopped for a model switch, but {CAMINHO_ESTADO} does not exist")
    estado = json.loads(CAMINHO_ESTADO.read_text(encoding="utf-8"))
    if not isinstance(estado, dict) or not estado.get("em_andamento"):
        raise SystemExit(f"the server stopped for a model switch, but {CAMINHO_ESTADO} has none in progress")
    modelo_id, modo, vagas, contexto = ler_codigo_producao(estado.get("producao"))
    carregado = modelo_carregado()
    modo_origem = carregado[1] if carregado else _modo_origem_config(argumentos.motor_configuracao)
    origem = (argumentos.modelo_servido, modo_origem, argumentos.vagas, argumentos.contexto)
    print(f"Switching to {modelo_id} ({modo} mode, {vagas} slot{'s' if vagas > 1 else ''} of {contexto:,} tokens), "
          "requested from the chat ...", flush=True)
    try:
        _gravar_fase(estado, "preparando")
        _carregar(estado, modelo_id, modo, vagas, contexto, argumentos)
    except (SystemExit, Exception) as erro:
        motivo = str(erro) or type(erro).__name__
        _gravar_fase(estado, "erro", em_andamento=False, erro=motivo)
        print(f"The switch failed: {motivo}\nGoing back to {origem[0]} ({origem[1]} mode) ...", flush=True)
        _carregar(None, origem[0], origem[1], origem[2], origem[3], argumentos)
