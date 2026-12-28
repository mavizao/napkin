"""Conversão de um ajuste do Qwen4-35B-A3B (`napkin convert`), com um modelo minúsculo e sem rede.

@package tests
"""

from __future__ import annotations

import argparse
import json
import struct
from pathlib import Path

import numpy as np
import pytest

from napkin import cli, pacote
from napkin.converters import conversor_ajuste_qwen4 as ajuste_qwen4
from napkin.converters import conversor_qwen4, quantizacao_mx
from napkin.converters.recibo_qwen4 import ler_ajuste, registrar_ajuste

OCULTO, FFN, EXPERTS, CAMADAS = 64, 32, 3, 2
TEXTO = "model.language_model."
CONFIG = {
    "model_type": "qwen4_moe",
    "text_config": {"hidden_size": OCULTO, "num_hidden_layers": CAMADAS, "split_ngram_parts": 2,
                    "layer_types": ["linear_attention", "full_attention"], "partial_rotary_factor": 0.25,
                    "rope_parameters": {"rope_theta": 10000000, "rope_type": "default"}},
}


class FonteLocal:
    """Repositório em memória com o contrato de leitura de `Fonte`."""

    ler_em_blocos = conversor_qwen4.Fonte.ler_em_blocos

    def __init__(self, repositorio: str, arquivos: dict[str, bytes]) -> None:
        """Guarda os arquivos."""
        self.repositorio, self.revisao, self.raiz = repositorio, "a" * 40, f"local/{repositorio}"
        self.arquivos, self.conexoes, self.bytes_lidos = arquivos, 2, 0

    def ler(self, relativo, inicio, tamanho, *, cancelar=None):
        """Lê uma faixa exata."""
        dados = self.arquivos[relativo][inicio:inicio + tamanho]
        assert len(dados) == tamanho
        self.bytes_lidos += tamanho
        return dados

    def ler_arquivo(self, relativo):
        """Lê um arquivo inteiro."""
        return self.arquivos[relativo]

    def listar(self):
        """Lista os arquivos."""
        return sorted(self.arquivos)


def tensores_modelo(semente: int) -> dict[str, np.ndarray]:
    """Tensores BF16 (bits `uint16`) de um modelo minúsculo com os nomes da Qwen."""
    sorteio = np.random.default_rng(semente)

    def bf16(*forma):
        return quantizacao_mx.f32_para_bf16_u16((sorteio.standard_normal(forma) * 0.02).astype(np.float32))

    t = {f"{TEXTO}embed_tokens.weight": bf16(8, OCULTO), "lm_head.weight": bf16(8, OCULTO)}
    for prefixo in [f"{TEXTO}layers.{c}.mlp." for c in range(CAMADAS)] + ["mtp.layers.0.mlp."]:
        t[prefixo + "experts.gate_up_proj"] = bf16(EXPERTS, 2 * FFN, OCULTO)
        t[prefixo + "experts.down_proj"] = bf16(EXPERTS, OCULTO, FFN)
        t[prefixo + "shared_expert.gate_proj.weight"] = bf16(FFN, OCULTO)
        t[prefixo + "shared_expert.up_proj.weight"] = bf16(FFN, OCULTO)
        t[prefixo + "shared_expert.down_proj.weight"] = bf16(OCULTO, FFN)
    for parte in range(2):
        t[f"{TEXTO}layers.1.ple.ple_embedding.ngram_embedding.shard_{parte}.weight"] = bf16(5, 16)
    t["model.visual.pos_embed.weight"] = bf16(4, 8)
    return t


def repositorio(nome: str, tensores: dict[str, np.ndarray], shards: int, config: dict = CONFIG, **outros) -> FonteLocal:
    """Monta um repositório com os tensores repartidos em `shards` arquivos."""
    arquivos: dict[str, bytes] = {}
    mapa = {}
    nomes = list(tensores)
    for i in range(shards):
        cabecalho, dados = {}, b""
        for n in nomes[i::shards]:
            bruto = tensores[n].tobytes()
            cabecalho[n] = {"dtype": "BF16", "shape": list(tensores[n].shape),
                            "data_offsets": [len(dados), len(dados) + len(bruto)]}
            dados += bruto
            mapa[n] = f"model-{i + 1}.safetensors"
        texto = json.dumps(cabecalho).encode()
        arquivos[f"model-{i + 1}.safetensors"] = struct.pack("<Q", len(texto)) + texto + dados
    arquivos["config.json"] = json.dumps(config).encode()
    arquivos["model.safetensors.index.json"] = json.dumps({"metadata": {}, "weight_map": mapa}).encode()
    arquivos["generation_config.json"] = b'{"eos_token_id": [7]}'
    arquivos["tokenizer-compat/tokenizer.json"] = json.dumps({"de": nome}).encode()
    arquivos["tokenizer-compat/tokenizer_config.json"] = b"{}"
    arquivos["tokenizer-compat/chat_template.jinja"] = f"template {nome}".encode()
    arquivos.update(outros.get("arquivos", {}))
    return FonteLocal(nome, arquivos)


@pytest.fixture(autouse=True)
def tres_shards(monkeypatch):
    """O modelo minúsculo tem três arquivos no lugar dos 33."""
    monkeypatch.setattr(ajuste_qwen4, "SHARDS_MOTOR", 3)


def juntar(ajuste: FonteLocal) -> ajuste_qwen4.FonteComBase:
    """Junta o ajuste a um modelo base de três shards."""
    return ajuste_qwen4.FonteComBase(ajuste, repositorio("Qwen/base", tensores_modelo(1), 3))


def converter(fonte: ajuste_qwen4.FonteComBase, pasta: Path) -> dict[str, tuple[str, list[int], bytes]]:
    """Converte e lê de volta todos os tensores gravados."""
    plano, do_base, _ = ajuste_qwen4.planejar_ajuste(fonte)
    ajuste_qwen4.converter_ajuste(fonte, plano, do_base, pasta, piso_livre=0, bloco=5000)
    lidos = {}
    for arquivo in pasta.glob("*.safetensors"):
        dados = arquivo.read_bytes()
        tamanho = struct.unpack("<Q", dados[:8])[0]
        cabecalho = json.loads(dados[8:8 + tamanho])
        cabecalho.pop("__metadata__", None)
        for nome, d in cabecalho.items():
            a, b = d["data_offsets"]
            lidos[nome] = (d["dtype"], d["shape"], dados[8 + tamanho + a:8 + tamanho + b])
    indice = json.loads((pasta / "model.safetensors.index.json").read_text(encoding="utf-8"))
    assert set(indice["weight_map"]) == set(lidos)
    return lidos


@pytest.mark.parametrize("shards", [1, 3, 5])
def test_converte_pesos_do_ajuste(tmp_path, shards):
    """Qualquer repartição do ajuste dá os arquivos do base, com os valores do ajuste."""
    tensores = tensores_modelo(2)
    lidos = converter(juntar(repositorio("dono/ajuste", tensores, shards)), tmp_path)
    assert sorted(a.name for a in tmp_path.glob("*.safetensors")) == [f"model-{i}.safetensors" for i in (1, 2, 3)]
    assert not any(n.startswith("model.visual.") or n.endswith(("gate_up_proj", "experts.down_proj")) for n in lidos)
    for camada in range(CAMADAS):
        base = f"{TEXTO}layers.{camada}.mlp."
        for expert in range(EXPERTS):
            gate_up = tensores[base + "experts.gate_up_proj"][expert]
            for nome, matriz in (("gate", gate_up[:FFN]), ("up", gate_up[FFN:]),
                                 ("down", tensores[base + "experts.down_proj"][expert])):
                peso, escala = quantizacao_mx.quantizar_mxfp4_bf16(matriz)
                chave = f"{base}experts.{expert}.{nome}_proj.weight"
                assert lidos[chave] == ("U8", list(peso.shape), peso.tobytes())
                assert lidos[chave + "_scale"] == ("U8", list(escala.shape), escala.tobytes())
        peso, _ = quantizacao_mx.quantizar_mxfp4_bf16(tensores[base + "shared_expert.up_proj.weight"])
        assert lidos[base + "shared_expert.up_proj.weight"][2] == peso.tobytes()
    up = tensores["mtp.layers.0.mlp.experts.gate_up_proj"][1][FFN:]
    assert lidos["mtp.layers.0.mlp.experts.1.up_proj.weight"] == ("BF16", [FFN, OCULTO], up.tobytes())
    assert lidos["lm_head.weight"][2] == tensores["lm_head.weight"].tobytes()
    assert lidos[conversor_qwen4.NOME_ESCALA_NGRAM][:2] == ("BF16", [1])
    assert ler_ajuste(tmp_path)["repositorio"] == "dono/ajuste"
    assert ler_ajuste(tmp_path)["partes_do_base"] == []


def test_mtp_ausente_vem_do_base(tmp_path):
    """Sem nenhum tensor do MTP, ele vem do modelo base; o resto continua do ajuste."""
    tensores = {n: t for n, t in tensores_modelo(2).items() if not n.startswith("mtp.")}
    lidos = converter(juntar(repositorio("dono/ajuste", tensores, 2)), tmp_path)
    gate = tensores_modelo(1)["mtp.layers.0.mlp.experts.gate_up_proj"][2][:FFN]
    assert lidos["mtp.layers.0.mlp.experts.2.gate_proj.weight"][2] == gate.tobytes()
    assert lidos["lm_head.weight"][2] == tensores["lm_head.weight"].tobytes()
    assert ler_ajuste(tmp_path)["partes_do_base"] == ["MTP weights"]


def test_retoma_sem_baixar_de_novo(tmp_path):
    """A segunda execução na mesma pasta só lê cabeçalhos."""
    fonte = juntar(repositorio("dono/ajuste", tensores_modelo(2), 2))
    converter(fonte, tmp_path)
    antes = {a.name: a.read_bytes() for a in tmp_path.glob("*.safetensors")}
    plano, do_base, _ = ajuste_qwen4.planejar_ajuste(fonte)
    lidos = fonte.bytes_lidos
    ajuste_qwen4.converter_ajuste(fonte, plano, do_base, tmp_path, piso_livre=0)
    assert fonte.bytes_lidos == lidos
    assert antes == {a.name: a.read_bytes() for a in tmp_path.glob("*.safetensors")}


def com_texto(**mudancas) -> dict:
    """CONFIG com outras chaves no `text_config`."""
    return {**CONFIG, "text_config": {**CONFIG["text_config"], **mudancas}}


def test_aceita_config_do_transformers_novo():
    """Nomes novos, chaves a mais e chaves que mudaram de lugar não impedem a conversão."""
    config = com_texto(layer_types=["linear_attention", "indexed_attention"], number_of_conv_states=3)
    del config["text_config"]["partial_rotary_factor"]
    plano, _, _ = ajuste_qwen4.planejar_ajuste(juntar(repositorio("a/b", tensores_modelo(2), 2, config)))
    assert plano.config["text_config"] == CONFIG["text_config"]
    assert plano.config["quantization_config"]["quant_method"] == "quark"


@pytest.mark.parametrize("config, trecho", [
    ({**CONFIG, "model_type": "llama"}, "only fine-tunes of Qwen4-35B-A3B"),
    ({**CONFIG, "quantization_config": {"quant_method": "gptq"}}, "already quantized"),
    (com_texto(num_hidden_layers=3), "num_hidden_layers"),
    (com_texto(rope_parameters={"rope_theta": 5}), "rope_parameters"),
])
def test_recusa_config_diferente(config, trecho):
    """Outra rede é recusada antes de ler os pesos."""
    with pytest.raises(ValueError, match=trecho):
        ajuste_qwen4.planejar_ajuste(juntar(repositorio("a/b", tensores_modelo(2), 2, config)))


def test_recusa_tensores_diferentes():
    """Tensor a mais, a menos, de outra forma, ou MTP pela metade."""
    def planejar(mudar):
        tensores = tensores_modelo(2)
        mudar(tensores)
        ajuste_qwen4.planejar_ajuste(juntar(repositorio("a/b", tensores, 2)))

    with pytest.raises(ValueError, match="not part of"):
        planejar(lambda t: t.update({"lora.A": t["lm_head.weight"]}))
    with pytest.raises(ValueError, match="missing"):
        planejar(lambda t: t.pop("lm_head.weight"))
    with pytest.raises(ValueError, match="missing"):
        planejar(lambda t: t.pop("mtp.layers.0.mlp.experts.down_proj"))
    with pytest.raises(ValueError, match="expected BF16"):
        planejar(lambda t: t.update({"lm_head.weight": t["lm_head.weight"][:4]}))


def test_recusa_repositorio_sem_safetensors():
    """Um repositório só com GGUF diz o que falta."""
    fonte = juntar(repositorio("a/b", tensores_modelo(2), 1))
    del fonte.ajuste.arquivos["model.safetensors.index.json"]
    with pytest.raises(ValueError, match="GGUF"):
        ajuste_qwen4.planejar_ajuste(fonte)


def test_arquivo_fora_do_indice_e_informado():
    """Um safetensors que o índice não lista não entra nos pesos, e aparece no retorno."""
    fonte = juntar(repositorio("a/b", tensores_modelo(2), 2, arquivos={"edit.safetensors": b"x"}))
    assert ajuste_qwen4.planejar_ajuste(fonte)[2] == ["edit.safetensors"]


def gravar_pequenos(fonte: ajuste_qwen4.FonteComBase, pasta: Path) -> tuple[dict, dict, dict]:
    """Grava os arquivos pequenos e devolve tokenizador, configuração dele e geração."""
    plano, _, _ = ajuste_qwen4.planejar_ajuste(fonte)
    ajuste_qwen4.copiar_pequenos_ajuste(fonte, plano, pasta)
    return tuple(json.loads((pasta / n).read_text(encoding="utf-8"))
                 for n in ("tokenizer.json", "tokenizer_config.json", "generation_config.json"))


def test_tokenizador(tmp_path):
    """Raiz do ajuste, depois `tokenizer-compat/` do ajuste, depois o modelo base."""
    raiz = {"tokenizer.json": b'{"de": "raiz"}', "tokenizer_config.json": b"{}", "chat_template.jinja": b"da raiz"}
    fonte = juntar(repositorio("dono/ajuste", tensores_modelo(2), 1, arquivos=raiz))
    tokenizador, configuracao, geracao = gravar_pequenos(fonte, tmp_path)
    assert (tokenizador["de"], configuracao["chat_template"], geracao) == ("raiz", "da raiz", {"eos_token_id": [7]})
    for nome in raiz:
        del fonte.ajuste.arquivos[nome]
    tokenizador, configuracao, _ = gravar_pequenos(fonte, tmp_path)
    assert (tokenizador["de"], configuracao["chat_template"]) == ("dono/ajuste", "template dono/ajuste")
    for nome in [n for n in fonte.ajuste.arquivos if n.startswith("tokenizer-compat/")]:
        del fonte.ajuste.arquivos[nome]
    fonte.ajuste.arquivos["generation_config.json"] = b"{}"
    tokenizador, configuracao, geracao = gravar_pequenos(fonte, tmp_path)
    assert (tokenizador["de"], configuracao["chat_template"], geracao) == ("Qwen/base", "template Qwen/base",
                                                                           {"eos_token_id": [7]})


def test_torre_de_visao_do_ajuste_vence_a_do_pacote(tmp_path, monkeypatch):
    """Só a pasta de um ajuste usa a própria torre; a do catálogo continua com a do pacote."""
    monkeypatch.setattr(pacote, "validar_shard_visao", lambda caminho, formato="qwen": (caminho.is_file(), ""))
    molde = {"visao": "vision\\torre_visao.safetensors", "artefatos": []}
    for pasta in ("kernels", "pesos"):
        (tmp_path / pasta / "vision").mkdir(parents=True)
        (tmp_path / pasta / "vision" / "torre_visao.safetensors").touch()
    kernels, pesos = tmp_path / "kernels", tmp_path / "pesos"
    assert pacote.resolver_shard_visao(molde, kernels, pesos)[0].is_relative_to(kernels)
    registrar_ajuste(pesos, repositorio="a/b", revisao="c", base="d/e", revisao_base="f", partes_do_base=[])
    assert pacote.resolver_shard_visao(molde, kernels, pesos)[0].is_relative_to(pesos)


def test_nome_do_repositorio():
    """Aceita o nome e o endereço da página; recusa caminhos."""
    assert cli.repositorio_huggingface("dono/modelo-1.0") == "dono/modelo-1.0"
    assert cli.repositorio_huggingface("https://huggingface.co/dono/modelo/") == "dono/modelo"
    for ruim in ("modelo", "../modelo", "a/b/c", "a/b?x=1", ""):
        with pytest.raises(argparse.ArgumentTypeError):
            cli.repositorio_huggingface(ruim)


def test_troca_mantem_os_pesos_do_residente(tmp_path, monkeypatch):
    """Trocar de modo com um ajuste carregado recarrega o ajuste, e não os pesos do catálogo."""
    from napkin import residente, troca
    monkeypatch.setattr(cli, "PASTA_DADOS_RESIDENTE", tmp_path)
    monkeypatch.setattr(cli, "pasta_pesos_raiz", lambda: tmp_path / "weights")
    (tmp_path / residente.NOME_REGISTRO).write_text(json.dumps(
        {"modelo": "qwen4-35b-a3b", "contrato_carga": {"pesos": "/pesos/ajuste"}, "estado": {"gdn_mxfp4_modo": 0}}))
    monkeypatch.setattr(residente, "residente_registrado_vivo", lambda registro: 1)
    monkeypatch.setattr(residente, "parar_residente", lambda pasta: 0)
    pedidos = []

    def resident(argumentos):
        pedidos.append((argumentos.model, argumentos.fast, argumentos.weights))
        return 0

    monkeypatch.setattr(cli, "resident", resident)
    monkeypatch.setattr(cli, "configuracao_do_modelo", lambda *a, **k: (tmp_path / "c.json", 1))
    opcoes = argparse.Namespace(kv_cache=None, no_memory_check=False, modelo_servido="qwen4-35b-a3b")
    troca._carregar(None, "qwen4-35b-a3b", "fast", 1, None, opcoes)
    assert pedidos == [("qwen4-35b-a3b", True, "/pesos/ajuste")]


def test_comando_completo(tmp_path, monkeypatch, capsys):
    """`napkin convert` converte, aceita a própria saída em `conferir_pesos` e não repete uma conversão pronta."""
    from napkin import release
    fonte = juntar(repositorio("dono/ajuste", tensores_modelo(2), 2))
    fontes = {"dono/ajuste": fonte.ajuste, "Qwen/Qwen4-35B-A3B": fonte.base}
    monkeypatch.setattr(conversor_qwen4, "Fonte", lambda nome, revisao: fontes[nome])
    monkeypatch.setattr(ajuste_qwen4, "resolver_revisao", lambda nome, revisao: "a" * 40)
    monkeypatch.setattr(cli, "pasta_pesos_raiz", lambda: tmp_path)
    monkeypatch.setattr(cli, "_preparar_rocm", lambda modelos: None)
    monkeypatch.setattr(pacote, "validar_shard_visao", lambda caminho, formato="qwen": (True, ""))
    pacotes = []
    monkeypatch.setattr(release, "garantir_pacote", lambda *a: pacotes.append(a[2]))
    real, chamadas = ajuste_qwen4.converter_ajuste, []

    def sem_visao(*args, pasta_visao):
        chamadas.append(pasta_visao)
        return real(*args, piso_livre=0)

    monkeypatch.setattr(ajuste_qwen4, "converter_ajuste", sem_visao)
    destino = tmp_path / "dono--ajuste"
    argumentos = ["convert", "dono/ajuste"]
    assert cli.convert(cli.montar_argumentos().parse_args([*argumentos, "--check-only"])) == 0
    assert not destino.exists()
    for _ in range(2):
        assert cli.convert(cli.montar_argumentos().parse_args([*argumentos, "--yes"])) == 0
    assert chamadas == [destino / "vision"]
    assert pacotes == [tmp_path / "qwen4-35b-a3b"] * 2
    assert cli.conferir_pesos(destino, "")["id"] == "qwen4-35b-a3b"
    assert "Already converted." in capsys.readouterr().out
    with pytest.raises(SystemExit, match="choose another one"):
        cli.convert(cli.montar_argumentos().parse_args([*argumentos, "--output", str(tmp_path / "qwen4-35b-a3b")]))
