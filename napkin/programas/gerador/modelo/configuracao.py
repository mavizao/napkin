"""Dimensões confirmadas no checkpoint fixado; reduções declaradas."""
from dataclasses import dataclass, replace
import json
from pathlib import Path


@dataclass(frozen=True)
class Configuracao:
    hidden: int = 2560
    hc: int = 4
    lowrank: int = 320
    cabeças_q: int = 24
    cabeças_kv: int = 2
    dim_qsa: int = 256
    cabeças_k_gdn: int = 16
    cabeças_v_gdn: int = 48
    dim_k_gdn: int = 128
    dim_v_gdn: int = 128
    conv_gdn: int = 4
    experts: int = 512
    topk: int = 10
    intermediate: int = 640
    cabeças_indice: int = 4
    dim_indice: int = 128
    compressao: int = 4
    budget: int = 2048
    rotary: int = 64
    theta: float = 10000000.0
    vocab: int = 248320
    eos: int = 248044
    ngram: int = 3
    heads_ngram: int = 8
    ple_embed: int = 2560
    conv_ple: int = 4
    base_ple: int = 127
    pagina: int = 16
    eps: float = 1e-6
    seed: int = 395
    # Índices do checkpoint: primeira GDN, GDN com PLE, primeira QSA.
    camadas: tuple[int, ...] = (0, 1, 3)

    @staticmethod
    def tipo_camada(indice):
        """Padrão textual fixado: QSA a cada quarta camada e draft QSA48."""
        if type(indice) is not int or not 0 <= indice <= 48:
            raise ValueError("Índice de camada deve estar em 0–48")
        return "qsa" if indice == 48 or (indice+1) % 4 == 0 else "gdn"

    @classmethod
    def checkpoint_completo(cls):
        """Perfil opt-in das 48 camadas; mantém checkpoint() reduzido intacto."""
        caminho = Path(__file__).resolve().parents[1] / "referencias/checkpoint/config.json"
        c = json.loads(caminho.read_text(encoding="utf-8"))["text_config"]
        esperado = ["full_attention" if cls.tipo_camada(i) == "qsa" else "linear_attention"
                    for i in range(48)]
        if (c["num_hidden_layers"] != 48 or c["full_attention_interval"] != 4 or
                c["layer_types"] != esperado or c["ple_layer_ids"] != [2] or
                c["mtp_num_hidden_layers"] != 1 or c["mtp"]["layer_types"] != ["full_attention"]):
            raise ValueError("Snapshot difere do contrato textual48/PLE2/MTPQSA48")
        return replace(cls.checkpoint(), camadas=tuple(range(48)))

    @classmethod
    def pequena_completa(cls):
        """Mesmas 48 camadas, dimensões pequenas para provas CPU finitas."""
        return replace(cls.pequena(), camadas=cls.checkpoint_completo().camadas)

    @classmethod
    def checkpoint(cls):
        caminho = Path(__file__).resolve().parents[1] / "referencias/checkpoint/config.json"
        c = json.loads(caminho.read_text(encoding="utf-8"))["text_config"]
        correspondencias = {"hidden": "hidden_size", "hc": "hc_count", "lowrank": "hc_lowrank",
            "cabeças_q": "num_attention_heads", "cabeças_kv": "num_key_value_heads", "dim_qsa": "head_dim",
            "cabeças_k_gdn": "linear_num_key_heads", "cabeças_v_gdn": "linear_num_value_heads",
            "dim_k_gdn": "linear_key_head_dim", "dim_v_gdn": "linear_value_head_dim", "conv_gdn": "linear_conv_kernel_dim",
            "experts": "num_experts", "topk": "num_experts_per_tok", "intermediate": "moe_intermediate_size",
            "cabeças_indice": "indexer_n_heads", "dim_indice": "indexer_head_dim", "compressao": "indexer_compress_ratio",
            "budget": "indexer_budget", "vocab": "vocab_size", "eos": "eos_token_id", "ngram": "ngram_size",
            "heads_ngram": "heads_per_ngram", "ple_embed": "ple_embed_dim", "conv_ple": "ple_conv_kernel_size", "eps": "rms_norm_eps"}
        atual = cls(**{destino: c[origem] for destino, origem in correspondencias.items()})
        assert c["ple_layer_ids"] == [2]
        assert c["shared_expert_intermediate_size"] == atual.intermediate
        assert [c["layer_types"][i] for i in atual.camadas] == ["linear_attention", "linear_attention", "full_attention"]
        assert c["indexer_kv_heads"] == 1
        return replace(atual, rotary=int(c["head_dim"] * c["partial_rotary_factor"]),
                       theta=c["rope_parameters"]["rope_theta"])

    @classmethod
    def pequena(cls):
        """Perfil só para testes rápidos; não representa as dimensões reais."""
        return cls(hidden=32, lowrank=8, cabeças_q=4, cabeças_kv=2, dim_qsa=8,
            cabeças_k_gdn=2, cabeças_v_gdn=4, dim_k_gdn=8, dim_v_gdn=8,
            experts=16, topk=3, intermediate=16, cabeças_indice=2, dim_indice=8,
            budget=8, rotary=4, vocab=128, eos=127, heads_ngram=2, ple_embed=32,
            base_ple=17, pagina=8)
