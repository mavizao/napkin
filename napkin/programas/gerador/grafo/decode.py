"""Decompõe o decode validado em tarefas; não executa equações nem gera pesos.

As formas e nomes seguem modelo/referencia.py. Cada grafo especializa um passo
com comprimentos iguais antes do token. Experts e seleção QSA continuam dados
dinâmicos, resolvidos no dispositivo. MTP comporá estes contratos na fase C.
"""
from dataclasses import asdict, replace
from math import ceil
import struct

from modelo.configuracao import Configuracao
from .descritores import Construtor, Grafo, Opcode as O, ler, gravar, atualizar
from .abi import CORPO_NORMA_HC_BF16_TREE


def acessos_norma(x, peso, y, *, linha, grupos, compartilhada=False):
    """Emite os três spans da norma; ids pertencem ao construtor do caller."""
    if (type(grupos) is not int or grupos < 1 or len(x.forma) < 2
            or x.forma != y.forma or x.elementos % (x.forma[0] * grupos)):
        raise ValueError("Forma/grupos divergentes na emissão de norma")
    n = x.elementos // (x.forma[0] * grupos)
    if (type(linha) is not int or not 0 <= linha < x.forma[0] * grupos
            or peso.elementos != (n if compartilhada else grupos * n)
            or len({x.id, peso.id, y.id}) != 3):
        raise ValueError("Linha/peso/buffers divergentes na emissão de norma")
    base = linha * n
    return (ler(x, base, n), ler(peso, 0 if compartilhada else (linha % grupos) * n, n),
            gravar(y, base, n))


def produtores_norma(construtor, x):
    """Ordena a norma composta depois de todos os escritores do input lógico."""
    return tuple(sorted({tarefa for tarefa, _ in
                         construtor.escritas[x.id].sobrepostos(0, x.elementos)}))


class Decode:
    """Proprietário da decomposição; matemática permanece no pacote modelo."""
    def __init__(self, config, lote, contexto, ladrilho, cabeças_por_parcial, capacidade_qsa=None):
        if capacidade_qsa is not None and (type(capacidade_qsa) is not int or capacidade_qsa < contexto+1):
            raise ValueError("Capacidade QSA deve ser inteira e cobrir contexto+1")
        self.c, self.b, self.contexto = config, lote, contexto
        self.capacidade_qsa = capacidade_qsa
        self.ladrilho, self.cabeças_por_parcial = ladrilho, cabeças_por_parcial
        self.g = Construtor()
        self.tokens = self.buffer("tokens", (lote,), "i64", "entrada")
        self.comprimentos = self.buffer("comprimentos", (lote,), "i64", "estado")
        self.ngram = self.buffer("ngram", (lote, config.ngram-1), "i64", "estado")

    def buffer(self, nome, forma, dtype="f32", categoria="temporario", resolucao="direta", origem=""):
        return self.g.buffer(nome, forma, dtype, categoria, resolucao, origem)

    def peso(self, nome, forma, fp8=False, resolucao="direta", origem=None):
        return self.buffer(nome, forma, "fp8" if fp8 else "bf16", "peso", resolucao, nome if origem is None else origem)

    def tarefa(self, nome, op, acessos, flops=0, **kw):
        return self.g.tarefa(nome, op, acessos, flops=flops, **kw)

    def tiles(self, tamanho):
        return ((i, min(self.ladrilho, tamanho-i)) for i in range(0, tamanho, self.ladrilho))

    def linear(self, x, nome, saida, *, camada=-1, req=-1, slot=-1, ids=None, fp8=False, origem=None, entrada_isolada=False):
        """Ladrilhos de linhas com redução K completa; peso lido uma vez por tile.

        Para expert há uma tarefa por requisição/slot, ainda sem expert id fixo.
        O acesso aos ids é a dependência de resolução; não há roteamento host.
        """
        entrada = x.elementos // x.forma[0]
        m = x.forma[0] if req < 0 else 1
        base = 0 if req < 0 or entrada_isolada else req*entrada
        resolucao = "expert_slot" if ids is not None else ("lm_head_blocos4096" if nome == "lm_head" else "direta")
        peso = self.peso(nome, (saida, entrada), fp8, resolucao, origem)
        y = self.buffer(nome+".saida", (m, saida))
        scales = self.buffer(nome+".escalas", (ceil(saida/128), ceil(entrada/128)), "f32", "peso",
                             resolucao, (origem or nome)+".escalas128x128") if fp8 else None
        for inicio, n in self.tiles(saida):
            acessos = [ler(x, base, m*entrada), ler(peso, inicio*entrada, n*entrada)]
            if ids is not None:
                acessos.append(ler(ids, req*self.c.topk+slot, 1))
            if scales is not None:
                coluna = scales.forma[1]
                acessos.append(ler(scales, (inicio//128)*coluna, (ceil((inicio+n)/128)-inicio//128)*coluna))
            acessos.extend(gravar(y, r*saida+inicio, n) for r in range(m))
            self.tarefa(nome+f".tile.{inicio}", O.GEMM, acessos, 2*m*n*entrada,
                        camada=camada, requisicao=req, inicio=inicio, quantidade=n,
                        parametros={"m": m, "n": saida, "k": entrada, "slot": slot, "fp8": int(fp8),
                                    "entrada_isolada": int(entrada_isolada)})
        return y

    def norma(self, x, nome, grupos=1, compartilhada=False, gemma=True, camada=-1,
              *, dtype_saida="f32"):
        n = x.elementos // (x.forma[0]*grupos)
        if dtype_saida not in ("f32", "bf16"):
            raise ValueError("Dtype de saída da norma deve ser f32 ou bf16")
        if dtype_saida == "bf16" and (
                x.dtype != "bf16" or grupos != 4 or compartilhada or gemma is not True
                or n != 2560 or self.c.eps != 1e-6
                or x.forma[0] not in (1, 2, 3, 4, 5, 6, 7, 8, 12, 16, 20, 24, 28, 32)):
            raise ValueError("Norma HC BF16 composta exige contrato ATOM 4x2560/M admitido")
        forma = (n,) if compartilhada or grupos == 1 else (grupos, n)
        peso, y = self.peso(nome, forma), self.buffer(nome+".saida", x.forma, dtype_saida)
        deps = produtores_norma(self.g, x) if dtype_saida == "bf16" else ()
        for req in range(x.forma[0]):
            for h in range(grupos):
                acesso = acessos_norma(x, peso, y, linha=req*grupos+h, grupos=grupos,
                                       compartilhada=compartilhada)
                self.tarefa(nome+f".r{req}.h{h}", O.NORMA, acesso, 6*n, dependencias=deps, camada=camada,
                            requisicao=req, cabeca=h, quantidade=n,
                            parametros={"gemma": int(gemma), "eps_bits": struct.unpack("<I", struct.pack("<f", self.c.eps))[0],
                                        **({"corpo": CORPO_NORMA_HC_BF16_TREE} if dtype_saida == "bf16" else {})})
        return y

    def hc_mix(self, x, nome, camada=-1):
        c, b = self.c, self.b
        normed = self.norma(x, nome+".norm", c.hc, camada=camada)
        baixo = self.linear(normed, nome+".down", c.lowrank, camada=camada)
        ativado = self.buffer(nome+".silu", baixo.forma)
        self.tarefa(nome+".silu", O.HC_ATIVAR, [ler(baixo), gravar(ativado)], 5*b*c.lowrank,
                    camada=camada, parametros={"hc": c.hc})
        gate = self.linear(ativado, nome+".up", c.hc*c.hidden, camada=camada)
        mixed = self.buffer(nome+".mixed", (b, c.hidden))
        for req in range(b):
            for i, n in self.tiles(c.hidden):
                acessos = [gravar(mixed, req*c.hidden+i, n)]
                for h in range(c.hc):
                    base = (req*c.hc+h)*c.hidden+i
                    acessos += [ler(normed, base, n), ler(gate, base, n)]
                self.tarefa(nome+f".mix.r{req}.tile.{i}", O.HC_MISTURAR, acessos, 5*c.hc*n,
                            camada=camada, requisicao=req, inicio=i, quantidade=n, parametros={"hc": c.hc})
        return mixed, normed

    def hc_combine(self, y, x, normed, nome, camada):
        c, b = self.c, self.b
        gate = self.linear(normed, nome+".inject", c.hc, camada=camada)
        out = self.buffer(nome+".residual", x.forma)
        for req in range(b):
            for i, n in self.tiles(c.hidden):
                acessos = [ler(y, req*c.hidden+i, n), ler(gate, req*c.hc, c.hc)]
                for h in range(c.hc):
                    base = (req*c.hc+h)*c.hidden+i
                    acessos += [ler(x, base, n), gravar(out, base, n)]
                self.tarefa(nome+f".inject.r{req}.tile.{i}", O.HC_INJETAR, acessos, 3*c.hc*n+4*c.hc,
                            camada=camada, requisicao=req, inicio=i, quantidade=n, parametros={"hc": c.hc})
        return out

    def convolucao(self, x, nome, kernel, dilatacao, camada):
        b, canais = x.forma[0], x.elementos//x.forma[0]
        janela = (kernel-1)*dilatacao
        hist = self.buffer(nome+".historico", (b, canais, janela), categoria="estado")
        peso, out = self.peso(nome, (canais, kernel)), self.buffer(nome+".saida", x.forma)
        for req in range(b):
            for i, n in self.tiles(canais):
                acessos = [ler(x, req*canais+i, n), ler(peso, i*kernel, n*kernel),
                           atualizar(hist, (req*canais+i)*janela, n*janela), gravar(out, req*canais+i, n)]
                self.tarefa(nome+f".r{req}.tile.{i}", O.CONVOLUCAO, acessos, n*(2*kernel+5),
                            camada=camada, requisicao=req, inicio=i, quantidade=n,
                            parametros={"kernel": kernel, "dilatacao": dilatacao, "canais": canais})
        return out

    def ple(self, x):
        c, b = self.c, self.b
        heads = (c.ngram-1)*c.heads_ngram
        ids = self.buffer("ple.ids", (b, heads), "i64", "saida")
        self.tarefa("ple.hash", O.PLE_HASH, [ler(self.tokens), ler(self.ngram), gravar(ids)],
                    camada=1, parametros={"ngram": c.ngram, "heads_ngram": c.heads_ngram,
                        "eos": c.eos, "vocab": c.vocab, "base_ple": c.base_ple})
        # Buffer virtual dos pedidos; a tabela canônica vem do fornecedor de pesos.
        pedidos = self.peso("ple.gather.pesos", (b, c.ple_embed), resolucao="ple_ids", origem="ple.table")
        emb = self.buffer("ple.embedding", (b, c.ple_embed))
        self.tarefa("ple.gather", O.PLE_GATHER, [ler(ids), ler(pedidos), gravar(emb)], camada=1,
                    parametros={"ngram": c.ngram, "heads_ngram": c.heads_ngram,
                        "ple_embed": c.ple_embed, "base_ple": c.base_ple})
        key = self.linear(emb, "ple.key", c.hc*c.hidden, camada=1)
        key = self.norma(key, "ple.norm_key", c.hc, camada=1)
        query = self.norma(x, "ple.norm_query", c.hc, camada=1)
        value = self.linear(emb, "ple.value", c.hidden, camada=1)
        gated = self.buffer("ple.gated", x.forma)
        self.tarefa("ple.gate", O.PLE_GATE, [ler(key), ler(query), ler(value), gravar(gated)],
                    5*b*c.hc*c.hidden, camada=1, parametros={"hc": c.hc, "hidden": c.hidden})
        normalized = self.norma(gated, "ple.norm_conv", c.hc, camada=1)
        conv = self.convolucao(normalized, "ple.conv", c.conv_ple, c.ngram, 1)
        out = self.buffer("ple.residual", x.forma)
        self.tarefa("ple.residual", O.PLE_RESIDUAL, [ler(x), ler(gated), ler(conv), gravar(out)],
                    2*x.elementos, camada=1)
        return out

    def projecao_por_cabecas(self, x, nome, heads, dim, camada):
        """Parciais K por grupos de cabeças: iniciar antes de todas ficarem prontas."""
        b, hidden, entrada = self.b, self.c.hidden, heads*dim
        largura = self.cabeças_por_parcial*dim
        partes = ceil(entrada/largura)
        peso = self.peso(nome, (hidden, entrada))
        parciais = self.buffer(nome+".parciais", (b, partes, hidden))
        out = self.buffer(nome+".saida", (b, hidden))
        for parte, k0 in enumerate(range(0, entrada, largura)):
            nk = min(largura, entrada-k0)
            for i, n in self.tiles(hidden):
                # Faixa de pesos inclui lacunas entre linhas; volume só nk por linha.
                acessos = [ler(peso, i*entrada+k0, (n-1)*entrada+nk, n*nk)]
                for req in range(b):
                    acessos += [ler(x, req*entrada+k0, nk), gravar(parciais, (req*partes+parte)*hidden+i, n)]
                self.tarefa(nome+f".parte.{parte}.tile.{i}", O.GEMM_PARCIAL, acessos, 2*b*n*nk,
                            camada=camada, inicio=i, quantidade=n,
                            parametros={"m": b, "n": hidden, "k": entrada, "k_inicio": k0, "k_quantidade": nk, "partes": partes})
        for i, n in self.tiles(hidden):
            acessos = []
            for req in range(b):
                acessos += [ler(parciais, (req*partes+j)*hidden+i, n) for j in range(partes)]
                acessos.append(gravar(out, req*hidden+i, n))
            self.tarefa(nome+f".somar.tile.{i}", O.SOMAR_PARCIAIS, acessos, b*n*(partes-1),
                        camada=camada, inicio=i, quantidade=n, parametros={"m": b, "n": hidden, "partes": partes})
        return out

    def gdn(self, x, camada):
        c, b, p = self.c, self.b, f"layers.{camada}.gdn"
        dk, dv = c.cabeças_k_gdn*c.dim_k_gdn, c.cabeças_v_gdn*c.dim_v_gdn
        total = 2*dk+dv
        qkv = self.linear(x, p+".qkv", total, camada=camada)
        conv = self.convolucao(qkv, p+".conv", c.conv_gdn, 1, camada)
        z = self.linear(x, p+".z", dv, camada=camada)
        a = self.linear(x, p+".a", c.cabeças_v_gdn, camada=camada)
        beta = self.linear(x, p+".b", c.cabeças_v_gdn, camada=camada)
        alog = self.peso(p+".A_log", (c.cabeças_v_gdn,))
        bias = self.peso(p+".dt_bias", (c.cabeças_v_gdn,))
        normalizado, gb = self.buffer(p+".qkv_normalizado", (b, total)), self.buffer(p+".g_beta", (b, 2*c.cabeças_v_gdn))
        for req in range(b):
            acessos = [ler(conv, req*total, total), ler(a, req*c.cabeças_v_gdn, c.cabeças_v_gdn),
                       ler(beta, req*c.cabeças_v_gdn, c.cabeças_v_gdn), ler(alog), ler(bias),
                       gravar(normalizado, req*total, total), gravar(gb, req*2*c.cabeças_v_gdn, 2*c.cabeças_v_gdn)]
            self.tarefa(p+f".preparar.r{req}", O.GDN_PREPARAR, acessos, 11*dk+4*c.cabeças_v_gdn,
                        camada=camada, requisicao=req, parametros={"heads_k": c.cabeças_k_gdn, "heads_v": c.cabeças_v_gdn,
                                                                  "dim_k": c.dim_k_gdn, "dim_v": c.dim_v_gdn})
        estado = self.buffer(p+".estado", (b, c.cabeças_v_gdn, c.dim_k_gdn, c.dim_v_gdn), categoria="estado")
        y, gated = self.buffer(p+".recorrente", (b, c.cabeças_v_gdn, c.dim_v_gdn)), self.buffer(p+".gated", (b, dv))
        norm = self.peso(p+".norm", (c.dim_v_gdn,))
        for req in range(b):
            for h in range(c.cabeças_v_gdn):
                kh = h // (c.cabeças_v_gdn//c.cabeças_k_gdn)
                eh = (req*c.cabeças_v_gdn+h)*c.dim_k_gdn*c.dim_v_gdn
                yh = req*dv+h*c.dim_v_gdn
                acessos = [ler(normalizado, req*total+kh*c.dim_k_gdn, c.dim_k_gdn),
                           ler(normalizado, req*total+dk+kh*c.dim_k_gdn, c.dim_k_gdn),
                           ler(normalizado, req*total+2*dk+h*c.dim_v_gdn, c.dim_v_gdn),
                           ler(gb, req*2*c.cabeças_v_gdn+h, 1), ler(gb, req*2*c.cabeças_v_gdn+c.cabeças_v_gdn+h, 1),
                           atualizar(estado, eh, c.dim_k_gdn*c.dim_v_gdn), gravar(y, yh, c.dim_v_gdn)]
                self.tarefa(p+f".atualizar.r{req}.h{h}", O.GDN_ATUALIZAR, acessos,
                            7*c.dim_k_gdn*c.dim_v_gdn+2*c.dim_v_gdn, camada=camada, requisicao=req, cabeca=h,
                            parametros={"dim_k": c.dim_k_gdn, "dim_v": c.dim_v_gdn})
                self.tarefa(p+f".gate.r{req}.h{h}", O.GDN_GATE,
                            [ler(y, yh, c.dim_v_gdn), ler(z, yh, c.dim_v_gdn), ler(norm), gravar(gated, yh, c.dim_v_gdn)],
                            10*c.dim_v_gdn, camada=camada, requisicao=req, cabeca=h, quantidade=c.dim_v_gdn,
                            parametros={"eps_bits": struct.unpack("<I", struct.pack("<f", c.eps))[0]})
        return self.projecao_por_cabecas(gated, p+".out", c.cabeças_v_gdn, c.dim_v_gdn, camada)

    def qsa(self, x, camada, rope_deslocamento=0):
        if rope_deslocamento not in (0, 1):
            raise ValueError("Deslocamento RoPE precisa ser zero ou um.")
        deslocamento = {"rope_deslocamento": rope_deslocamento} if rope_deslocamento else {}
        c, b, p = self.c, self.b, f"layers.{camada}.qsa"
        eps_bits = struct.unpack("<I", struct.pack("<f", c.eps))[0]
        theta_bits = struct.unpack("<I", struct.pack("<f", c.theta))[0]
        tamanho = self.contexto+1
        paginas = ceil((tamanho if self.capacidade_qsa is None else self.capacidade_qsa)/c.pagina)
        capacidade = paginas*c.pagina
        grupos, cauda = divmod(tamanho, c.compressao)
        selecionados = min(grupos, c.budget//c.compressao)*c.compressao+cauda
        qgate = self.linear(x, p+".q_gate", 2*c.cabeças_q*c.dim_qsa, camada=camada)
        k = self.linear(x, p+".k", c.cabeças_kv*c.dim_qsa, camada=camada)
        v = self.linear(x, p+".v", c.cabeças_kv*c.dim_qsa, camada=camada)
        indice = self.linear(x, p+".index", (c.cabeças_indice+1)*c.dim_indice, camada=camada)
        q = self.buffer(p+".q", (b, c.cabeças_q, c.dim_qsa))
        kn = self.buffer(p+".k_preparado", k.forma)
        iq = self.buffer(p+".iq", (b, c.cabeças_indice, c.dim_indice))
        normas = [self.peso(p+"."+nome, (dim,)) for nome, dim in
                  (("q_norm", c.dim_qsa), ("k_norm", c.dim_qsa), ("iq_norm", c.dim_indice))]
        frequencias = self.buffer(p+".rope.frequencias", (c.rotary//2,), "f32", "peso",
                                  "rope_frequencias", p+".rope.frequencias")
        cache_k = self.buffer(p+".cache.k", (b, capacidade, c.cabeças_kv, c.dim_qsa), categoria="estado", resolucao="paginas")
        cache_v = self.buffer(p+".cache.v", cache_k.forma, categoria="estado", resolucao="paginas")
        raw = self.buffer(p+".cache.raw", (b, capacidade, c.dim_indice), categoria="estado", resolucao="paginas")
        compressed = self.buffer(p+".cache.comprimidas", (b, capacidade//c.compressao, c.dim_indice), categoria="estado", resolucao="paginas_comprimidas")
        tabela = self.buffer(p+".cache.tabela", (b, paginas), "i32", "entrada")
        ids = self.buffer(p+".selecionados", (b, selecionados), "i64", "saida")
        scores = self.buffer(p+".scores", (b, grupos)) if grupos > c.budget//c.compressao else None
        y = self.buffer(p+".atencao", (b, c.cabeças_q, c.dim_qsa))
        dim_kv, dim_iq = c.cabeças_kv*c.dim_qsa, c.cabeças_indice*c.dim_indice
        ik_norm = self.peso(p+".ik_norm", (c.dim_indice,)) if not cauda else None
        for req in range(b):
            acessos = [ler(qgate, req*2*c.cabeças_q*c.dim_qsa, 2*c.cabeças_q*c.dim_qsa),
                       ler(k, req*dim_kv, dim_kv), ler(indice, req*(dim_iq+c.dim_indice), dim_iq),
                       ler(self.comprimentos, req, 1), gravar(q, req*c.cabeças_q*c.dim_qsa, c.cabeças_q*c.dim_qsa),
                       gravar(kn, req*dim_kv, dim_kv), gravar(iq, req*dim_iq, dim_iq)] + [ler(n) for n in normas] + [ler(frequencias)]
            self.tarefa(p+f".preparar.r{req}", O.QSA_PREPARAR, acessos,
                        6*(c.cabeças_q*c.dim_qsa+dim_kv+dim_iq)+6*c.rotary*(c.cabeças_q+c.cabeças_kv+c.cabeças_indice),
                        camada=camada, requisicao=req, parametros={"rotary": c.rotary, "contexto": self.contexto,
                            "heads_q": c.cabeças_q, "heads_kv": c.cabeças_kv, "heads_indice": c.cabeças_indice,
                            "dim": c.dim_qsa, "dim_indice": c.dim_indice, "eps_bits": eps_bits, "theta_bits": theta_bits, **deslocamento})
            base = req*capacidade+self.contexto
            self.tarefa(p+f".cache.r{req}", O.QSA_CACHE,
                        [ler(kn, req*dim_kv, dim_kv), ler(v, req*dim_kv, dim_kv),
                         ler(indice, req*(dim_iq+c.dim_indice)+dim_iq, c.dim_indice),
                         ler(tabela, req*paginas, paginas, 1), ler(self.comprimentos, req, 1),
                         gravar(cache_k, base*dim_kv, dim_kv), gravar(cache_v, base*dim_kv, dim_kv),
                         gravar(raw, base*c.dim_indice, c.dim_indice)], camada=camada, requisicao=req,
                        parametros={"contexto": self.contexto, "pagina": c.pagina,
                            "heads_kv": c.cabeças_kv, "dim": c.dim_qsa, "dim_indice": c.dim_indice})
            if not cauda:
                offset = (req*capacidade+tamanho-c.compressao)*c.dim_indice
                self.tarefa(p+f".comprimir.r{req}", O.QSA_COMPRIMIR,
                            [ler(raw, offset, c.compressao*c.dim_indice), ler(ik_norm), ler(tabela, req*paginas, paginas, 1),
                             gravar(compressed, (req*(capacidade//c.compressao)+grupos-1)*c.dim_indice, c.dim_indice), ler(frequencias)],
                            (c.compressao+6)*c.dim_indice+6*c.rotary, camada=camada, requisicao=req,
                            parametros={"compressao": c.compressao, "contexto": self.contexto, "rotary": c.rotary,
                                "pagina": c.pagina, "dim_indice": c.dim_indice, "eps_bits": eps_bits, "theta_bits": theta_bits, **deslocamento})
            if scores is not None:
                for i, n in self.tiles(grupos):
                    self.tarefa(p+f".pontuar.r{req}.bloco.{i}", O.QSA_PONTUAR,
                                [ler(iq, req*dim_iq, dim_iq), ler(compressed, (req*(capacidade//c.compressao)+i)*c.dim_indice, n*c.dim_indice),
                                 ler(tabela, req*paginas, paginas), gravar(scores, req*grupos+i, n)],
                                n*c.cabeças_indice*(2*c.dim_indice+2), camada=camada, requisicao=req, inicio=i, quantidade=n,
                                parametros={"pagina": c.pagina, "compressao": c.compressao,
                                    "heads_indice": c.cabeças_indice, "dim_indice": c.dim_indice})
            acessos = [gravar(ids, req*selecionados, selecionados)]
            if scores is not None:
                acessos.append(ler(scores, req*grupos, grupos))
            self.tarefa(p+f".selecionar.r{req}", O.QSA_SELECIONAR, acessos, camada=camada, requisicao=req,
                        parametros={"tamanho": tamanho, "grupos": grupos, "budget": c.budget,
                                    "compressao": c.compressao, "selecionados": selecionados})
            for h in range(c.cabeças_q):
                kh = h//(c.cabeças_q//c.cabeças_kv)
                cache_inicio = (req*capacidade*c.cabeças_kv+kh)*c.dim_qsa
                faixa = (tamanho-1)*dim_kv+c.dim_qsa
                acessos = [ler(q, (req*c.cabeças_q+h)*c.dim_qsa, c.dim_qsa),
                           ler(qgate, ((req*c.cabeças_q+h)*2+1)*c.dim_qsa, c.dim_qsa), ler(ids, req*selecionados, selecionados),
                           ler(cache_k, cache_inicio, faixa, selecionados*c.dim_qsa),
                           ler(cache_v, cache_inicio, faixa, selecionados*c.dim_qsa), ler(tabela, req*paginas, paginas),
                           gravar(y, (req*c.cabeças_q+h)*c.dim_qsa, c.dim_qsa)]
                self.tarefa(p+f".atender.r{req}.h{h}", O.QSA_ATENDER, acessos,
                            selecionados*(4*c.dim_qsa+5)+5*c.dim_qsa, camada=camada, requisicao=req, cabeca=h,
                            parametros={"head_kv": kh, "selecionados": selecionados, "dim": c.dim_qsa, "pagina": c.pagina,
                                "contexto": self.contexto, "heads_q": c.cabeças_q, "heads_kv": c.cabeças_kv,
                                "compressao": c.compressao})
        return self.projecao_por_cabecas(y, p+".out", c.cabeças_q, c.dim_qsa, camada)

    def mlp(self, x, nome, camada, req=-1, slot=-1, ids=None):
        c = self.c
        kw = dict(camada=camada, req=req, slot=slot, ids=ids, fp8=ids is not None)
        origem = nome if ids is None else f"layers.{camada}.moe.experts.{{id}}"
        gate = self.linear(x, nome+".gate", c.intermediate, origem=origem+".gate", **kw)
        up = self.linear(x, nome+".up", c.intermediate, origem=origem+".up", **kw)
        ativado = self.buffer(nome+".ativado", gate.forma)
        self.tarefa(nome+".ativar", O.MLP_ATIVAR, [ler(gate), ler(up), gravar(ativado)], 5*ativado.elementos,
                    camada=camada, requisicao=req, parametros={"slot": slot})
        # O vetor de entrada do down já é isolado para o slot, não para o lote.
        return self.linear(ativado, nome+".down", c.hidden, origem=origem+".down", entrada_isolada=True, **kw)

    def moe(self, x, camada):
        c, b, p = self.c, self.b, f"layers.{camada}.moe"
        logits = self.linear(x, p+".router", c.experts, camada=camada)
        ids = self.buffer(p+".experts", (b, c.topk), "i64", "saida")
        valores = self.buffer(p+".valores", (b, c.topk))
        for req in range(b):
            self.tarefa(p+f".rotear.r{req}", O.MOE_ROTEAR,
                        [ler(logits, req*c.experts, c.experts), gravar(ids, req*c.topk, c.topk), gravar(valores, req*c.topk, c.topk)],
                        5*c.experts+3*c.topk, camada=camada, requisicao=req, parametros={"experts": c.experts, "topk": c.topk})
        shared = self.mlp(x, p+".shared", camada)
        shared_gate = self.linear(x, p+".shared_gate", 1, camada=camada)
        slots = [[self.mlp(x, p+f".slot.r{req}.k{k}", camada, req, k, ids) for k in range(c.topk)] for req in range(b)]
        out = self.buffer(p+".saida", (b, c.hidden))
        for req in range(b):
            for i, n in self.tiles(c.hidden):
                acessos = [ler(ids, req*c.topk, c.topk), ler(valores, req*c.topk, c.topk),
                           ler(shared, req*c.hidden+i, n), ler(shared_gate, req, 1), gravar(out, req*c.hidden+i, n)]
                acessos += [ler(slot, i, n) for slot in slots[req]]
                self.tarefa(p+f".reduzir.r{req}.tile.{i}", O.MOE_REDUZIR, acessos, (2*c.topk+2)*n+4,
                            camada=camada, requisicao=req, inicio=i, quantidade=n,
                            parametros={"topk": c.topk, "ordem_expert_crescente": 1})
        return out

    def argmax(self, logits):
        """Decomposição única do greedy, compartilhada pelo alvo e pelo MTP."""
        c, b = self.c, self.b
        logits_tiles = ceil(c.vocab/self.ladrilho)
        maximos = self.buffer("argmax.valores", (b, logits_tiles))
        indices = self.buffer("argmax.indices", (b, logits_tiles), "i64")
        greedy = self.buffer("greedy", (b,), "i64", "saida")
        for tile, (i, n) in enumerate(self.tiles(c.vocab)):
            acessos = []
            for req in range(b):
                acessos += [ler(logits, req*c.vocab+i, n), gravar(maximos, req*logits_tiles+tile, 1),
                            gravar(indices, req*logits_tiles+tile, 1)]
            self.tarefa(f"argmax.parcial.{i}", O.ARGMAX_PARCIAL, acessos, inicio=i, quantidade=n,
                        parametros={"m": b, "n": c.vocab})
        self.tarefa("argmax", O.ARGMAX, [ler(maximos), ler(indices), gravar(greedy)],
                    parametros={"m": b, "partes": logits_tiles, "n": c.vocab})
        return greedy

    def gerar(self):
        c, b = self.c, self.b
        pedidos = self.peso("embedding.pedidos", (b, c.hidden), resolucao="tokens", origem="embedding.{token}")
        x = self.buffer("hidden.inicial", (b, c.hc, c.hidden))
        self.tarefa("embedding", O.EMBEDDING, [ler(self.tokens), ler(pedidos), gravar(x)],
                    parametros={"hc": c.hc, "hidden": c.hidden, "m": b, "vocab": c.vocab})
        for camada in c.camadas:
            p = f"layers.{camada}"
            if camada == 1:
                x = self.ple(x)
            mixed, normed = self.hc_mix(x, p+".hc_attn", camada)
            y = self.qsa(mixed, camada) if c.tipo_camada(camada) == "qsa" else self.gdn(mixed, camada)
            x = self.hc_combine(y, x, normed, p+".hc_attn", camada)
            mixed, normed = self.hc_mix(x, p+".hc_moe", camada)
            x = self.hc_combine(self.moe(mixed, camada), x, normed, p+".hc_moe", camada)
        mixed, _ = self.hc_mix(x, "final_hc")
        logits = self.linear(mixed, "lm_head", c.vocab, origem="lm_head.{bloco4096}")
        # Publica os mesmos buffers de saída da referência, sem copiar tensores.
        for saida in (x, logits):
            self.g.buffers[saida.id] = replace(saida, categoria="saida")
        self.argmax(logits)
        from .descritores import Modo
        estados_escritos = {t.id for t in self.g.tarefas for a in t.acessos
                            if self.g.buffers[a.buffer].categoria == "estado" and a.modo & Modo.GRAVAR}
        self.g.tarefa("publicar_estado", O.PUBLICAR_ESTADO,
                      [ler(self.tokens), atualizar(self.ngram), atualizar(self.comprimentos)], estados_escritos,
                      parametros={"ngram": c.ngram, "m": b})
        referenciados = {dep for t in self.g.tarefas for dep in t.dependencias}
        folhas = [t.id for t in self.g.tarefas if t.id not in referenciados]
        self.g.tarefa("fim", O.FIM, dependencias=folhas)
        return Grafo(self.g.buffers, self.g.tarefas, {"configuracao": asdict(c), "lote": b, "contexto_antes": self.contexto,
                     "tokens_apos": self.contexto+1, "ladrilho_linhas": self.ladrilho,
                     "cabeças_por_parcial": self.cabeças_por_parcial, "dtype_calculo": "f32", "mtp": False,
                     "layout": "logico; paginas traduzidas por tabela; temporarios sem alias",
                     "especializacao": "um passo, comprimentos iguais; ids de experts e selecao QSA dinamicos",
                     **({"capacidade_qsa": self.capacidade_qsa} if self.capacidade_qsa is not None else {})})


def gerar_decode(config: Configuracao, lote: int, contexto: int, ladrilho=128, cabeças_por_parcial=4, capacidade_qsa=None):
    """Gera um passo sem alocar pesos/cache; contexto é o comprimento anterior."""
    if not 1 <= lote <= 8 or contexto < 0 or ladrilho <= 0 or cabeças_por_parcial <= 0:
        raise ValueError("Lote/contexto/ladrilhos inválidos.")
    if config.pagina % config.compressao or config.budget % config.compressao or not config.camadas:
        raise ValueError("Configuração de cache/camadas inválida.")
    if config.cabeças_q % config.cabeças_kv or config.cabeças_v_gdn % config.cabeças_k_gdn:
        raise ValueError("Compartilhamento de cabeças inválido.")
    return Decode(config, lote, contexto, ladrilho, cabeças_por_parcial, capacidade_qsa).gerar()
