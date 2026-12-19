"""ABI v1: palavras little-endian, ids/CSR e valores de custo em uint64.

Nenhum ponteiro de processo é serializado. Host futuro vinculará ids de buffers
a ponteiros/visões. Arquivo contém seções verificáveis, não código executável.
"""
from array import array
from enum import IntEnum
import struct
import sys

from .descritores import Modo, Opcode, TAMANHO_DTYPE

_ARRAY_U32_LE = array("I").itemsize == 4 and sys.byteorder == "little"


VERSAO = 1
PALAVRAS_TAREFA = 32
PALAVRAS_ACESSO = 8


class TipoDado(IntEnum):
    F32 = 1
    BF16 = 2
    FP8 = 3
    I32 = 4
    I64 = 5


class Parametro(IntEnum):
    M = 1
    N = 2
    K = 3
    SLOT = 4
    FP8 = 5
    ENTRADA_ISOLADA = 6
    GEMMA = 7
    HC = 8
    HIDDEN = 9
    NGRAM = 10
    HEADS_NGRAM = 11
    KERNEL = 12
    DILATACAO = 13
    CANAIS = 14
    K_INICIO = 15
    K_QUANTIDADE = 16
    PARTES = 17
    HEADS_K = 18
    HEADS_V = 19
    DIM_K = 20
    DIM_V = 21
    ROTARY = 22
    CONTEXTO = 23
    PAGINA = 24
    COMPRESSAO = 25
    TAMANHO = 26
    GRUPOS = 27
    BUDGET = 28
    SELECIONADOS = 29
    HEAD_KV = 30
    DIM = 31
    EXPERTS = 32
    TOPK = 33
    ORDEM_EXPERT_CRESCENTE = 34
    EPS_BITS = 35
    EOS = 36
    VOCAB = 37
    BASE_PLE = 38
    PLE_EMBED = 39
    HEADS_Q = 40
    HEADS_KV = 41
    HEADS_INDICE = 42
    DIM_INDICE = 43
    THETA_BITS = 44
    ROPE_DESLOCAMENTO = 45
    CONTEXTO_BUFFER = 46
    LOTE_BUFFER = 47
    ACEITES_BUFFER = 48
    QSA_KV_SPLITS = 49
    QSA_BLOCK_N = 50
    CORPO = 51


# Corpo numérico explícito do descritor (DEF-A4): a especialização é escolhida
# pelo gerador, nunca pela identidade/contagem de bindings da sessão. Ausente
# equivale a GENERICO; o device recusa (DESCRITOR_INVALIDO) um corpo pedido
# cujo contrato de forma/bindings não se cumpre.
CORPO_GENERICO = 0
CORPO_NORMA_HC_BF16_TREE = 1
# U2: GEMM HC down/up/inject (r2) no dispatcher principal, bindings relocáveis.
CORPO_GEMM_HC_BF16 = 2
# U3-GDN: camada GDN de decode na mesma lista do bloco HC. Cada corpo nomeia o
# opcode e o contrato de forma/bindings; o device recusa corpo sem contrato.
# X15: 3 e 5 reutilizados somente no alvo gfx950 com ReplaySSM desligado.
# Gfx942 conserva integralmente os corpos/descritores anteriores.
CORPO_GDN_FLA_CDNA4 = 3       # GDN_ATUALIZAR: recorrência FLA VK F32, por (request, cabeça V, 32 colunas)
CORPO_GDN_GATES_CDNA4 = 5     # GDN_PREPARAR: somente g F32 e beta BF16, sem normalizar Q/K/V
CORPO_GEMM_GDN_DENSA = 4      # GEMM: densa GDN BF16 qkvzba 16480x2560 / out 2560x6144, corpo lane16 do
                              # GEMM genérico de produção (core-densas-norma), saída BF16 RNE (y.copy_)
CORPO_CONV_GDN_POOL = 6       # CONVOLUCAO: conv1d causal K4 lendo/publicando o pool BF16 por slot vivo
CORPO_GDN_PREPARAR = 7        # GDN_PREPARAR: corpo existente (ReplaySSM T4 BK128), BF16 -> F32
CORPO_GDN_RECONSTRUIR = 8     # GDN_RECONSTRUIR: corpo Native existente (fases 0/1/2)
CORPO_GDN_ATUALIZAR = 9       # GDN_ATUALIZAR: corpo existente MACDECAY T4, estado F32 + u exportado
CORPO_PUBLICAR_GDN = 10       # PUBLICAR_ESTADO: records/checkpoint/saída BF16 (porta do publisher Triton)
CORPO_GDN_GATE_BF16 = 11      # GDN_GATE: gated RMSNorm BF16 existente
CORPO_COPIAR_ESTADO_GDN = 12  # COPIAR: S_h reconstruído -> estado de trabalho F32
# U3b-PLE (faixa 13..19; U4 20-39, U5 40-59, U6 60-69 são de outras etapas)
CORPO_SNAPSHOT_PLE = 13       # COPIAR: snapshot compacto do pool PLE pelo slot vivo (index_select clamp>=0)
CORPO_PUBLICAR_PLE = 14       # PUBLICAR_ESTADO: publishers ngram/conv existentes do caller (ENTRADA_ISOLADA 1/2)
CORPO_PLE_LITERAL = 15        # PLE_HASH/PLE_GATHER/PLE_GATE: corpos literais existentes (ENTRADA_ISOLADA=1)
CORPO_BF16_PLE = 16           # COPIAR F32->BF16 RNE / SOMAR BF16+BF16->BF16 RNE (copy_/add Torch)
CORPO_GEMM_PLE_BF16 = 17      # GEMM: key 10240x2560 (pack8/LSU2) e value 2560x2560, saída BF16 RNE
CORPO_NORMA_PLE = 18          # NORMA: Gemma BF16 genérica (norm_key/norm_conv do caller)
CORPO_CONV_PLE_POOL = 19      # CONVOLUCAO: conv PLE K4/D3 lendo a janela do pool BF16 pelo slot vivo
CORPO_U3_FAIXA = (3, 19)      # faixa admitida pelo composto U3 (GDN + PLE)
# U4-QSA (R32): camada QSA de decode na lista composta. Cada corpo monta a mesma
# Entrada ABI do caller de produção (atom_bridge.h) e chama o mesmo corpo
# __device__ (persistente.hip); faixa 20..39 com admissão própria
# (qsa_composto.h / qsa_composto_device.h), 30..39 reservados (recusados).
CORPO_QSA_PROJECAO_BF16 = 20  # GEMM: tile 16x16 de qsa_projecao_corpo policy0 (qkv/index_qk/o)
CORPO_QSA_NORMA = 21          # NORMA: op2 (DualRMS q/k Gemma BF16) de uma (linha, head)
CORPO_QSA_NORMA_INDEXER = 22  # NORMA: op7 (indexer Gemma BF16, cast truncado) de uma (linha, head)
CORPO_QSA_ROPE = 23           # QSA_PREPARAR: MRoPE BF16 de um token (heads q e k)
CORPO_QSA_KV = 24             # QSA_CACHE: store K/V das M linhas nos pools K/V (estado)
CORPO_QSA_CACHE_INDICE = 25   # QSA_CACHE: store indexer BF16 (raw/comprimido) das M linhas
CORPO_QSA_POOLING = 26        # QSA_COMPRIMIR: pooling ratio4 de uma linha (op1)
CORPO_QSA_SELETOR = 27        # QSA_SELECIONAR: score (/sqrt(di)) + seleção radix de uma linha
CORPO_QSA_ATENCAO = 28        # QSA_ATENDER: GQA esparsa paginada (linha, head) com split-KV/reducer
CORPO_QSA_GATE = 29           # QSA_ATENDER: sigmoid_mul BF16 de uma linha (op4)
# U4b (R34): metadados QSA do draft MTP entre as passadas, na mesma lista (só com a
# saída U6 compilada: leem mtp.num_bonus do CORPO 64). 32..39 seguem reservados.
CORPO_QSA_DRAFT_POSICOES = 30   # COPIAR: posições RoPE da passada 0 do draft = target + 1 (um request)
CORPO_QSA_DRAFT_METADADOS = 31  # COPIAR: seq_lens/posições/slots/req da passada k>=1 (_draft_decode_metadata)
# R69b: atenção repartida como o Original (_qsa_sparse_paged_gqa_kernel +
# _mla_decode_fwd_reduce_kernel), com a aritmética por elemento do CORPO 28.
CORPO_QSA_ATENCAO_SPLIT = 32    # QSA_ATENDER: (linha, cabeça KV, partição split-KV), 12 cabeças Q no N da MFMA
CORPO_QSA_ATENCAO_REDUZIR = 33  # QSA_ATENDER: reducer do CORPO 28 de uma (linha, cabeça Q)
# R69c: score do indexer por faixa de grupos (como o Original), CORPO 27 só seleciona.
CORPO_QSA_SELETOR_SCORE = 34    # QSA_SELECIONAR: score de uma faixa de grupos comprimidos de uma linha
# R82: corpos consecutivos de uma linha/cabeça numa tarefa (mesmos corpos em sequência).
CORPO_QSA_POOLING_PREPARADO = 35  # QSA_COMPRIMIR: pooling (26) -> norma indexer K (22) -> RoPE pooled (23) de uma linha
CORPO_QSA_NORMA_ROPE = 36         # NORMA: norma (21/22) de uma cabeça -> RoPE (23) dessa cabeça
# U5-MoE (faixa reservada 40..59; merge com U3b 13-19, U4 20-39, U6 60-69):
# MoE FP8 da camada na lista composta. Corpos chamam os primitivos de produção
# (gemm_bf16_tile, gemm_fp8_fn_tile<true>, quantizar_fp8_grupo<true>,
# rotear_token, helpers shared) com os opt-ins R28/R29 do manifesto MoE.
CORPO_MOE_PROJECOES = 40      # GEMM: router+shared gate merged BF16 513x2560, par de tiles, scratch F32
CORPO_MOE_ROTEAR = 41         # MOE_ROTEAR: publicação BF16 dos logits + top-k AITER literal por token
CORPO_MOE_QUANT_A = 42        # COPIAR: quant A 1x128 FNUZ AITER + guardas de rotas/escalas por token
CORPO_MOE_GATE_UP = 43        # GEMM: gate/up FP8 blockscale por (token, slot, grupo de tiles), catálogo
CORPO_MOE_ATIVAR = 44         # MLP_ATIVAR: SiLU*up (TRUNC ksplit lote<=6) + quant inter 1x128 por (token, slot)
CORPO_MOE_DOWN = 45           # GEMM: down FP8 blockscale por (token, slot, grupo de tiles), catálogo
CORPO_MOE_COMBINAR = 46       # MOE_REDUZIR: soma F32 em ordem crescente de id (sem BF16 por expert)
CORPO_MOE_SHARED_GATE_UP = 47 # GEMM: shared gate/up BF16 (bm, par de tiles)
CORPO_MOE_SHARED_ATIVAR = 48  # MLP_ATIVAR: SiLU AITER literal (cast único trunc) por token
CORPO_MOE_SHARED_DOWN = 49    # GEMM: shared down BF16 (bm, par de tiles)
CORPO_MOE_SHARED_COMBINAR = 50  # MOE_REDUZIR: sigmoid(gate) BF16 * shared + routed -> bloco.saida BF16
# R78 pacote B: routed agrupado por expert (blocos de até RB rotas em ordem (expert, rota)).
CORPO_MOE_AGRUPAR = 51           # COPIAR: tabela de blocos (expert, linhas, rotas) + inverso rota -> (bloco, linha)
CORPO_MOE_GATE_UP_AGRUPADO = 52  # GEMM: gate/up FP8 por (slot, grupo de tiles), uma linha da MFMA por rota do bloco
CORPO_MOE_ATIVAR_AGRUPADO = 53   # MLP_ATIVAR: SiLU*up + quant inter das linhas de um bloco
CORPO_MOE_DOWN_AGRUPADO = 54     # GEMM: down FP8 por (slot, grupo de tiles), uma linha da MFMA por rota do bloco
CORPO_MOE_COMBINAR_AGRUPADO = 55  # MOE_REDUZIR: soma em ordem crescente de id por faixa de 16G colunas (todas as linhas)
CORPO_MOE_DOWN_COMBINAR = 56     # GEMM: R78 M4 — down FP8 das 10 rotas da linha (16T colunas) + soma + (M2) final
# PROF-MOE-2 (core --p3-moe-reuso): reuso do expert entre rotas sem tarefa de agrupar nem de ativar (grid 608).
CORPO_MOE_GATE_UP_REUSO = 57     # GEMM: gate/up FP8 de um bloco (rotas do mesmo expert), tabela calculada na tarefa
CORPO_MOE_DOWN_REUSO = 58        # GEMM: SiLU*up + quant inter do bloco no prólogo + down FP8 do bloco (faixa de 16G)
CORPO_MOE_CONFERIR_ESCALAS = 59  # COPIAR: conferência das escalas W13/W2 dos 10 experts da linha, fora do caminho crítico
FAIXA_CORPOS_MOE = (40, 60)
# U6: entrada/saída do target e controle MTP greedy na lista composta. Faixa
# reservada 60..69 (U3b 13-19, U4 20-39, U5 40-59); admissão por faixa.
CORPO_EMBEDDING_U6 = 60           # EMBEDDING: ids I32/I64 -> linha BF16 repetida HC (cópia de bits)
CORPO_HEAD_U6 = 61                # GEMM: lm_head BF16 248320x2560, cadeias HEAD aprovadas, saída BF16 RNE
CORPO_ARGMAX_PARCIAL_U6 = 62      # ARGMAX_PARCIAL: logits BF16 tile 256 (corpo existente)
CORPO_ARGMAX_U6 = 63              # ARGMAX: redução final, greedy I32/I64
CORPO_VERIFICAR_MTP_U6 = 64       # COPIAR: verificação MTP greedy (aceites/bônus/próximo token)
CORPO_SELECIONAR_HIDDEN_U6 = 65   # COPIAR: hidden HC da última posição aceita (draft FIRST)
CORPO_FUNDIR_DRAFT_U6 = 66        # SOMAR: fc_hidden(M,4,H)+fc_embedding(M,1,H) -> BF16 RNE
CORPO_IDS_DRAFT_U6 = 67           # COPIAR: ids da passada 0 do draft (shift + próximo token na âncora)
CORPO_FC_DRAFT_U6 = 68            # GEMM: fc_embedding/fc_hidden BF16 2560x2560 (laço lane16), saída BF16 RNE
CORPO_NORMA_DRAFT_U6 = 69         # NORMA: pre_fc_norm_* grouped 2560/10240 (corpo NORMA genérico)
FAIXA_CORPOS_U6 = range(60, 70)
# R33: faixas de CORPO da lista composta unificada (espelho de native/<alvo>/faixas_corpo.h):
# despacho único HOST (admissao_composta.h) e device (validar_tarefa/executar).
FAIXAS_CORPO = (("HC", 0, 2), ("GDN_PLE", 3, 19), ("QSA", 20, 39), ("MOE", 40, 59), ("SAIDA", 60, 69))


def faixa_corpo(corpo):
    """Nome da faixa de um CORPO; "FORA" (>= 70) é recusado pela admissão/device."""
    for nome, a, b in FAIXAS_CORPO:
        if a <= corpo <= b:
            return nome
    return "FORA"


CORPOS = {"GENERICO": CORPO_GENERICO, "NORMA_HC_BF16_TREE": CORPO_NORMA_HC_BF16_TREE,
          "GEMM_HC_BF16": CORPO_GEMM_HC_BF16, "GDN_FLA_CDNA4": CORPO_GDN_FLA_CDNA4,
          "GDN_GATES_CDNA4": CORPO_GDN_GATES_CDNA4, "GEMM_GDN_DENSA": CORPO_GEMM_GDN_DENSA,
          "CONV_GDN_POOL": CORPO_CONV_GDN_POOL, "GDN_PREPARAR": CORPO_GDN_PREPARAR,
          "GDN_RECONSTRUIR": CORPO_GDN_RECONSTRUIR, "GDN_ATUALIZAR": CORPO_GDN_ATUALIZAR,
          "PUBLICAR_GDN": CORPO_PUBLICAR_GDN, "GDN_GATE_BF16": CORPO_GDN_GATE_BF16,
          "COPIAR_ESTADO_GDN": CORPO_COPIAR_ESTADO_GDN, "SNAPSHOT_PLE": CORPO_SNAPSHOT_PLE,
          "PUBLICAR_PLE": CORPO_PUBLICAR_PLE, "PLE_LITERAL": CORPO_PLE_LITERAL, "BF16_PLE": CORPO_BF16_PLE,
          "GEMM_PLE_BF16": CORPO_GEMM_PLE_BF16, "NORMA_PLE": CORPO_NORMA_PLE, "CONV_PLE_POOL": CORPO_CONV_PLE_POOL,
          "QSA_PROJECAO_BF16": CORPO_QSA_PROJECAO_BF16, "QSA_NORMA": CORPO_QSA_NORMA,
          "QSA_NORMA_INDEXER": CORPO_QSA_NORMA_INDEXER, "QSA_ROPE": CORPO_QSA_ROPE, "QSA_KV": CORPO_QSA_KV,
          "QSA_CACHE_INDICE": CORPO_QSA_CACHE_INDICE, "QSA_POOLING": CORPO_QSA_POOLING,
          "QSA_SELETOR": CORPO_QSA_SELETOR, "QSA_ATENCAO": CORPO_QSA_ATENCAO, "QSA_GATE": CORPO_QSA_GATE,
          "QSA_DRAFT_POSICOES": CORPO_QSA_DRAFT_POSICOES, "QSA_DRAFT_METADADOS": CORPO_QSA_DRAFT_METADADOS,
          "QSA_ATENCAO_SPLIT": CORPO_QSA_ATENCAO_SPLIT, "QSA_ATENCAO_REDUZIR": CORPO_QSA_ATENCAO_REDUZIR,
          "QSA_SELETOR_SCORE": CORPO_QSA_SELETOR_SCORE, "QSA_POOLING_PREPARADO": CORPO_QSA_POOLING_PREPARADO,
          "QSA_NORMA_ROPE": CORPO_QSA_NORMA_ROPE}
CORPOS.update({"MOE_PROJECOES": CORPO_MOE_PROJECOES, "MOE_ROTEAR": CORPO_MOE_ROTEAR,
               "MOE_QUANT_A": CORPO_MOE_QUANT_A, "MOE_GATE_UP": CORPO_MOE_GATE_UP,
               "MOE_ATIVAR": CORPO_MOE_ATIVAR, "MOE_DOWN": CORPO_MOE_DOWN,
               "MOE_COMBINAR": CORPO_MOE_COMBINAR, "MOE_SHARED_GATE_UP": CORPO_MOE_SHARED_GATE_UP,
               "MOE_SHARED_ATIVAR": CORPO_MOE_SHARED_ATIVAR, "MOE_SHARED_DOWN": CORPO_MOE_SHARED_DOWN,
               "MOE_SHARED_COMBINAR": CORPO_MOE_SHARED_COMBINAR, "MOE_AGRUPAR": CORPO_MOE_AGRUPAR,
               "MOE_GATE_UP_AGRUPADO": CORPO_MOE_GATE_UP_AGRUPADO, "MOE_ATIVAR_AGRUPADO": CORPO_MOE_ATIVAR_AGRUPADO,
               "MOE_DOWN_AGRUPADO": CORPO_MOE_DOWN_AGRUPADO, "MOE_COMBINAR_AGRUPADO": CORPO_MOE_COMBINAR_AGRUPADO,
               "MOE_DOWN_COMBINAR": CORPO_MOE_DOWN_COMBINAR, "MOE_GATE_UP_REUSO": CORPO_MOE_GATE_UP_REUSO,
               "MOE_DOWN_REUSO": CORPO_MOE_DOWN_REUSO, "MOE_CONFERIR_ESCALAS": CORPO_MOE_CONFERIR_ESCALAS})
CORPOS.update({"EMBEDDING_U6": CORPO_EMBEDDING_U6, "HEAD_U6": CORPO_HEAD_U6,
               "ARGMAX_PARCIAL_U6": CORPO_ARGMAX_PARCIAL_U6, "ARGMAX_U6": CORPO_ARGMAX_U6,
               "VERIFICAR_MTP_U6": CORPO_VERIFICAR_MTP_U6, "SELECIONAR_HIDDEN_U6": CORPO_SELECIONAR_HIDDEN_U6,
               "FUNDIR_DRAFT_U6": CORPO_FUNDIR_DRAFT_U6, "IDS_DRAFT_U6": CORPO_IDS_DRAFT_U6,
               "FC_DRAFT_U6": CORPO_FC_DRAFT_U6, "NORMA_DRAFT_U6": CORPO_NORMA_DRAFT_U6})


def _u64(valor):
    if not 0 <= valor < 2**64:
        raise ValueError("Valor fora de uint64.")
    return [valor & 0xffffffff, valor >> 32]


def tabelas(grafo):
    """Produz tarefas + CSR de predecessores/sucessores + acessos/parametros.

    R42: mesmas palavras de antes (bytes de `custo.bytes_tarefa`, `_u64` com a mesma recusa),
    com o tamanho do dtype por buffer e o id de cada parâmetro resolvidos uma vez.
    """
    _, filhos = grafo.ordem_topologica()
    tarefas, deps, acessos, parametros = [], [], [], []
    filhos_offsets, filhos_ids = [0], []
    tamanho = [TAMANHO_DTYPE[b.dtype] for b in grafo.buffers]
    ids_param = {}
    limite = 2**64
    ler, gravar = int(Modo.LER), int(Modo.GRAVAR)
    zeros = [0] * (PALAVRAS_TAREFA - 20)
    for t in grafo.tarefas:
        leitura = escrita = 0
        n_acessos = len(acessos) // PALAVRAS_ACESSO
        for a in t.acessos:
            inicio, quantidade = a.inicio, a.quantidade
            volume = quantidade if a.transferidos is None else a.transferidos
            bytes_ = volume * tamanho[a.buffer]
            modo = int(a.modo)
            if modo & ler:
                leitura += bytes_
            if modo & gravar:
                escrita += bytes_
            if not (0 <= inicio < limite and 0 <= quantidade < limite and 0 <= volume < limite):
                raise ValueError("Valor fora de uint64.")
            acessos.extend((a.buffer, modo, inicio & 0xffffffff, inicio >> 32, quantidade & 0xffffffff,
                            quantidade >> 32, volume & 0xffffffff, volume >> 32))
        if not (0 <= t.flops < limite and 0 <= leitura < limite and 0 <= escrita < limite):
            raise ValueError("Valor fora de uint64.")
        tarefas.extend((t.id, int(t.opcode), t.camada & 0xffffffff, t.requisicao & 0xffffffff,
                        t.cabeca & 0xffffffff, t.inicio, t.quantidade, len(deps), len(t.dependencias), n_acessos,
                        len(t.acessos), len(parametros) // 3, len(t.parametros), 0,
                        t.flops & 0xffffffff, t.flops >> 32, leitura & 0xffffffff, leitura >> 32,
                        escrita & 0xffffffff, escrita >> 32))
        tarefas.extend(zeros)
        deps.extend(t.dependencias)
        if t.parametros:
            for chave, valor in sorted(t.parametros.items()):
                pid = ids_param.get(chave)
                if pid is None:
                    pid = ids_param[chave] = int(Parametro[chave.upper()])
                v = valor & (2**64 - 1)
                parametros.extend((pid, v & 0xffffffff, v >> 32))
        filhos_ids.extend(filhos[t.id])
        filhos_offsets.append(len(filhos_ids))
    return {"tarefas": tarefas, "dependencias": deps, "acessos": acessos, "parametros": parametros,
            "filhos_offsets": filhos_offsets, "filhos_ids": filhos_ids}


def _palavras_u32(palavras):
    """Bytes little-endian uint32 da seção; recusa palavra fora de uint32 como antes."""
    if _ARRAY_U32_LE:
        try:
            return array("I", palavras).tobytes()
        except (OverflowError, TypeError):
            raise ValueError("Palavra fora de uint32.") from None
    if any(not 0 <= v <= 0xffffffff for v in palavras):
        raise ValueError("Palavra fora de uint32.")
    return struct.pack(f"<{len(palavras)}I", *palavras)


def serializar(grafo):
    """MKG1 + versão + contagem de seções, diretório (tamanho/offset uint64)."""
    secoes = tabelas(grafo)
    cabecalho = struct.pack("<4sIII", b"MKG1", VERSAO, len(secoes), len(grafo.buffers))
    offset = len(cabecalho)+len(secoes)*struct.calcsize("<24sQQ")
    diretorio, blocos = bytearray(), []
    for nome, palavras in secoes.items():
        bloco = _palavras_u32(palavras)
        diretorio += struct.pack("<24sQQ", nome.encode("ascii"), len(palavras), offset)
        blocos.append(bloco)
        offset += len(bloco)
    return b"".join([cabecalho, bytes(diretorio), *blocos])


def ler_binario(dados):
    """Audita diretório/tamanhos; corrupção/truncamento nunca é aceita em silêncio."""
    if len(dados) < 16:
        raise ValueError("Cabeçalho truncado.")
    magic, versao, n, buffers = struct.unpack_from("<4sIII", dados)
    nomes = ("tarefas", "dependencias", "acessos", "parametros", "filhos_offsets", "filhos_ids")
    if magic != b"MKG1" or versao != VERSAO or n != len(nomes) or len(dados) < 16+40*n:
        raise ValueError("Cabeçalho incompatível.")
    secoes, esperado = {}, 16+40*n
    for i, nome_esperado in enumerate(nomes):
        nome, contagem, offset = struct.unpack_from("<24sQQ", dados, 16+i*40)
        nome = nome.rstrip(b"\0").decode("ascii")
        if nome != nome_esperado or offset != esperado or offset+4*contagem > len(dados):
            raise ValueError("Seção inválida/truncada.")
        secoes[nome] = list(struct.unpack_from(f"<{contagem}I", dados, offset))
        esperado += 4*contagem
    if esperado != len(dados):
        raise ValueError("Dados excedentes.")
    if len(secoes["tarefas"]) % PALAVRAS_TAREFA or len(secoes["acessos"]) % PALAVRAS_ACESSO or len(secoes["parametros"]) % 3:
        raise ValueError("Tamanho de registro incompatível.")
    _validar_secoes(buffers, secoes)
    return buffers, secoes


def _validar_secoes(buffers, secoes):
    nt = len(secoes["tarefas"])//PALAVRAS_TAREFA
    acessos, parametros, deps = secoes["acessos"], secoes["parametros"], secoes["dependencias"]
    esperados = [[] for _ in range(nt)]
    pos_dep = pos_acesso = pos_param = 0
    pendentes = []
    for i in range(nt):
        t = secoes["tarefas"][i*PALAVRAS_TAREFA:(i+1)*PALAVRAS_TAREFA]
        if t[0] != i or t[1] not in Opcode._value2member_map_ or t[13] or any(t[20:]):
            raise ValueError("Descritor de tarefa incompatível.")
        if t[7] != pos_dep or t[9] != pos_acesso or t[11] != pos_param:
            raise ValueError("Offsets de tarefa não contíguos.")
        pos_dep += t[8]
        pos_acesso += t[10]
        pos_param += t[12]
        if pos_dep > len(deps) or pos_acesso*8 > len(acessos) or pos_param*3 > len(parametros):
            raise ValueError("Offset fora da seção.")
        dependencias = deps[t[7]:pos_dep]
        if len(set(dependencias)) != len(dependencias):
            raise ValueError("Dependência duplicada.")
        pendentes.append(len(dependencias))
        for d in dependencias:
            if d >= nt or d == i:
                raise ValueError("Dependência fora da tabela.")
            esperados[d].append(i)
    if (pos_dep, pos_acesso*8, pos_param*3) != (len(deps), len(acessos), len(parametros)):
        raise ValueError("Registros sem proprietário.")
    for i in range(0, len(acessos), 8):
        a = acessos[i:i+8]
        qtd, volume = a[4] | (a[5]<<32), a[6] | (a[7]<<32)
        if a[0] >= buffers or a[1] not in (1, 2, 3) or qtd == 0 or volume > qtd:
            raise ValueError("Acesso binário incompatível.")
    for i in range(0, len(parametros), 3):
        if parametros[i] not in Parametro._value2member_map_:
            raise ValueError("Parâmetro desconhecido.")
    offsets, filhos = secoes["filhos_offsets"], secoes["filhos_ids"]
    if len(offsets) != nt+1 or offsets[0] != 0 or offsets[-1] != len(filhos):
        raise ValueError("CSR de sucessores incompatível.")
    for i in range(nt):
        if offsets[i] > offsets[i+1] or filhos[offsets[i]:offsets[i+1]] != esperados[i]:
            raise ValueError("CSR de sucessores difere dos predecessores.")
    prontos = [i for i, n in enumerate(pendentes) if not n]
    visitados = 0
    while prontos:
        i = prontos.pop()
        visitados += 1
        for filho in esperados[i]:
            pendentes[filho] -= 1
            if pendentes[filho] == 0:
                prontos.append(filho)
    if visitados != nt:
        raise ValueError("Ciclo no grafo binário.")


def cabecalho_cpp():
    """Gera enums/struct C++ do contrato Python; não manter uma cópia manual."""
    linhas = ["// Gerado por grafo/abi.py. Nao editar manualmente.", "#pragma once", "#include <cstdint>",
              "namespace megakernel {", f"constexpr uint32_t VERSAO_GRAFO = {VERSAO};"]
    for nome, enum in (("Opcode", Opcode), ("Parametro", Parametro), ("TipoDado", TipoDado)):
        linhas.append(f"enum class {nome} : uint32_t {{")
        linhas += [f"    {item.name} = {item.value}," for item in enum]
        linhas.append("};")
    linhas += ["struct TarefaGPU {", "    uint32_t id, opcode;", "    int32_t camada, requisicao, cabeca;",
               "    uint32_t inicio, quantidade, deps_inicio, deps_quantidade;",
               "    uint32_t acessos_inicio, acessos_quantidade, parametros_inicio, parametros_quantidade, flags;",
               "    uint32_t flops_lo, flops_hi, lidos_lo, lidos_hi, gravados_lo, gravados_hi;",
               "    uint32_t reservados[12];", "};", "static_assert(sizeof(TarefaGPU) == 128);",
               "struct AcessoGPU {", "    uint32_t buffer, modo;", "    uint32_t inicio_lo, inicio_hi, quantidade_lo, quantidade_hi, volume_lo, volume_hi;",
               "};", "static_assert(sizeof(AcessoGPU) == 32);",
               "struct ParametroGPU { uint32_t id, valor_lo, valor_hi; };",
               "static_assert(sizeof(ParametroGPU) == 12);", "} // namespace megakernel", ""]
    return "\n".join(linhas)
