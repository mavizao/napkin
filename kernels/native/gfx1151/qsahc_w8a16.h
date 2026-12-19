// PORTE-395 INTEG (gfx1151): corpos da QSA e do HC no kernel persistente ligados às primitivas da F3-QSA/HC
// (f3_qsahc/qsahc_device.h), sem mudar a conta delas: cada corpo chama a mesma função de device que o kernel isolado
// da F3 chama (gemv_w8a16_onda, gemv_wmma_trecho/gemv_wmma_epilogo, qsa_preparar_item, qsa_escore_grupo,
// qsa_atencao_onda, qsa_combinar_cabeca, hc_normar_ramo); só muda quem distribui o trabalho (as 4 waves do CTA de 128
// e as tarefas da lista no lugar do grid do lançamento). As exceções são o up+mistura VALU do HC (qh_cima_valu: a
// mesma conta da gemv_w8a16_onda<M, 4, GEMV_HC_CIMA>, escrita aqui para encadear os grupos da wave) e o GEMV VALU com
// M = 4 (qh_gemv_valu_anel: a conta da gemv_w8a16_onda<4, 4, ·> em anel de cargas, com o epílogo dela).
//
// Responsabilidades:
// - formas e contratos das tarefas da cadeia W8A16 da F3: QSA (CORPO 37, por opcode: GEMM de entrada 13952 x 2560 e
//   o_proj 2560 x 6144, QSA_PREPARAR, QSA_PONTUAR, QSA_SELECIONAR, QSA_ATENDER, SOMAR_PARCIAIS) e HC (GEMM CORPO 2 com
//   peso de 1 byte: down+inject 324 x 10240, down do mixer final 320 x 10240 (sem inject) e up+mistura 10240 x 320;
//   NORMA CORPO 1 com resíduo FP32: norma e combine+norma);
// - forma por vagas do lote (LOTE-PESOS-P2, só GEMV VALU com M = 4): uma tarefa com V = 2 ou 4 blocos de acessos B1,
//   um por vaga, sobre a mesma faixa do peso; cada onda (V = 4) ou par de ondas (V = 2) roda o corpo do anel ou do up
//   do B1 sobre os parâmetros da sua vaga (qh_gemv_partes, qh_contrato_gemv, executar_qsahc_gemv_partes);
// - GEMV: VALU para M = 1..4 (R = 1; R = 4 no up, com os grupos da wave encadeados, e, com M = 4, nos demais, em
//   anel de cargas de 3 passos), WMMA
//   BF16 para M = 5..64 com os S trechos de K da primitiva (S = 4 na entrada e no up, S = 8 no o_proj e no down)
//   refeitos em rodadas de 4 trechos pelas 4 waves, somados na mesma ordem acc0 + acc1 + … pela wave 0 (bits iguais
//   ao kernel de 32·S threads);
// - seleção top-512 do indexer em 128 threads (o radix e o desempate pelo menor id da primitiva; as chaves são lidas
//   da memória global a cada passada, sem os 48 KB de LDS do kernel de 1024 threads); com o teto do programa acima
//   de 12288 grupos (contexto de 262144 tokens: até 65536), os mapas de bits da publicação andam em janelas de
//   12288 grupos (executar_qsahc_selecionar_janelas), com os mesmos ids e contagem;
// - atenção parcial em bloco de linhas: uma tarefa faz uma faixa de partes de uma cabeça KV para um bloco de linhas
//   (as M linhas do MTP ou do bloco de prefill), as linhas seguidas sobre a mesma parte (a K/V da parte, quase a mesma
//   entre linhas vizinhas da sequência, é relida do L2/MALL);
// - combinação e normas HC com 256 threads virtuais sobre as 128 reais (qsa_combinar_cabeca<128>, hc_normar_ramo<·,128>).
//
// Leiaute fundido dos pesos (contrato F1/host, docs/PORTE-GFX1151-STUBS.md §9.qsahc): INT8 por canal (W8A16), escala
// FP32 por linha, num binding TipoDado::FP8 usado só como largura de 1 byte; QSA [q_gate | k | v | index] 13952 x 2560
// (Q e gate intercalados por cabeça), HC [down | inject] 324 x 10240 (no mixer final só o down, 320 x 10240), up
// 10240 x 320 com as linhas na ordem d*4 + r.
//
// LDS: arena LDS-UNICA (mk_lds_compart, 18.432 B) para a redução do WMMA (3·MT·1024 B), o Q e as probabilidades da
// atenção (12.288 B), o IQ (2 KB), os pesos da combinação (1 KB) e as somas das normas; FOLHA para o histograma e o
// prefixo da seleção. Nada novo na união: o core continua com 32.704 B.
//
// @package megakernel.native.gfx1151
// @llmdoc Incluído por operacoes.h depois do gdn_densa_w8a16.h, dentro de megakernel::operadores; as primitivas
//   (::megakernel::f3_qsahc) entram no topo do persistente.hip. A QSA é despachada por qsa_composto::validar/executar
//   (case CORPO 37); o HC por validar_tarefa/executar (qsahc_hc_forma antes dos corpos HC BF16). Nenhum resolvedor da
//   CADEIA (hcb_resolver, ld_moe_resolver, w1t) classifica GEMM CORPO 2 nem NORMA CORPO 1: essas tarefas chegam a
//   executar().
#pragma once

namespace q3 = ::megakernel::f3_qsahc;

/** CORPO da cadeia QSA W8A16 da F3 (faixa QSA, livre no U4). */
inline constexpr uint64_t QSAHC_CORPO_QSA = 37;
/** Linhas por linha de ativação dos buffers da cadeia (F3). */
inline constexpr uint64_t QSAHC_LINHAS_ENTRADA = uint64_t(q3::LINHAS_ENTRADA), QSAHC_Q = uint64_t(q3::CAB_Q) * q3::DIM,
    QSAHC_IQ = uint64_t(q3::CAB_IDX) * q3::DIM_IDX, QSAHC_RESIDUO = uint64_t(q3::HC) * q3::HIDDEN;
/** Elementos de uma página dos caches (K/V [16][2][256], raw [16][128], comprimidas [4][128]). */
inline constexpr uint64_t QSAHC_PAG_KV = uint64_t(q3::PAGINA) * q3::CAB_KV * q3::DIM,
    QSAHC_PAG_RAW = uint64_t(q3::PAGINA) * q3::DIM_IDX,
    QSAHC_PAG_COMP = uint64_t(q3::PAGINA / q3::COMPRESSAO) * q3::DIM_IDX;
static_assert(3u * 4u * 8u * 32u * 4u <= MK_LDS_COMPART_BYTES, "redução WMMA (MT = 4) na arena");
static_assert(sizeof(uint16_t) * q3::TILE * q3::DIM + 4u * q3::ONDAS_ATENCAO * q3::TILE * q3::TILE <= MK_LDS_COMPART_BYTES,
              "Q e P da atenção na arena");
static_assert(4u * (256u + 8u + 2u * q3::GRUPOS_SELECAO_MAX / 32u) <= LDS_FOLHA_BYTES,
              "histograma, prefixo e mapas de bits da seleção na FOLHA");
static_assert(4u * 4u * 256u <= MK_LDS_COMPART_BYTES, "histogramas privados por wave da seleção na arena");

/** Classe do GEMV W8A16 pela forma (N, K); HC_FINAL é o down do mixer final (hc_mix sem inject). */
enum class QhGemv : int { NENHUM = -1, QSA_ENTRADA = 0, QSA_SAIDA = 1, HC_BAIXO = 2, HC_CIMA = 3, HC_FINAL = 4 };

/**
 * Classe do GEMV pela forma.
 *
 * @param n linhas de peso
 * @param k entrada
 * @return QhGemv (NENHUM fora das 5 formas)
 * @llmdoc 13952 x 2560 entrada QSA, 2560 x 6144 o_proj, 324 x 10240 down+inject, 320 x 10240 down do mixer final
 *   (final_hc do alvo e mtp.final_hc, sem as 4 linhas do inject), 10240 x 320 up+mistura.
 */
__device__ inline QhGemv qh_gemv_classe(uint64_t n, uint64_t k) {
    if (n == uint64_t(q3::LINHAS_ENTRADA) && k == uint64_t(q3::HIDDEN)) return QhGemv::QSA_ENTRADA;
    if (n == uint64_t(q3::HIDDEN) && k == uint64_t(q3::DIM_ATENCAO)) return QhGemv::QSA_SAIDA;
    if (n == uint64_t(q3::LINHAS_HC_BAIXO) && k == uint64_t(q3::LINHAS_HC_CIMA)) return QhGemv::HC_BAIXO;
    if (n == uint64_t(q3::LOWRANK) && k == uint64_t(q3::LINHAS_HC_CIMA)) return QhGemv::HC_FINAL;
    if (n == uint64_t(q3::LINHAS_HC_CIMA) && k == uint64_t(q3::LOWRANK)) return QhGemv::HC_CIMA;
    return QhGemv::NENHUM;
}

/**
 * Endereço base de um binding (o ponteiro que as primitivas recebem: elas indexam o buffer inteiro).
 *
 * @param c configuração do runtime
 * @param a acesso
 * @return ponteiro do início do binding
 * @llmdoc Os contratos conferem que o span do acesso é o que a primitiva lê ou grava a partir dessa base.
 */
template <typename T>
__device__ __forceinline__ T* qh_base(const ConfigRuntime& c, const AcessoGPU& a) {
    return reinterpret_cast<T*>(c.vinculos[a.buffer].endereco);
}

/**
 * Elementos do binding de um acesso.
 *
 * @param c configuração do runtime
 * @param a acesso
 * @return elementos
 */
__device__ __forceinline__ uint64_t qh_elem(const ConfigRuntime& c, const AcessoGPU& a) {
    return c.vinculos[a.buffer].elementos;
}

/**
 * O acesso cobre o binding inteiro (início 0, quantidade = elementos), no modo e dtype pedidos.
 *
 * @param c configuração do runtime
 * @param a acesso
 * @param modo 1 ler, 2 gravar, 3 ler e gravar
 * @param dt tipo do binding
 * @return bool
 */
__device__ inline bool qh_inteiro(const ConfigRuntime& c, const AcessoGPU& a, uint32_t modo, TipoDado dt) {
    return a.buffer < c.nbuffers && gdn_span(c, a, modo, dt, c.vinculos[a.buffer].elementos) && !inicio(a);
}

/**
 * O acesso é um span [ini, ini + n) de um binding de exatamente elem elementos.
 *
 * @param c configuração do runtime
 * @param a acesso
 * @param modo 1, 2 ou 3
 * @param dt tipo
 * @param ini início em elementos
 * @param n quantidade
 * @param elem elementos do binding
 * @return bool
 */
__device__ inline bool qh_span(const ConfigRuntime& c, const AcessoGPU& a, uint32_t modo, TipoDado dt, uint64_t ini,
                               uint64_t n, uint64_t elem) {
    return gdn_span(c, a, modo, dt, n) && inicio(a) == ini && qh_elem(c, a) == elem;
}

/**
 * Contrato do cache `raw_key_cache` na preparação QSA: aceita tanto o banco completo do MKG1 quanto o anel circular
 * de `ANEL_RAW_TOKENS` (128 tokens, 32 KiB) sem exigir recompilação dos `.mkg1` em disco.
 *
 * @param c configuração do runtime
 * @param a acesso do `raw_key_cache` (`a[10]`)
 * @param elem_mkg1 elementos declarados pelo acesso no MKG1 (`pag * QSAHC_PAG_RAW`)
 * @return bool verdadeiro se o binding físico cobre o anel (ou o tamanho legado) com modo LER_GRAVAR e BF16
 * @llmdoc A indexação de `cache_raw` em `qsa_preparar_item` usa sempre `pos & ANEL_RAW_MASCARA`, de modo que ambos
 *   os tamanhos físicos são igualmente seguros e bit-exatos.
 */
__device__ inline bool qh_cache_raw(const ConfigRuntime& c, const AcessoGPU& a, uint64_t elem_mkg1) {
    if (a.buffer >= c.nbuffers) return false;
    const auto& b = c.vinculos[a.buffer];
    return a.modo == 3u && b.dtype == uint32_t(TipoDado::BF16) && b.endereco && !b.imutavel &&
           !inicio(a) && tamanho(a) == elem_mkg1 &&
           (b.elementos == elem_mkg1 || b.elementos == q3::ELEMENTOS_ANEL_RAW);
}

/**
 * Forma HC da cadeia W8A16 da F3: GEMM CORPO 2 com o peso num binding de 1 byte, ou NORMA CORPO 1 com o resíduo FP32.
 *
 * @param c configuração do runtime
 * @param t tarefa
 * @return bool a tarefa é do HC da F3 (o contrato decide se é aceita)
 * @llmdoc O HC BF16 de antes nunca tem peso FP8 (GEMM CORPO 2) nem resíduo F32 (NORMA CORPO 1, hyper_input BF16):
 *   testada antes dos contratos HC em validar_tarefa e antes dos corpos HC em executar.
 */
__device__ inline bool qsahc_hc_forma(const ConfigRuntime& c, const TarefaGPU& t) {
    const uint64_t corpo = parametro(c, t, Parametro::CORPO);
    const auto* a = c.acessos + t.acessos_inicio;
    if (corpo == 2 && t.opcode == uint32_t(Opcode::GEMM) && t.acessos_quantidade >= 3)
        return a[1].buffer < c.nbuffers && c.vinculos[a[1].buffer].dtype == uint32_t(TipoDado::FP8);
    if (corpo == 1 && t.opcode == uint32_t(Opcode::NORMA) && (t.acessos_quantidade == 3 || t.acessos_quantidade == 6))
        return a[0].buffer < c.nbuffers && c.vinculos[a[0].buffer].dtype == uint32_t(TipoDado::F32);
    return false;
}

/**
 * Contrato de um bloco de acessos do GEMV W8A16 (entrada QSA, o_proj, down+inject, down do mixer final, up+mistura):
 * a tarefa B1 inteira ou o bloco de uma vaga da forma por vagas.
 *
 * @param c configuração do runtime
 * @param t tarefa (inicio = primeira linha de peso e quantidade, múltiplos de 4: o up fecha os 4 ramos de uma
 *   dimensão na mesma wave; no WMMA a tarefa anda tiles de 16 a partir do início e as colunas de um tile não dependem
 *   umas das outras, então a partição não muda os bits; múltiplos de 16 evitam tile parcial)
 * @param cls classe da forma
 * @param a primeiro acesso do bloco (os acessos da tarefa B1 ou o bloco de uma vaga da forma por vagas)
 * @param nacessos acessos do bloco (tem de ser 3 + M, ou 4 + M no up)
 * @return bool forma e bindings conferem
 * @llmdoc Acessos: a0 x BF16 M·K inteiro (início 0, alinhado a 16 B); a1 peso INT8 (binding FP8) readonly N·K com o span
 *   das linhas, alinhado a 16 B; a2 escala F32 readonly [N] com o span. Saídas por linha r: F32 (r·N + início, q) na
 *   entrada e no o_proj; no down, BF16 silu (r·320 + início, q) com as linhas < 320, ou F32 logits do inject (r·4, 4)
 *   na tarefa das linhas 320..323; no down do mixer final (N = 320, sem inject), BF16 silu (r·320 + início, q) em
 *   todas as tarefas; no up, a3 normado BF16 [M][10240] inteiro e a[4+r] misturado BF16 (r·2560 + início/4, q/4).
 *   M = 1..64, blockDim 128. É o corpo do contrato B1 de antes da LOTE-PESOS-P2, com o bloco de acessos e a contagem
 *   vindos de quem chama (qh_contrato_gemv).
 */
__device__ bool qh_contrato_gemv_bloco(const ConfigRuntime& c, const TarefaGPU& t, QhGemv cls, const AcessoGPU* a,
                                       uint32_t nacessos) {
    const uint64_t m = parametro(c, t, Parametro::M), n = parametro(c, t, Parametro::N), k = parametro(c, t, Parametro::K);
    const uint64_t ini = t.inicio, q = t.quantidade;
    const bool cima = cls == QhGemv::HC_CIMA;
    if (cls == QhGemv::NENHUM || t.opcode != uint32_t(Opcode::GEMM) || parametro(c, t, Parametro::FP8) || !m || m > 64 ||
        blockDim.x != 128u || !q || ini % 4 || q % 4 || ini + q > n || nacessos != (cima ? 4 : 3) + m)
        return false;
    if (cls == QhGemv::HC_BAIXO && !(ini + q <= uint64_t(q3::LOWRANK) || (ini == uint64_t(q3::LOWRANK) && q == uint64_t(q3::HC))))
        return false;
    if (!qh_span(c, a[0], 1, TipoDado::BF16, 0, m * k, m * k) || (c.vinculos[a[0].buffer].endereco & 15u) ||
        !qh_span(c, a[1], 1, TipoDado::FP8, ini * k, q * k, n * k) || c.vinculos[a[1].buffer].imutavel != 1 ||
        (c.vinculos[a[1].buffer].endereco & 15u) ||
        !qh_span(c, a[2], 1, TipoDado::F32, ini, q, n) || c.vinculos[a[2].buffer].imutavel != 1)
        return false;
    const uint32_t s0 = cima ? 4u : 3u;
    if (cima && !qh_span(c, a[3], 1, TipoDado::BF16, 0, m * QSAHC_RESIDUO, m * QSAHC_RESIDUO)) return false;
    for (uint64_t r = 0; r < m; ++r) {
        const auto& o = a[s0 + r];
        if (o.buffer != a[s0].buffer) return false;
        bool ok;
        if (cima) ok = qh_span(c, o, 2, TipoDado::BF16, r * q3::HIDDEN + ini / 4, q / 4, m * q3::HIDDEN);
        else if ((cls == QhGemv::HC_BAIXO && ini < uint64_t(q3::LOWRANK)) || cls == QhGemv::HC_FINAL)
            ok = qh_span(c, o, 2, TipoDado::BF16, r * q3::LOWRANK + ini, q, m * q3::LOWRANK);
        else if (cls == QhGemv::HC_BAIXO) ok = qh_span(c, o, 2, TipoDado::F32, r * q3::HC, q3::HC, m * q3::HC);
        else ok = qh_span(c, o, 2, TipoDado::F32, r * n + ini, q, m * n);
        if (!ok) return false;
    }
    const uint32_t s = a[s0].buffer;
    return s != a[0].buffer && s != a[1].buffer && s != a[2].buffer && (!cima || s != a[3].buffer);
}

/**
 * Partes da forma por vagas do GEMV W8A16 (LOTE-PESOS-P2 / B7.3): M = 4 e acessos = V · (3 + M), ou V · (4 + M) no up,
 * com V ∈ {2, 3, 4}.
 *
 * @param c configuração do runtime
 * @param t tarefa
 * @param cls classe da forma
 * @return uint32_t V (2, 3 ou 4) na forma por vagas; 0 em qualquer outra forma (a tarefa B1 tem um bloco só)
 * @llmdoc Forma por vagas: os acessos são V blocos iguais aos da tarefa B1 de cada vaga, na ordem das vagas, sobre a
 *   mesma faixa de linhas do peso (qh_contrato_gemv confere cada bloco e a igualdade do peso e da escala).
 */
__device__ inline uint32_t qh_gemv_partes(const ConfigRuntime& c, const TarefaGPU& t, QhGemv cls) {
    const uint32_t bloco = (cls == QhGemv::HC_CIMA ? 4u : 3u) + 4u;
    if ((t.acessos_quantidade != 2u * bloco && t.acessos_quantidade != 3u * bloco &&
         t.acessos_quantidade != 4u * bloco) ||
        parametro(c, t, Parametro::M) != 4u)
        return 0;
    return t.acessos_quantidade / bloco;
}

/**
 * Contrato do GEMV W8A16: a tarefa B1 (um bloco de 3 + M, ou 4 + M no up) ou a forma por vagas (qh_gemv_partes).
 *
 * @param c configuração do runtime
 * @param t tarefa
 * @param cls classe da forma
 * @return bool forma e bindings conferem
 * @llmdoc B1: qh_contrato_gemv_bloco sobre os acessos da tarefa, como antes. Forma por vagas (LOTE-PESOS-P2): cada bloco
 *   passa pelo contrato do bloco; o peso (a1) e a escala (a2) de todo bloco são o binding, o início e a quantidade do
 *   bloco da primeira vaga; a saída de cada vaga não é o buffer nem cruza a memória da entrada (x, e o normado no up)
 *   ou da saída de outra vaga. A conta de cada (linha, m) é a do B1 em todos os blocos (qh_gemv_valu_anel_partes e
 *   qh_cima_valu_partes).
 */
__device__ bool qh_contrato_gemv(const ConfigRuntime& c, const TarefaGPU& t, QhGemv cls) {
    const auto* a = c.acessos + t.acessos_inicio;
    const uint32_t partes = qh_gemv_partes(c, t, cls);
    if (!partes) return qh_contrato_gemv_bloco(c, t, cls, a, t.acessos_quantidade);
    const bool cima = cls == QhGemv::HC_CIMA;
    const uint32_t bloco = (cima ? 4u : 3u) + 4u, s0 = cima ? 4u : 3u;
    for (uint32_t v = 0; v < partes; ++v) {
        const AcessoGPU* b = a + v * bloco;
        if (!qh_contrato_gemv_bloco(c, t, cls, b, bloco)) return false;
        for (uint32_t i = 1; i <= 2; ++i)
            if (b[i].buffer != a[i].buffer || b[i].inicio_lo != a[i].inicio_lo || b[i].inicio_hi != a[i].inicio_hi ||
                b[i].quantidade_lo != a[i].quantidade_lo || b[i].quantidade_hi != a[i].quantidade_hi)
                return false;
    }
    // Cruzamento entre vagas só depois de todos os blocos aceitos: os índices de buffer de todo bloco já estão abaixo
    // de nbuffers quando c.vinculos é indexado por eles.
    for (uint32_t v = 0; v < partes; ++v) {
        const AcessoGPU* b = a + v * bloco;
        for (uint32_t u = 0; u < partes; ++u) {
            if (u == v) continue;
            const AcessoGPU* o = a + u * bloco;
            const uint32_t s = b[s0].buffer;
            if (s == o[s0].buffer || s == o[0].buffer || gdn_vinculos_cruzam(c, s, o[s0].buffer) ||
                gdn_vinculos_cruzam(c, s, o[0].buffer) ||
                (cima && (s == o[3].buffer || gdn_vinculos_cruzam(c, s, o[3].buffer))))
                return false;
        }
    }
    return true;
}

/**
 * Ponteiro uniforme (readfirstlane das duas metades).
 *
 * @param p ponteiro (o mesmo em todas as lanes)
 * @return o mesmo ponteiro, em SGPR
 * @llmdoc Os argumentos (c, t) de um corpo noinline chegam em VGPR e tudo o que se lê por eles fica divergente para o
 *   compilador; refeito uniforme, o que no kernel isolado é kernarg (SGPR) volta a SGPR e não ocupa VGPR do corpo.
 */
template <typename T>
__device__ __forceinline__ T* qh_uni(T* p) {
    const uint64_t a = reinterpret_cast<uint64_t>(p);
    return reinterpret_cast<T*>(uint64_t(uint32_t(__builtin_amdgcn_readfirstlane(uint32_t(a)))) |
                                (uint64_t(uint32_t(__builtin_amdgcn_readfirstlane(uint32_t(a >> 32)))) << 32));
}

/**
 * Inteiro uniforme (readfirstlane).
 *
 * @param v valor (o mesmo em todas as lanes)
 * @return v em SGPR
 */
__device__ __forceinline__ int qh_uni(int v) { return __builtin_amdgcn_readfirstlane(v); }

/**
 * Parâmetros do GEMV da primitiva a partir dos acessos da tarefa (contrato qh_contrato_gemv), uniformes.
 *
 * @param c configuração do runtime
 * @param t tarefa
 * @param bloco deslocamento, em acessos, do bloco lido (0 na tarefa B1; v·(3 + M), ou v·(4 + M) no up, para a vaga v
 *   da forma por vagas da LOTE-PESOS-P2)
 * @return q3::ParamGemv com as bases dos bindings, M, N e K
 * @llmdoc Saída por classe: F32 em a3 (entrada, o_proj e logits do inject), BF16 em a3 (silu do down, com ou sem
 *   inject) ou em a4 com o normado em a3 (up+mistura). Com bloco = 0 as expressões são as de antes da LOTE-PESOS-P2.
 */
__device__ __forceinline__ q3::ParamGemv qh_param_gemv(const ConfigRuntime& c, const TarefaGPU& t, uint32_t bloco = 0) {
    const auto* a = c.acessos + t.acessos_inicio + bloco;
    q3::ParamGemv p{};
    p.n = qh_uni(int(parametro(c, t, Parametro::N)));
    p.k = qh_uni(int(parametro(c, t, Parametro::K)));
    p.m = qh_uni(int(parametro(c, t, Parametro::M)));
    p.peso = qh_uni(qh_base<const int8_t>(c, a[1]));
    p.escala = qh_uni(qh_base<const float>(c, a[2]));
    p.x = qh_uni(qh_base<const uint16_t>(c, a[0]));
    // cada campo por seleção, sem gravação condicional em campos diferentes (ela tiraria o struct dos registradores)
    const QhGemv cls = qh_gemv_classe(uint64_t(p.n), uint64_t(p.k));
    const bool cima = cls == QhGemv::HC_CIMA,
               silu = (cls == QhGemv::HC_BAIXO && t.inicio < uint32_t(q3::LOWRANK)) || cls == QhGemv::HC_FINAL;
    const uint64_t s3 = uint64_t(qh_uni(qh_base<uint8_t>(c, a[3])));
    const uint64_t s4 = uint64_t(qh_uni(qh_base<uint8_t>(c, a[cima ? 4 : 3])));
    p.aux = reinterpret_cast<const uint16_t*>(cima ? s3 : 0);
    p.saida_bf16 = reinterpret_cast<uint16_t*>(cima ? s4 : silu ? s3 : 0);
    p.saida_f32 = reinterpret_cast<float*>(cima || silu ? 0 : s3);
    return p;
}

/**
 * GEMV VALU (M = 1..3) da tarefa: laço das linhas da wave pela gemv_w8a16_onda da F3; a wave w faz as linhas
 * início + w·R, + 4R, ...
 *
 * @tparam M linhas de ativação
 * @tparam R linhas por wave
 * @tparam MODO q3::ModoGemv
 * @param c configuração do runtime
 * @param t tarefa (qh_contrato_gemv)
 * @return void
 * @llmdoc Sem LDS nem barreira: a conta de cada linha é da wave, como no kernel de 8 waves. Os parâmetros
 *   (qh_param_gemv) são montados uma vez por wave e tarefa, antes do laço. M = 4 vai pelo anel (qh_gemv_valu_anel) e o
 *   up+mistura do HC pela qh_cima_valu.
 */
template <int M, int R, int MODO>
__device__ __noinline__ void qh_gemv_valu(const ConfigRuntime& c, const TarefaGPU& t) {
    const int ini = qh_uni(int(t.inicio)), lim = qh_uni(int(t.inicio + t.quantidade));
    const q3::ParamGemv p = qh_param_gemv(c, t);
    #pragma unroll 1
    for (int l = ini + int(threadIdx.x >> 5) * R; l < lim; l += 4 * R) q3::gemv_w8a16_onda<M, R, MODO>(p, l, lim);
}

/** Linhas por wave e linhas de ativação do anel do GEMV VALU com M = 4 (qh_gemv_valu_anel). */
inline constexpr int QH_ANEL_R = 4, QH_ANEL_M = 4;

/**
 * Cargas de um passo do anel do GEMV VALU com M = 4: o pedaço de 512 B de K das 4 linhas do bloco, as 4 ativações do
 * mesmo pedaço e a escala da linha (lane % 4) do bloco.
 *
 * @llmdoc Um passo = (bloco de 4 linhas da wave, pedaço p de 512 B). A escala vem no passo para o epílogo do bloco não
 *   esperar uma carga emitida depois das cargas em voo (o vmcnt do gfx11 conta em ordem): na gemv_w8a16_onda ela é
 *   pedida depois da soma_wave32, uma ida à memória a mais por bloco.
 */
struct QhAnelPasso {
    q3::v4u w[QH_ANEL_R];        ///< 16 INT8 do pedaço, linha r (não temporal, como na primitiva)
    q3::v4u x[QH_ANEL_M][2];     ///< 16 BF16 do pedaço, ativação m (duas cargas de 16 B)
    float escala;                ///< escala da linha l0 + lane % 4 do bloco
};

/**
 * GEMV VALU com M = 4 (verify do MTP) em anel de cargas: cada wave anda os blocos de 4 linhas da tarefa com passo 16
 * e, em cada bloco, os K/512 pedaços de K; o passo s (bloco s / P, pedaço s % P) tem as suas cargas emitidas D − 1
 * passos antes do consumo.
 *
 * @tparam MODO q3::ModoGemv (GEMV_F32: entrada e o_proj da QSA; GEMV_HC_BAIXO: down+inject e down do mixer final)
 * @tparam K largura da entrada (múltiplo de 512: 2560 na entrada, 6144 no o_proj, 10240 nos dois down)
 * @tparam D passos no anel (D − 1 em voo durante o consumo)
 * @param c configuração do runtime
 * @param t tarefa (qh_contrato_gemv)
 * @return void
 * @llmdoc Causa (ISA do HSACO-COMBINADO-r3, gemv_w8a16_onda<4, 4, GEMV_HC_BAIXO> chamada por grupo de 4 linhas):
 *   em cada volta a wave pedia a ativação do pedaço c, esperava o peso de c (a cópia w = w_prox prende o vmcnt), só
 *   então pedia o peso de c + 32 e esperava a ativação: um passo de peso em voo (2 KB por wave) e uma ida à DRAM
 *   exposta por volta. No down do HC (21 tarefas de 16 linhas, K = 10240) são 20 voltas em série por tarefa, no
 *   caminho crítico de cada mistura; na entrada da QSA cada grupo de 4 linhas (11 por wave) recomeçava frio, com 5
 *   voltas. Aqui, como na densa da GDN (executar_gdn_densa_w8a16_anel), as cargas de cada passo (4 pesos não
 *   temporais, 8 ativações e a escala) saem juntas D − 1 passos antes do consumo, num laço desenrolado de D em D
 *   (papel fixo de cada buffer), e o anel atravessa os blocos da wave sem esvaziar. Ativação e peso no mesmo anel
 *   porque o vmcnt conta em ordem. Passos além do último (o laço anda de D em D) carregam o último passo de novo e não
 *   gravam: o bloco deles começa em linha ≥ lim. Cercas de agendamento como na densa da GDN.
 *   Bits iguais à gemv_w8a16_onda<4, 4, MODO> (e à <4, 1, MODO> de antes da correção 8): com R·M ≥ 4 o NA dela é 1,
 *   então cada acumulador (linha, m) começa em +0 e recebe as mesmas fmaf(peso, ativação, acc) na mesma ordem
 *   (pedaço crescente da lane, elemento j = 4q + e crescente, INT8 por (int32 << (24 − 8e)) >> 24, BF16 como na
 *   bf16x8_para_f32), depois a mesma soma_wave32 e o mesmo epílogo (gemv_w8a16_epilogo, escala[linha] tirada do
 *   registrador da lane r); só mudam a ordem entre acumuladores diferentes e QUANDO cada operando chega. As linhas
 *   além do fim repetem a última (lidas, não gravadas), como na primitiva. Sem LDS nem barreira.
 *   LOTE-PESOS-P2: o corpo fica em qh_gemv_valu_anel_corpo, chamado por esta função (primeira linha início + onda·R,
 *   passo 4R) e por qh_gemv_valu_anel_partes (uma vaga por onda).
 */
template <int MODO, int K, int D>
__device__ __noinline__ void qh_gemv_valu_anel(const ConfigRuntime& c, const TarefaGPU& t);

/**
 * Corpo do anel do GEMV VALU com M = 4 de uma wave: os blocos de 4 linhas l_onda, l_onda + passo, ... abaixo de lim e,
 * em cada bloco, os K/512 pedaços de K, com as cargas D − 1 passos à frente do consumo.
 *
 * @tparam MODO q3::ModoGemv
 * @tparam K largura da entrada (múltiplo de 512)
 * @tparam D passos no anel
 * @tparam NT carga não temporal do peso (verdadeiro no B1; falso na forma por vagas, que deixa o peso no cache)
 * @param p parâmetros uniformes (qh_param_gemv do bloco da vaga)
 * @param lane lane da wave
 * @param lim fim (exclusivo) das linhas da tarefa
 * @param l_onda primeira linha do bloco 0 da wave
 * @param passo distância entre blocos seguidos da wave (4R no B1; R ou 2R na forma por vagas)
 * @return void
 * @llmdoc O texto é o do qh_gemv_valu_anel de antes da LOTE-PESOS-P2, com 4·R trocado por `passo` na contagem dos
 *   blocos e no l0 de carregar e consumir. A cadeia de cada (linha, m) — acc[r][m] = +0 no pedaço 0, fmaf com
 *   j = 0..15 e pedaço crescente, soma_wave32 e gemv_w8a16_epilogo — não usa l_onda nem passo: eles só escolhem QUAIS
 *   linhas a wave percorre.
 */
template <int MODO, int K, int D, bool NT = true>
__device__ __forceinline__ void qh_gemv_valu_anel_corpo(const q3::ParamGemv& p, int lane, int lim, int l_onda, int passo) {
    constexpr int R = QH_ANEL_R, M = QH_ANEL_M, P = K / 512;
    static_assert(K % 512 == 0 && D >= 2, "anel do GEMV VALU: K múltiplo de 512, D ≥ 2");
    const int blocos = l_onda < lim ? (lim - l_onda + passo - 1) / passo : 0;
    const int passos = blocos * P;
    if (!passos) return;
    // Cargas do passo s (s ≥ passos repete o último: endereço válido, nada gravado).
    auto carregar = [&](QhAnelPasso& q, int s) __attribute__((always_inline)) {
        const int sc = s < passos ? s : passos - 1;
        const int b = sc / P, pd = sc - b * P, l0 = l_onda + passo * b;
        #pragma unroll
        for (int r = 0; r < R; ++r) {
            const int8_t* linha = p.peso + size_t(min(l0 + r, lim - 1)) * K;
            q.w[r] = q3::carregar_peso<NT>(reinterpret_cast<const q3::v4u*>(linha) + pd * 32 + lane);
        }
        #pragma unroll
        for (int m = 0; m < M; ++m) {
            const q3::v4u* px = reinterpret_cast<const q3::v4u*>(p.x + size_t(m) * K) + 2 * (pd * 32 + lane);
            q.x[m][0] = px[0];
            q.x[m][1] = px[1];
        }
        q.escala = p.escala[min(l0 + (lane & (R - 1)), lim - 1)];
    };
    float acc[R][M];
    // Consumo do passo s: as fmaf do pedaço pd do bloco b na ordem da primitiva; no último pedaço, o epílogo do bloco.
    auto consumir = [&](const QhAnelPasso& q, int s) __attribute__((always_inline)) {
        const int b = s / P, pd = s - b * P, l0 = l_onda + passo * b;
        if (pd == 0) {
            #pragma unroll
            for (int r = 0; r < R; ++r)
                #pragma unroll
                for (int m = 0; m < M; ++m) acc[r][m] = 0.0f;
        }
        #pragma unroll
        for (int j = 0; j < 16; ++j) {
            float xf[M];
            #pragma unroll
            for (int m = 0; m < M; ++m) {
                const uint32_t d = q.x[m][j >> 3][(j >> 1) & 3];
                xf[m] = (j & 1) ? __uint_as_float(d & 0xffff0000u) : __uint_as_float(d << 16);
            }
            #pragma unroll
            for (int r = 0; r < R; ++r) {
                const float f = float(int32_t(uint32_t(q.w[r][j >> 2]) << (24 - 8 * (j & 3))) >> 24);
                #pragma unroll
                for (int m = 0; m < M; ++m) acc[r][m] = fmaf(f, xf[m], acc[r][m]);
            }
        }
        if (pd == P - 1) {
            float soma[R][M];
            #pragma unroll
            for (int r = 0; r < R; ++r)
                #pragma unroll
                for (int m = 0; m < M; ++m) soma[r][m] = q3::soma_wave32(acc[r][m]);
            if (lane == 0 && l0 < lim)
                q3::gemv_w8a16_epilogo<M, R, MODO>(p, l0, lim, soma, [&](int r, int) {
                    return __int_as_float(__builtin_amdgcn_readlane(__float_as_int(q.escala), r));
                });
        }
    };
    QhAnelPasso q[D];
    // Ordem de emissão fixa por passo (prólogo e laço), como na densa da GDN: sem a cerca o prólogo misturava as
    // cargas dos passos e a junção prólogo/volta herdava uma espera por quase tudo no topo de cada volta.
    #pragma unroll
    for (int d = 0; d + 1 < D; ++d) {
        carregar(q[d], d);
        __builtin_amdgcn_sched_barrier(0);
    }
    #pragma unroll 1
    for (int s0 = 0; s0 < passos; s0 += D) {
        #pragma unroll
        for (int d = 0; d < D; ++d) {
            carregar(q[(d + D - 1) % D], s0 + d + D - 1);
            // as cargas do passo s + D − 1 saem antes da primeira espera do passo s (nada da conta sobe acima delas)
            __builtin_amdgcn_sched_barrier(0);
            consumir(q[d], s0 + d);
            __builtin_amdgcn_sched_barrier(0);
        }
    }
}

/**
 * Definição do anel B1 declarado acima (documentação completa na declaração): parâmetros da tarefa, primeira linha
 * início + onda·R e passo 4R entre os blocos da wave.
 *
 * @tparam MODO q3::ModoGemv @tparam K largura da entrada @tparam D passos no anel
 * @param c configuração do runtime
 * @param t tarefa (qh_contrato_gemv, forma B1)
 * @return void
 * @llmdoc As mesmas expressões, na mesma ordem, que a função tinha antes de o corpo ir para qh_gemv_valu_anel_corpo.
 */
template <int MODO, int K, int D>
__device__ __noinline__ void qh_gemv_valu_anel(const ConfigRuntime& c, const TarefaGPU& t) {
    constexpr int R = QH_ANEL_R;
    const q3::ParamGemv p = qh_param_gemv(c, t);
    const int lane = int(threadIdx.x & 31u);
    const int lim = qh_uni(int(t.inicio + t.quantidade));
    const int l_onda = qh_uni(int(t.inicio)) + qh_uni(int(threadIdx.x >> 5)) * R;  // primeira linha do bloco 0
    qh_gemv_valu_anel_corpo<MODO, K, D>(p, lane, lim, l_onda, 4 * R);
}

/**
 * GEMV VALU com M = 4 em anel na forma por vagas (LOTE-PESOS-P2): as ondas da CTA repartidas entre as V vagas, cada
 * uma com o corpo do anel do B1 sobre os parâmetros da sua vaga.
 *
 * @tparam MODO q3::ModoGemv (GEMV_F32: entrada e o_proj da QSA; GEMV_HC_BAIXO: down+inject e down do mixer final)
 * @tparam K largura da entrada (múltiplo de 512)
 * @tparam D passos no anel
 * @param c configuração do runtime
 * @param t tarefa (qh_contrato_gemv na forma por vagas)
 * @param partes V = 2 ou 4 (qh_gemv_partes)
 * @return void
 * @llmdoc Vaga → onda por onda_da_vaga_lote; parâmetros da vaga v por qh_param_gemv(c, t, v·(3 + M)): x = a[v·7],
 *   peso e escala do bloco v (iguais aos do bloco 0 pelo contrato), saída = a[v·7 + 3]. Com V = 4 a onda percorre todas
 *   as linhas da faixa (primeira linha início, passo R = 4); com V = 2, as linhas início + sub·R com passo 2R. A conta
 *   de cada (linha, m) é a do B1 (qh_gemv_valu_anel_corpo), e as ondas da CTA leem o mesmo pedaço de peso no mesmo WGP;
 *   o peso sai por carga comum (não temporal desligada), para que as ondas o reaproveitem no cache.
 */
template <int MODO, int K, int D>
__device__ __noinline__ void qh_gemv_valu_anel_partes(const ConfigRuntime& c, const TarefaGPU& t, uint32_t partes) {
    constexpr int R = QH_ANEL_R, M = QH_ANEL_M;
    int por_vaga, vaga, sub;
    onda_da_vaga_lote(partes, por_vaga, vaga, sub);
    if (vaga >= int(partes)) return;
    const q3::ParamGemv p = qh_param_gemv(c, t, uint32_t(vaga) * uint32_t(3 + M));
    const int lane = int(threadIdx.x & 31u);
    const int lim = qh_uni(int(t.inicio + t.quantidade));
    const int l_onda = qh_uni(int(t.inicio)) + sub * R;
    qh_gemv_valu_anel_corpo<MODO, K, D, false>(p, lane, lim, l_onda, por_vaga * R);
}

/**
 * Uma rodada do GEMV WMMA num tile de 16 linhas: os trechos 4j .. 4j+3 de K da primitiva pelas 4 waves.
 *
 * @tparam MT tiles de ativação
 * @tparam S trechos de K do kernel isolado (múltiplo de 4)
 * @tparam U uint4 de peso por lane e iteração
 * @tparam MODO q3::ModoGemv
 * @param c configuração do runtime
 * @param t tarefa (qh_contrato_gemv)
 * @param nb primeira linha do tile
 * @param j rodada (0 .. S/4 − 1)
 * @return void
 * @llmdoc Na rodada j a wave w calcula o trecho 4j + w; as waves 1..3 deixam o acumulador na arena e a wave 0 soma,
 *   na ordem dos trechos, o seu e os três da arena ao total (o total da 1ª rodada começa no trecho 0, sem somar a
 *   zero): acc0 + acc1 + … + acc(S−1), a mesma sequência de somas FP32 do kernel de S waves. Entre rodadas o total
 *   fica na 4ª região da arena (só a wave 0 o lê e grava), para o corpo ter os VGPR de um acumulador só, como o
 *   kernel isolado. Depois a wave 0 aplica o epílogo da primitiva. Duas barreiras por rodada.
 */
template <int MT, int S, int U, int MODO>
__device__ __noinline__ void qh_gemv_wmma_rodada(const ConfigRuntime& c, const TarefaGPU& t, int nb, int j) {
    constexpr int ACC = MT * 8;
    static_assert(4 * ACC * 32 * 4 <= int(MK_LDS_COMPART_BYTES), "3 acumuladores e o total na arena");
    const q3::ParamGemv p = qh_param_gemv(c, t);
    const int lim = qh_uni(int(t.inicio + t.quantidade));
    nb = qh_uni(nb);
    j = qh_uni(j);
    float* red = reinterpret_cast<float*>(mk_lds_compart);
    const int lane = int(threadIdx.x & 31u), onda = int(threadIdx.x >> 5);
    const int passos = p.k / (32 * U);
    const int tr = 4 * j + onda;
    q3::v8f acc[1][MT];
    q3::gemv_wmma_trecho<MT, 1, U>(p, nb, lim, (tr * passos) / S, ((tr + 1) * passos) / S, acc);
    if (onda > 0) {
        #pragma unroll
        for (int b = 0; b < MT; ++b)
            #pragma unroll
            for (int v = 0; v < 8; ++v) red[((onda - 1) * ACC + b * 8 + v) * 32 + lane] = acc[0][b][v];
    }
    __syncthreads();
    if (onda == 0) {
        #pragma unroll
        for (int b = 0; b < MT; ++b)
            #pragma unroll
            for (int v = 0; v < 8; ++v) {
                float x = j ? red[(3 * ACC + b * 8 + v) * 32 + lane] + acc[0][b][v] : acc[0][b][v];
                #pragma unroll
                for (int w = 0; w < 3; ++w) x += red[(w * ACC + b * 8 + v) * 32 + lane];
                acc[0][b][v] = x;
                if (j + 1 < S / 4) red[(3 * ACC + b * 8 + v) * 32 + lane] = x;
            }
        if (j + 1 == S / 4) q3::gemv_wmma_epilogo<MT, 1, MODO>(p, nb, lim, acc);
    }
    __syncthreads();
}

/**
 * GEMV WMMA (M = 5..64) da tarefa: os tiles de 16 linhas em sequência, cada um em S/4 rodadas (qh_gemv_wmma_rodada).
 *
 * @tparam MT tiles de ativação
 * @tparam S trechos de K do kernel isolado
 * @tparam U uint4 de peso por lane e iteração
 * @tparam MODO q3::ModoGemv
 * @param c configuração do runtime
 * @param t tarefa (qh_contrato_gemv)
 * @return void
 * @llmdoc A rodada é uma chamada própria: o laço de tiles não leva para dentro dela endereços içados (com o laço
 *   em linha o corpo passava dos 184 VGPR sem salvamento e pagava a gravação dos registradores preservados).
 */
template <int MT, int S, int U, int MODO>
__device__ __noinline__ void qh_gemv_wmma(const ConfigRuntime& c, const TarefaGPU& t) {
    static_assert(S % 4 == 0, "rodadas inteiras de 4 trechos");
    const int ini = qh_uni(int(t.inicio)), lim = qh_uni(int(t.inicio + t.quantidade));
    #pragma unroll 1
    for (int nb = ini; nb < lim; nb += q3::TILE)
        #pragma unroll 1
        for (int j = 0; j < S / 4; ++j) qh_gemv_wmma_rodada<MT, S, U, MODO>(c, t, nb, j);
}

/**
 * GEMV WMMA pelo número de tiles de ativação (MT = 1..4).
 *
 * @tparam S trechos de K
 * @tparam U uint4 por lane e iteração
 * @tparam MODO q3::ModoGemv
 * @param c configuração do runtime
 * @param t tarefa
 * @param mt tiles de ativação
 * @return void
 */
template <int S, int U, int MODO>
__device__ inline void qh_gemv_wmma_mt(const ConfigRuntime& c, const TarefaGPU& t, int mt) {
    switch (mt) {
    case 1: qh_gemv_wmma<1, S, U, MODO>(c, t); return;
    case 2: qh_gemv_wmma<2, S, U, MODO>(c, t); return;
    case 3: qh_gemv_wmma<3, S, U, MODO>(c, t); return;
    default: qh_gemv_wmma<4, S, U, MODO>(c, t); return;
    }
}

/**
 * GEMV VALU pelo M (1..4).
 *
 * @tparam R linhas por wave com M = 1..3
 * @tparam MODO q3::ModoGemv
 * @tparam K largura da entrada da classe (a do anel com M = 4)
 * @param c configuração do runtime
 * @param t tarefa
 * @param m linhas de ativação
 * @return void
 * @llmdoc M = 4 vai pelo anel de 3 passos (qh_gemv_valu_anel, 4 linhas por wave): com M = 4 a primitiva usa NA = 1
 *   acumulador por (linha, m) com qualquer R (R·M ≥ 4), então nem o R nem o anel mudam a ordem de soma de nenhuma
 *   linha. Com M = 1..3 o NA depende do R, e o R desses M fica o de antes.
 */
template <int R, int MODO, int K>
__device__ inline void qh_gemv_valu_m(const ConfigRuntime& c, const TarefaGPU& t, int m) {
    switch (m) {
    case 1: qh_gemv_valu<1, R, MODO>(c, t); return;
    case 2: qh_gemv_valu<2, R, MODO>(c, t); return;
    case 3: qh_gemv_valu<3, R, MODO>(c, t); return;
    default: qh_gemv_valu_anel<MODO, K, 3>(c, t); return;
    }
}

/** Pedaços de 16 bytes de uma linha do up+mistura (K = 320): 20 lanes da wave, uma volta só. */
inline constexpr int QH_CIMA_PEDACOS = q3::LOWRANK / 16;
static_assert(QH_CIMA_PEDACOS <= 32, "o up+mistura cabe numa volta da wave");

/**
 * Operandos de um grupo de 4 linhas (os 4 ramos de uma dimensão d) do up+mistura VALU, já pedidos à memória.
 *
 * @llmdoc w = pedaço de 16 bytes da lane em cada linha (zero nas lanes ≥ 20). A escala e o normado do epílogo são
 *   uniformes na wave e só a lane 0 os usa; por isso vêm espalhados nas lanes, um VGPR cada (como a escala do anel,
 *   QhAnelPasso): escala da linha l + (lane % 4) e normado (m, r) na lane 4m + r, lidos pelo epílogo com readlane.
 *   Com um VGPR por valor uniforme (4 escalas e 4M normados) o grupo ocupava 4M + 4 VGPRs a mais e pedia 4M + 4
 *   cargas de VMEM por grupo em vez de 2.
 */
struct QhCimaGrupo {
    q3::v4u w[4];
    float escala;
    uint32_t normado;
};

/**
 * Pede à memória os operandos do grupo das linhas l .. l+3 (peso, escala e normado do epílogo).
 *
 * @tparam M linhas de ativação
 * @param p parâmetros uniformes (qh_param_gemv)
 * @param l primeira linha do grupo (múltiplo de 4, < lim)
 * @param lim fim (exclusivo) das linhas da tarefa
 * @param lane lane da wave
 * @return QhCimaGrupo com as cargas em voo
 * @llmdoc As mesmas posições que a gemv_w8a16_onda<M, 4, GEMV_HC_CIMA> lê: peso da linha min(l + r, lim − 1), pedaço
 *   lane, não temporal; escala[min(l + r, lim − 1)] na lane r (r = lane % 4); normado[m][r·2560 + l/4] na lane
 *   4m + r (as lanes ≥ 4M repetem o endereço da lane 0, sem uso). Só a ordem no tempo muda: o epílogo da primitiva
 *   pede a escala e o normado depois da soma_wave32 (uma volta à memória a mais por grupo). As duas cargas
 *   espalhadas saem depois das 4 do peso: o vmcnt conta em ordem e o epílogo, que as espera, vem depois das FMAs.
 */
template <int M, bool NT = true>
__device__ __forceinline__ QhCimaGrupo qh_cima_pedir(const q3::ParamGemv& p, int l, int lim, int lane) {
    static_assert(4 * M <= 32, "um normado (m, r) por lane da wave");
    QhCimaGrupo g;
    const int d = l >> 2;
    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        const int linha = min(l + r, lim - 1);
        g.w[r] = lane < QH_CIMA_PEDACOS
                     ? q3::carregar_peso<NT>(reinterpret_cast<const q3::v4u*>(p.peso + size_t(linha) * q3::LOWRANK) + lane)
                     : q3::v4u{0u, 0u, 0u, 0u};
    }
    g.escala = p.escala[min(l + (lane & 3), lim - 1)];
    const int k = lane < 4 * M ? lane : 0;
    g.normado = p.aux[size_t(k >> 2) * q3::LINHAS_HC_CIMA + (k & 3) * q3::HIDDEN + d];
    return g;
}

/**
 * Conta de um grupo do up+mistura VALU: FMAs da lane, soma_wave32 e epílogo da mistura na lane 0.
 *
 * @tparam M linhas de ativação
 * @param p parâmetros uniformes (qh_param_gemv)
 * @param g operandos do grupo (qh_cima_pedir)
 * @param xp ativação silu BF16 da lane, empacotada (8 dwords por linha de ativação: 16 BF16 do pedaço lane)
 * @param l primeira linha do grupo
 * @param lim fim (exclusivo) das linhas da tarefa
 * @param lane lane da wave
 * @return void
 * @llmdoc Bits iguais à gemv_w8a16_onda<M, 4, GEMV_HC_CIMA> (R·M ≥ 4, NA = 1): por (r, m) uma cadeia só de fmaf
 *   a partir de 0, na ordem j = 4q + e = 0..15, com o INT8 estendido por (int32 << (24 − 8e)) >> 24 e o BF16 da
 *   ativação desempacotado como em bf16x8_para_f32 (exato); lanes ≥ 20 entram com 0 na soma_wave32. O laço anda j por
 *   fora e (r, m) por dentro, como o consumo do anel (qh_gemv_valu_anel): cada cadeia (r, m) recebe as mesmas fmaf na
 *   mesma ordem, só se intercalam cadeias diferentes; assim cada BF16 desempacotado vive só no seu j (M VGPRs) em vez de
 *   os 16M ficarem vivos no grupo inteiro. Com M ≥ 3 uma cerca de agendamento por j impede o agendador de juntar os
 *   desempacotamentos de vários j. O epílogo é o da primitiva, escrito igual (g = acc·escala; soma +=
 *   normado·(1/(1 + e^−g)) em r = 0..3; ·(1/HC); BF16 RNE), com a escala e o normado tirados da lane r e da lane
 *   4m + r por readlane (os mesmos bits que a carga direta).
 */
template <int M>
__device__ __forceinline__ void qh_cima_calcular(const q3::ParamGemv& p, const QhCimaGrupo& g,
                                                 const uint32_t (&xp)[M][8], int l, int lim, int lane) {
    float acc[4][M];
    #pragma unroll
    for (int r = 0; r < 4; ++r)
        #pragma unroll
        for (int m = 0; m < M; ++m) acc[r][m] = 0.0f;
    if (lane < QH_CIMA_PEDACOS) {
        #pragma unroll
        for (int j = 0; j < 16; ++j) {
            float x[M];
            #pragma unroll
            for (int m = 0; m < M; ++m) {
                const uint32_t par = xp[m][j >> 1];
                x[m] = (j & 1) ? __uint_as_float(par & 0xffff0000u) : __uint_as_float(par << 16);
            }
            #pragma unroll
            for (int r = 0; r < 4; ++r) {
                const float f = float(int32_t(uint32_t(g.w[r][j >> 2]) << (24 - 8 * (j & 3))) >> 24);
                #pragma unroll
                for (int m = 0; m < M; ++m) acc[r][m] = fmaf(f, x[m], acc[r][m]);
            }
            if constexpr (M >= 3) __builtin_amdgcn_sched_barrier(0);
        }
    }
    #pragma unroll
    for (int r = 0; r < 4; ++r)
        #pragma unroll
        for (int m = 0; m < M; ++m) acc[r][m] = q3::soma_wave32(acc[r][m]);
    if (lane == 0) {
        const int d = l >> 2;
        if (d < q3::HIDDEN && l < lim) {
            #pragma unroll
            for (int m = 0; m < M; ++m) {
                float soma = 0.0f;
                #pragma unroll
                for (int r = 0; r < q3::HC; ++r) {
                    const float escala = __int_as_float(__builtin_amdgcn_readlane(__float_as_int(g.escala), r));
                    const float gt = acc[r][m] * escala;
                    const float normado =
                        q3::bf16_para_f32(uint32_t(__builtin_amdgcn_readlane(int(g.normado), 4 * m + r)));
                    soma += normado * (1.0f / (1.0f + expf(-gt)));
                }
                p.saida_bf16[m * q3::HIDDEN + d] = q3::f32_para_bf16(soma * (1.0f / q3::HC));
            }
        }
    }
}

/**
 * Torna o silu empacotado da lane opaco ao compilador a cada volta do laço dos grupos (M ≥ 3).
 *
 * @tparam M linhas de ativação
 * @param xp ativação silu BF16 da lane, empacotada (8 dwords por linha de ativação)
 * @return void
 * @llmdoc Sem efeito no ISA (asm vazio; os valores ficam nos mesmos VGPRs). Sem ele o desempacotamento BF16 → F32 é
 *   invariante no laço e o LICM o iça: 16M F32 vivos na tarefa inteira em vez dos 8M dwords empacotados (ISA do
 *   HSACO-COMBINADO-r3, qh_cima_valu<4>: 64 v_lshlrev/v_and içados antes do laço, mais cópias deles).
 */
template <int M>
__device__ __forceinline__ void qh_cima_opaco(uint32_t (&xp)[M][8]) {
    #pragma unroll
    for (int m = 0; m < M; ++m)
        asm volatile("" : "+v"(xp[m][0]), "+v"(xp[m][1]), "+v"(xp[m][2]), "+v"(xp[m][3]), "+v"(xp[m][4]),
                     "+v"(xp[m][5]), "+v"(xp[m][6]), "+v"(xp[m][7]));
}

/**
 * Up+mistura do HC (10240 x 320) VALU, M = 1..4, com os grupos da wave encadeados: o grupo seguinte é pedido antes da
 * conta do atual.
 *
 * @tparam M linhas de ativação
 * @param c configuração do runtime
 * @param t tarefa (qh_contrato_gemv, classe HC_CIMA)
 * @return void
 * @llmdoc Mesma partição da qh_gemv_valu<M, 4, GEMV_HC_CIMA>: a wave w faz os grupos de 4 linhas início + 4w,
 *   + 16, ... (4 grupos numa tarefa de 64 linhas), a mesma conta por linha (qh_cima_calcular). O que muda é o tempo:
 *   na primitiva cada grupo é peso → soma → escala e normado → mistura, duas voltas à memória em série, e o grupo
 *   seguinte só é pedido no fim; aqui o silu da lane é lido uma vez por tarefa (é o mesmo nos 4 grupos), o peso, a
 *   escala e o normado do grupo g + 1 são pedidos antes da conta do grupo g, e só o enchimento do primeiro grupo
 *   espera a memória. Sem LDS nem barreira.
 *   Orçamento de VGPRs: chamada real (noinline) a partir do laço do `persistente`, então vale a convenção de chamada
 *   do AMDGPU: v0..v39 e os blocos de 8 alternados v48..v55, v64..v71, ..., v240..v247 são do chamador (144 VGPRs
 *   livres); v40..v47, v56..v63, ..., v248..v255 são preservados pelo chamado, e cada um que o corpo usa é gravado em
 *   scratch na entrada (antes até do retorno de l0 ≥ lim) e relido na saída, por wave e por tarefa. No ISA do
 *   HSACO-COMBINADO-r3 a <4> usava 200 VGPRs distintos (v0..v247), 56 preservados: 56 scratch_store_b32 na entrada
 *   e 56 scratch_load_b32 na saída (7 KB por wave, 28 KB por CTA e tarefa); a <3>, 8; a <1> e a <2>, nenhum. Os 200
 *   vinham do silu desempacotado içado do laço (64 F32, mais cópias), das 4 escalas e 4M normados uniformes em um
 *   VGPR cada, nos dois grupos em voo (2·20), dos 16 acumuladores e dos 32 VGPRs de peso dos dois grupos. Aqui o silu
 *   fica empacotado (qh_cima_opaco com M ≥ 3, desempacotado por j em qh_cima_calcular) e escala e normado vão
 *   espalhados nas lanes (QhCimaGrupo): a conta é a mesma e o corpo deve caber nos 144 VGPRs do chamador.
 *   LOTE-PESOS-P2: o corpo fica em qh_cima_valu_corpo, chamado por esta função (primeiro grupo início + 4w, passo 16)
 *   e por qh_cima_valu_partes (uma vaga por onda).
 */
template <int M>
__device__ __noinline__ void qh_cima_valu(const ConfigRuntime& c, const TarefaGPU& t);

/**
 * Corpo do up+mistura VALU de uma wave: os grupos de 4 linhas l0, l0 + passo, ... abaixo de lim, com o grupo seguinte
 * pedido antes da conta do atual.
 *
 * @tparam M linhas de ativação
 * @tparam NT carga não temporal do peso (verdadeiro no B1; falso na forma por vagas, que deixa o peso no cache)
 * @param p parâmetros uniformes (qh_param_gemv do bloco da vaga)
 * @param lane lane da wave
 * @param l0 primeiro grupo da wave (< lim)
 * @param lim fim (exclusivo) das linhas da tarefa
 * @param passo distância entre grupos seguidos da wave (16 no B1; 4 ou 8 na forma por vagas)
 * @return void
 * @llmdoc O texto é o do qh_cima_valu de antes da LOTE-PESOS-P2 a partir da leitura do silu, com o passo 16 trocado por
 *   `passo` no laço e no pedido do grupo seguinte. A conta de cada linha (qh_cima_calcular) só depende do grupo, nunca
 *   de qual wave o percorre nem de quantos grupos a wave percorre.
 */
template <int M, bool NT = true>
__device__ __forceinline__ void qh_cima_valu_corpo(const q3::ParamGemv& p, int lane, int l0, int lim, int passo) {
    uint32_t xp[M][8];
    if (lane < QH_CIMA_PEDACOS) {
        #pragma unroll
        for (int m = 0; m < M; ++m) {
            const uint4* px = reinterpret_cast<const uint4*>(p.x + size_t(m) * q3::LOWRANK) + 2 * lane;
            const uint4 a = px[0], b = px[1];
            xp[m][0] = a.x; xp[m][1] = a.y; xp[m][2] = a.z; xp[m][3] = a.w;
            xp[m][4] = b.x; xp[m][5] = b.y; xp[m][6] = b.z; xp[m][7] = b.w;
        }
    } else {
        #pragma unroll
        for (int m = 0; m < M; ++m)
            #pragma unroll
            for (int i = 0; i < 8; ++i) xp[m][i] = 0u;
    }
    QhCimaGrupo prox = qh_cima_pedir<M, NT>(p, l0, lim, lane);
    #pragma unroll 1
    for (int l = l0; l < lim; l += passo) {
        if constexpr (M >= 3) qh_cima_opaco<M>(xp);
        const QhCimaGrupo atual = prox;
        if (l + passo < lim) prox = qh_cima_pedir<M, NT>(p, l + passo, lim, lane);
        qh_cima_calcular<M>(p, atual, xp, l, lim, lane);
    }
}

/**
 * Definição do up+mistura B1 declarado acima (documentação completa na declaração): primeiro grupo início + 4w e passo
 * 16 entre os grupos da wave.
 *
 * @tparam M linhas de ativação
 * @param c configuração do runtime
 * @param t tarefa (qh_contrato_gemv, classe HC_CIMA, forma B1)
 * @return void
 * @llmdoc As mesmas expressões, na mesma ordem, que a função tinha antes de o corpo ir para qh_cima_valu_corpo.
 */
template <int M>
__device__ __noinline__ void qh_cima_valu(const ConfigRuntime& c, const TarefaGPU& t) {
    const int lim = qh_uni(int(t.inicio + t.quantidade));
    const int l0 = qh_uni(int(t.inicio) + int(threadIdx.x >> 5) * 4);
    if (l0 >= lim) return;
    const q3::ParamGemv p = qh_param_gemv(c, t);
    const int lane = int(threadIdx.x & 31u);
    qh_cima_valu_corpo<M>(p, lane, l0, lim, 16);
}

/**
 * Up+mistura VALU na forma por vagas (LOTE-PESOS-P2): as ondas da CTA repartidas entre as V vagas, cada uma com o
 * corpo do B1 sobre os parâmetros da sua vaga.
 *
 * @tparam M linhas de ativação (4)
 * @param c configuração do runtime
 * @param t tarefa (qh_contrato_gemv, classe HC_CIMA, forma por vagas)
 * @param partes V = 2 ou 4 (qh_gemv_partes)
 * @return void
 * @llmdoc Vaga → onda por onda_da_vaga_lote; parâmetros da vaga v por qh_param_gemv(c, t, v·(4 + M)): x (silu) =
 *   a[v·8], normado = a[v·8 + 3], misturado = a[v·8 + 4]. Com V = 4 a onda percorre todos os grupos da faixa (primeiro
 *   grupo início, passo 4); com V = 2, os grupos início + 4·sub com passo 8. O peso sai por carga comum (não temporal
 *   desligada), para que as ondas o reaproveitem no cache.
 */
template <int M>
__device__ __noinline__ void qh_cima_valu_partes(const ConfigRuntime& c, const TarefaGPU& t, uint32_t partes) {
    int por_vaga, vaga, sub;
    onda_da_vaga_lote(partes, por_vaga, vaga, sub);
    if (vaga >= int(partes)) return;
    const int lim = qh_uni(int(t.inicio + t.quantidade));
    const int l0 = qh_uni(int(t.inicio)) + sub * 4;
    if (l0 >= lim) return;
    const q3::ParamGemv p = qh_param_gemv(c, t, uint32_t(vaga) * uint32_t(4 + M));
    const int lane = int(threadIdx.x & 31u);
    qh_cima_valu_corpo<M, false>(p, lane, l0, lim, por_vaga * 4);
}

/**
 * Up+mistura VALU pelo M (1..4).
 *
 * @param c configuração do runtime
 * @param t tarefa
 * @param m linhas de ativação
 * @return void
 */
__device__ inline void qh_cima_valu_m(const ConfigRuntime& c, const TarefaGPU& t, int m) {
    switch (m) {
    case 1: qh_cima_valu<1>(c, t); return;
    case 2: qh_cima_valu<2>(c, t); return;
    case 3: qh_cima_valu<3>(c, t); return;
    default: qh_cima_valu<4>(c, t); return;
    }
}

/**
 * Executa o GEMV W8A16 na forma por vagas (LOTE-PESOS-P2 / B7.3, M = 4) pela classe.
 *
 * @param c configuração do runtime
 * @param t tarefa (qh_contrato_gemv na forma por vagas)
 * @param cls classe da forma
 * @param partes V = 2, 3 ou 4
 * @return void
 * @llmdoc Mantém o corpo em anel de cargas (R = 4, D = 3) para QSA entrada/o_proj e HC down e o up+mistura por vagas
 *   em V = 2, 3 e 4 (δ = 0), preservando 548 B de pilha no persistente.
 */
__device__ __noinline__ void executar_qsahc_gemv_partes(const ConfigRuntime& c, const TarefaGPU& t, QhGemv cls,
                                                        uint32_t partes) {
    switch (cls) {
    case QhGemv::QSA_ENTRADA: qh_gemv_valu_anel_partes<q3::GEMV_F32, q3::HIDDEN, 3>(c, t, partes); return;
    case QhGemv::QSA_SAIDA: qh_gemv_valu_anel_partes<q3::GEMV_F32, q3::DIM_ATENCAO, 3>(c, t, partes); return;
    case QhGemv::HC_BAIXO:
    case QhGemv::HC_FINAL: qh_gemv_valu_anel_partes<q3::GEMV_HC_BAIXO, q3::LINHAS_HC_CIMA, 3>(c, t, partes); return;
    case QhGemv::HC_CIMA: qh_cima_valu_partes<4>(c, t, partes); return;
    default: return;
    }
}

/**
 * Executa o GEMV W8A16 da tarefa (contrato qh_contrato_gemv) com as escolhas de produção da F3 (conf_padrao do
 * qsahc_bench): VALU R = 1 (up R = 4, pela qh_cima_valu com os grupos encadeados; na entrada, no o_proj e nos dois
 * down, com M = 4, R = 4 em anel de 3 passos, qh_gemv_valu_anel); WMMA NT = 1, S = 4
 * na entrada e no up (U = 2), S = 8 no o_proj e nos dois down (com e sem inject); MT = 4 na entrada com M > 16, MT = 3
 * no o_proj com 17 ≤ M ≤ 48, senão ⌈M/16⌉.
 *
 * @param c configuração do runtime
 * @param t tarefa
 * @return void
 * @llmdoc As linhas de ativação além de M dentro do tile só repetem a última (não gravadas): o MT maior da entrada
 *   não muda os bits das linhas válidas. R = 4 com os acumuladores do R = 1 foi medido (mesmos bits) e não ganhou
 *   tempo no WSL na entrada (M = 1 199 µs contra 200 µs com R = 1, grade cheia). Com M = 4 o quadro é outro: com
 *   R = 1 cada wave lê as suas linhas uma depois da outra, uma volta de 512 B por vez, e a pré-carga do peso fica presa
 *   ao vmcnt das cargas da ativação (RGP 561 no down, qh_gemv_valu<4, 1, 1>: 21 tarefas de 16 linhas, ~2.200 clk por
 *   volta, ~61 µs por tarefa no caminho crítico de cada mistura). Com R = 4 a wave pede 4 linhas juntas (2 KB por
 *   volta) e relê a ativação 1 vez em vez de 4, nas mesmas tarefas e na mesma ordem do programa; o mesmo vale para a
 *   entrada (176 linhas por tarefa, 44 por wave) e o o_proj (32 linhas por tarefa, 8 por wave). Com R = 4 a wave ainda
 *   esperava uma ida à DRAM por volta (um passo de peso em voo); o anel (qh_gemv_valu_anel) deixa 2 passos de peso e
 *   ativação em voo e atravessa os blocos de 4 linhas da wave. Bits iguais: com M = 4 o NA da primitiva é 1 para R = 1
 *   e R = 4, e a cadeia de FMAs, a soma_wave32 e o epílogo de cada linha não dependem do R nem do anel. M = 1..3 segue
 *   com R = 1 (lá o NA muda com o R). A forma por vagas (acessos ≠ bloco B1) vai antes a executar_qsahc_gemv_partes.
 */

__device__ __forceinline__ void executar_qsahc_gemv(const ConfigRuntime& c, const TarefaGPU& t) {
    const int m = int(parametro(c, t, Parametro::M));
    const QhGemv cls = qh_gemv_classe(parametro(c, t, Parametro::N), parametro(c, t, Parametro::K));
    // LOTE-PESOS-P2: forma por vagas (contrato já aceito; acessos ≠ 3 + M, ou 4 + M no up, só nela, com M = 4)
    const uint32_t bloco = uint32_t((cls == QhGemv::HC_CIMA ? 4 : 3) + m);
    if (t.acessos_quantidade != bloco) {
        executar_qsahc_gemv_partes(c, t, cls, t.acessos_quantidade / bloco);
        return;
    }
    const int mt_nat = (m + 15) / 16;
    switch (cls) {
    case QhGemv::QSA_ENTRADA:
        if (m <= 4) qh_gemv_valu_m<1, q3::GEMV_F32, q3::HIDDEN>(c, t, m);
        else qh_gemv_wmma_mt<4, 4, q3::GEMV_F32>(c, t, m > 16 ? 4 : mt_nat);
        return;
    case QhGemv::QSA_SAIDA:
        if (m <= 4) qh_gemv_valu_m<1, q3::GEMV_F32, q3::DIM_ATENCAO>(c, t, m);
        else qh_gemv_wmma_mt<8, 4, q3::GEMV_F32>(c, t, m > 16 && m <= 48 ? 3 : mt_nat);
        return;
    case QhGemv::HC_BAIXO:  // a tarefa das linhas < 320 grava o silu BF16; a das 320..323, os logits F32 do inject
    case QhGemv::HC_FINAL:  // mixer final: só linhas < 320, o mesmo epílogo (silu BF16) e as mesmas instâncias
        if (m <= 4) qh_gemv_valu_m<1, q3::GEMV_HC_BAIXO, q3::LINHAS_HC_CIMA>(c, t, m);
        else qh_gemv_wmma_mt<8, 4, q3::GEMV_HC_BAIXO>(c, t, mt_nat);
        return;
    case QhGemv::HC_CIMA:
        if (m <= 4) qh_cima_valu_m(c, t, m);
        else qh_gemv_wmma_mt<4, 2, q3::GEMV_HC_CIMA>(c, t, mt_nat);
        return;
    default: return;
    }
}

/**
 * Contrato da preparação QSA (QSA_PREPARAR, CORPO 37).
 *
 * @param c configuração do runtime
 * @param t tarefa (inicio/quantidade = faixa de itens i = linha·33 + item; item 0..23 Q, 24..25 K, 26..27 V, 28..31
 *   IQ, 32 raw + compressão)
 * @return bool
 * @llmdoc 14 acessos: a0 entrada F32 [M][13952] inteira; a1 q_norm, a2 k_norm F32 [256]; a3 iq_norm, a4 ik_norm F32
 *   [128]; a5 frequências F32 [32]; a6 comprimentos I32 [M]; a7 tabela de páginas I32 inteira; a8 cache K, a9 cache V,
 *   a10 raw, a11 comprimidas BF16 inteiros (ler e gravar, o mesmo número de páginas); a12 Q BF16 (r0·6144,
 *   (r1 − r0 + 1)·6144) de [M][6144] e a13 IQ F32 (r0·512, (r1 − r0 + 1)·512) de [M][512], com r0 e r1 as linhas do
 *   primeiro e do último item. Parâmetros M, TAMANHO = passo da tabela por linha (0 = as M linhas são tokens seguidos
 *   de uma sequência) e ROPE_DESLOCAMENTO (0 ausente = alvo; 1 = draft do MTP, RoPE um slot à frente do cache).
 */
__device__ bool qh_contrato_preparar(const ConfigRuntime& c, const TarefaGPU& t) {
    const auto* a = c.acessos + t.acessos_inicio;
    constexpr uint64_t ITENS = uint64_t(q3::CAB_Q + 2 * q3::CAB_KV + q3::CAB_IDX + 1);
    const uint64_t m = parametro(c, t, Parametro::M), it = t.inicio, nit = t.quantidade;
    if (t.acessos_quantidade != 14 || !m || m > 64 || !nit || it + nit > m * ITENS ||
        parametro(c, t, Parametro::ROPE_DESLOCAMENTO) > 1)
        return false;
    const uint64_t ini = it / ITENS, q = (it + nit - 1) / ITENS - ini + 1;
    const uint64_t pag = a[8].buffer < c.nbuffers ? qh_elem(c, a[8]) / QSAHC_PAG_KV : 0;
    return pag && qh_span(c, a[0], 1, TipoDado::F32, 0, m * QSAHC_LINHAS_ENTRADA, m * QSAHC_LINHAS_ENTRADA) &&
           qh_span(c, a[1], 1, TipoDado::F32, 0, q3::DIM, q3::DIM) && qh_span(c, a[2], 1, TipoDado::F32, 0, q3::DIM, q3::DIM) &&
           qh_span(c, a[3], 1, TipoDado::F32, 0, q3::DIM_IDX, q3::DIM_IDX) &&
           qh_span(c, a[4], 1, TipoDado::F32, 0, q3::DIM_IDX, q3::DIM_IDX) &&
           qh_span(c, a[5], 1, TipoDado::F32, 0, q3::ROTARY / 2, q3::ROTARY / 2) &&
           qh_span(c, a[6], 1, TipoDado::I32, 0, m, m) && qh_inteiro(c, a[7], 1, TipoDado::I32) &&
           qh_span(c, a[8], 3, TipoDado::BF16, 0, pag * QSAHC_PAG_KV, pag * QSAHC_PAG_KV) &&
           qh_span(c, a[9], 3, TipoDado::BF16, 0, pag * QSAHC_PAG_KV, pag * QSAHC_PAG_KV) &&
           qh_cache_raw(c, a[10], pag * QSAHC_PAG_RAW) &&
           qh_span(c, a[11], 3, TipoDado::BF16, 0, pag * QSAHC_PAG_COMP, pag * QSAHC_PAG_COMP) &&
           qh_span(c, a[12], 2, TipoDado::BF16, ini * QSAHC_Q, q * QSAHC_Q, m * QSAHC_Q) &&
           qh_span(c, a[13], 2, TipoDado::F32, ini * QSAHC_IQ, q * QSAHC_IQ, m * QSAHC_IQ);
}

/**
 * Preparação QSA de uma faixa de itens (33 por linha: 24 Q, 2 K, 2 V, 4 IQ, raw + compressão) pelas 4 waves.
 *
 * @param c configuração do runtime
 * @param t tarefa (qh_contrato_preparar)
 * @return void
 * @llmdoc Uma wave por (item, linha), a mesma qsa_preparar_item do kernel isolado (grid (33, M) × 32). Na sequência, a
 *   compressão de uma linha lê o raw das linhas anteriores do bloco da entrada (não do cache), como na primitiva: a
 *   partição em tarefas não cria leitura de dado em gravação.
 */
__device__ __noinline__ void executar_qsahc_preparar(const ConfigRuntime& c, const TarefaGPU& t) {
    const auto* a = c.acessos + t.acessos_inicio;
    q3::ParamPreparar p{};
    p.entrada = qh_uni(qh_base<const float>(c, a[0]));
    p.w_qnorm = qh_uni(qh_base<const float>(c, a[1]));
    p.w_knorm = qh_uni(qh_base<const float>(c, a[2]));
    p.w_iqnorm = qh_uni(qh_base<const float>(c, a[3]));
    p.w_iknorm = qh_uni(qh_base<const float>(c, a[4]));
    p.frequencias = qh_uni(qh_base<const float>(c, a[5]));
    p.comprimentos = qh_uni(qh_base<const int>(c, a[6]));
    p.tabela = qh_uni(qh_base<const int>(c, a[7]));
    p.passo_tabela = qh_uni(int(parametro(c, t, Parametro::TAMANHO)));
    p.cache_k = qh_uni(qh_base<uint16_t>(c, a[8]));
    p.cache_v = qh_uni(qh_base<uint16_t>(c, a[9]));
    p.cache_raw = qh_uni(qh_base<uint16_t>(c, a[10]));
    p.cache_comp = qh_uni(qh_base<uint16_t>(c, a[11]));
    p.q = qh_uni(qh_base<uint16_t>(c, a[12]));
    p.iq = qh_uni(qh_base<float>(c, a[13]));
    p.deslocamento_rope = qh_uni(int(parametro(c, t, Parametro::ROPE_DESLOCAMENTO)));
    constexpr int ITENS = q3::CAB_Q + 2 * q3::CAB_KV + q3::CAB_IDX + 1;
    const int i0 = qh_uni(int(t.inicio)), i1 = qh_uni(int(t.inicio + t.quantidade));
    #pragma unroll 1
    for (int i = i0 + int(threadIdx.x >> 5); i < i1; i += 4) q3::qsa_preparar_item(p, i % ITENS, i / ITENS);
}

/**
 * Contrato da pontuação do indexer (QSA_PONTUAR, CORPO 37).
 *
 * @param c configuração do runtime
 * @param t tarefa (requisicao = linha r; inicio/quantidade = faixa de grupos)
 * @return bool
 * @llmdoc 5 acessos: a0 IQ F32 [M][512] inteiro; a1 comprimidas BF16 inteiras; a2 comprimentos I32 [M]; a3 tabela I32
 *   inteira; a4 escores F32 (r·G + início, q) de [M][G]. Parâmetros M, GRUPOS = G (≤ GRUPOS_CONTEXTO_MAX = 65536, o
 *   teto da seleção em janelas) e TAMANHO = passo da tabela.
 */
__device__ bool qh_contrato_pontuar(const ConfigRuntime& c, const TarefaGPU& t) {
    const auto* a = c.acessos + t.acessos_inicio;
    const uint64_t m = parametro(c, t, Parametro::M), g = parametro(c, t, Parametro::GRUPOS), ini = t.inicio,
                   q = t.quantidade;
    const int64_t r = t.requisicao;
    if (t.acessos_quantidade != 5 || !m || m > 64 || r < 0 || uint64_t(r) >= m || !g ||
        g > uint64_t(q3::GRUPOS_CONTEXTO_MAX) || !q || ini + q > g)
        return false;
    return qh_span(c, a[0], 1, TipoDado::F32, 0, m * QSAHC_IQ, m * QSAHC_IQ) && qh_inteiro(c, a[1], 1, TipoDado::BF16) &&
           qh_span(c, a[2], 1, TipoDado::I32, 0, m, m) && qh_inteiro(c, a[3], 1, TipoDado::I32) &&
           qh_span(c, a[4], 2, TipoDado::F32, uint64_t(r) * g + ini, q, m * g);
}

/**
 * Pontuação do indexer de uma faixa de grupos da linha r: IQ na arena e um grupo por thread (qsa_escore_grupo).
 *
 * @param c configuração do runtime
 * @param t tarefa (qh_contrato_pontuar)
 * @return void
 * @llmdoc Barreiras antes (a arena pode estar em uso pela tarefa anterior do CTA) e no fim.
 */
__device__ __noinline__ void executar_qsahc_pontuar(const ConfigRuntime& c, const TarefaGPU& t) {
    const auto* a = c.acessos + t.acessos_inicio;
    q3::ParamIndexador p{};
    p.iq = qh_uni(qh_base<const float>(c, a[0]));
    p.cache_comp = qh_uni(qh_base<const uint16_t>(c, a[1]));
    p.comprimentos = qh_uni(qh_base<const int>(c, a[2]));
    p.tabela = qh_uni(qh_base<const int>(c, a[3]));
    p.passo_tabela = qh_uni(int(parametro(c, t, Parametro::TAMANHO)));
    p.escores = qh_uni(qh_base<float>(c, a[4]));
    p.grupos_max = qh_uni(int(parametro(c, t, Parametro::GRUPOS)));
    const int m = qh_uni(t.requisicao);
    float* iq = reinterpret_cast<float*>(mk_lds_compart);
    __syncthreads();
    for (int i = int(threadIdx.x); i < int(QSAHC_IQ); i += 128) iq[i] = p.iq[size_t(m) * QSAHC_IQ + i];
    __syncthreads();
    const int grupos = qh_uni((p.comprimentos[m] + 1) / q3::COMPRESSAO);
    const int lim = qh_uni(int(t.inicio + t.quantidade));
    #pragma unroll 1
    for (int g = int(t.inicio) + int(threadIdx.x); g < lim; g += 128) q3::qsa_escore_grupo(p, iq, m, grupos, g);
    __syncthreads();
}

/**
 * Contrato da seleção do indexer (QSA_SELECIONAR, CORPO 37).
 *
 * @param c configuração do runtime
 * @param t tarefa (inicio = linha r, quantidade 1)
 * @return bool
 * @llmdoc 4 acessos: a0 escores F32 (r·G, G) de [M][G]; a1 comprimentos I32 [M]; a2 ids I32 (r·2051, 2051) de
 *   [M][2051]; a3 contagem I32 (r, 1) de [M]. Parâmetros M e GRUPOS = G (≤ GRUPOS_CONTEXTO_MAX = 65536; acima de
 *   12288 a execução vai a executar_qsahc_selecionar_janelas). O comprimento da linha tem de dar
 *   ⌊(comprimento + 1)/4⌋ ≤ G (a mesma exigência da primitiva).
 */
__device__ bool qh_contrato_selecionar(const ConfigRuntime& c, const TarefaGPU& t) {
    const auto* a = c.acessos + t.acessos_inicio;
    const uint64_t m = parametro(c, t, Parametro::M), g = parametro(c, t, Parametro::GRUPOS), r = t.inicio;
    constexpr uint64_t TM = uint64_t(q3::TOKENS_MAX);
    if (t.acessos_quantidade != 4 || !m || m > 64 || r >= m || t.quantidade != 1 || !g ||
        g > uint64_t(q3::GRUPOS_CONTEXTO_MAX))
        return false;
    return qh_span(c, a[0], 1, TipoDado::F32, r * g, g, m * g) && qh_span(c, a[1], 1, TipoDado::I32, 0, m, m) &&
           qh_span(c, a[2], 2, TipoDado::I32, r * TM, TM, m * TM) && qh_span(c, a[3], 2, TipoDado::I32, r, 1, m);
}

/**
 * Soma de prefixo exclusiva no CTA de 128 threads.
 *
 * @param v parcela da thread
 * @param lds 4 inteiros de LDS
 * @param total saída: soma do CTA
 * @return Σ das threads anteriores
 * @llmdoc prefixo_wave32 da F3 por wave e as 4 somas de wave pela LDS; fora do caminho de banda.
 */
__device__ inline int qh_prefixo_cta(int v, int* lds, int& total) {
    const int lane = int(threadIdx.x & 31u), onda = int(threadIdx.x >> 5);
    const int inc = q3::prefixo_wave32(v);
    if (lane == 31) lds[onda] = inc;
    __syncthreads();
    int antes = 0;
    total = 0;
    #pragma unroll
    for (int w = 0; w < 4; ++w) {
        const int s = lds[w];
        if (w < onda) antes += s;
        total += s;
    }
    __syncthreads();
    return antes + inc - v;
}

/**
 * Seleção do indexer de uma linha em 128 threads: top-512 grupos por radix de 8 bits (desempate pelo menor id), em
 * ordem de posição, mais a cauda; com grupos ≤ 512, todos.
 *
 * @param c configuração do runtime
 * @param t tarefa (qh_contrato_selecionar)
 * @return void
 * @llmdoc O mesmo algoritmo do qsa_selecionar da F3 (histograma de 256 baldes em quatro passadas, balde do 512º pela
 *   lane l nos baldes 255 − 8l .. 248 − 8l, prefixo dos iguais na ordem dos índices, compactação em ordem crescente),
 *   com 128 threads. As chaves (chave_escore) não ficam em LDS (eram 48 KB no kernel de 1024 threads): cada passada
 *   do histograma as relê dos escores em lotes coalescidos de 8 por thread e conta num histograma privado da wave na
 *   LDS compartilhada (4 × 256, uma atômica por chave; os quatro somados na FOLHA antes do balde do 512º: a cadeia
 *   ballot/readlane/atômica por chave custava mais que o conflito da atômica); depois do limiar, uma passada grava dois
 *   mapas de bits (maior, igual) na FOLHA pelo ballot de cada wave, e o prefixo dos iguais e a compactação andam
 *   trechos contíguos de ⌈G/128⌉ grupos por thread sobre esses bits, palavra a palavra (popcount para contar, ctz
 *   para emitir os ids em ordem crescente). Os ids saem iguais aos da primitiva: o conjunto escolhido e a ordem só
 *   dependem das chaves e dos índices.
 */
__device__ __noinline__ void executar_qsahc_selecionar(const ConfigRuntime& c, const TarefaGPU& t) {
    const auto* a = c.acessos + t.acessos_inicio;
    const int r = qh_uni(int(t.inicio)), tid = int(threadIdx.x);
    const uint64_t G = uint64_t(qh_uni(int(parametro(c, t, Parametro::GRUPOS))));
    const float* esc = qh_uni(qh_base<const float>(c, a[0]) + uint64_t(r) * G);
    const int tamanho = qh_uni(qh_base<const int>(c, a[1])[r] + 1);
    int* ids = qh_uni(qh_base<int>(c, a[2]) + size_t(r) * q3::TOKENS_MAX);
    int* contagem = qh_uni(qh_base<int>(c, a[3]));
    const int grupos = tamanho / q3::COMPRESSAO, cauda = tamanho - grupos * q3::COMPRESSAO;
    __syncthreads();  // a FOLHA pode estar em uso pela tarefa anterior do CTA
    if (grupos <= q3::GRUPOS_ORCAMENTO) {
        for (int i = tid; i < grupos * q3::COMPRESSAO + cauda; i += 128) ids[i] = i;
        if (!tid) contagem[r] = tamanho;
        return;
    }
    int* hist = reinterpret_cast<int*>(lds_folha());
    uint32_t* estado = reinterpret_cast<uint32_t*>(hist + 256);  // prefixo, máscara, restante
    int* trabalho = reinterpret_cast<int*>(estado + 4);
    constexpr int PALAVRAS = q3::GRUPOS_SELECAO_MAX / 32;
    uint32_t* bm_maior = reinterpret_cast<uint32_t*>(trabalho + 4);  // bit i: chave(i) > limiar
    uint32_t* bm_igual = bm_maior + PALAVRAS;                         // bit i: chave(i) == limiar
    if (!tid) { estado[0] = 0; estado[1] = 0; estado[2] = q3::GRUPOS_ORCAMENTO; }
    typedef const __attribute__((address_space(1))) float* Gf;
    const Gf eg = (Gf)esc;
    constexpr int LOTE = 8;  // chaves por thread em voo (i = base + tid + 128u, cargas coalescidas e sem desvio)
    // histogramas privados por wave (4 x 256) na LDS compartilhada, livre nesta tarefa (o IQ da pontuação é de outra)
    int* hist_onda = reinterpret_cast<int*>(mk_lds_compart);
    int* meu_hist = hist_onda + 256 * int(threadIdx.x >> 5);
    __syncthreads();
    #pragma unroll 1
    for (int desloc = 24; desloc >= 0; desloc -= 8) {
        for (int i = tid; i < 4 * 256; i += 128) hist_onda[i] = 0;
        __syncthreads();
        const uint32_t prefixo = estado[0], mascara = estado[1];
        #pragma unroll 1
        for (int base = 0; base < grupos; base += 128 * LOTE) {
            uint32_t ch[LOTE];
            #pragma unroll
            for (int u = 0; u < LOTE; ++u) ch[u] = q3::chave_escore(eg[min(base + tid + 128 * u, grupos - 1)]);
            #pragma unroll
            for (int u = 0; u < LOTE; ++u) {
                // histograma privado da wave: uma atômica de LDS por chave, sem a cadeia ballot/readlane por chave;
                // contagens inteiras somadas depois: o mesmo histograma do kernel isolado
                const bool ok = base + tid + 128 * u < grupos && (ch[u] & mascara) == prefixo;
                if (ok) atomicAdd(&meu_hist[(ch[u] >> desloc) & 255u], 1);
            }
        }
        __syncthreads();
        for (int i = tid; i < 256; i += 128)
            hist[i] = hist_onda[i] + hist_onda[256 + i] + hist_onda[512 + i] + hist_onda[768 + i];
        __syncthreads();
        if (tid < 32) {
            int s = 0;
            #pragma unroll
            for (int j = 0; j < 8; ++j) s += hist[255 - 8 * tid - j];
            const int inc = q3::prefixo_wave32(s);
            const int exc = inc - s;
            const int k = int(estado[2]);
            if (exc < k && k <= inc) {
                int acum = exc;
                for (int j = 0; j < 8; ++j) {
                    const int b = 255 - 8 * tid - j;
                    if (acum + hist[b] >= k) {
                        estado[0] = prefixo | (uint32_t(b) << desloc);
                        estado[1] = mascara | (255u << desloc);
                        estado[2] = uint32_t(k - acum);
                        break;
                    }
                    acum += hist[b];
                }
            }
        }
        __syncthreads();
    }
    const uint32_t limiar = estado[0];
    const int iguais_tomar = int(estado[2]);
    // classes de cada grupo em dois mapas de bits na FOLHA: a wave cobre 32 índices seguidos, então o ballot é a palavra
    #pragma unroll 1
    for (int base = 0; base < grupos; base += 128 * LOTE) {
        uint32_t ch[LOTE];
        #pragma unroll
        for (int u = 0; u < LOTE; ++u) ch[u] = q3::chave_escore(eg[min(base + tid + 128 * u, grupos - 1)]);
        #pragma unroll
        for (int u = 0; u < LOTE; ++u) {
            const int i = base + tid + 128 * u;
            const uint32_t maior = __builtin_amdgcn_ballot_w32(i < grupos && ch[u] > limiar);
            const uint32_t igual = __builtin_amdgcn_ballot_w32(i < grupos && ch[u] == limiar);
            if ((tid & 31) == 0 && i < grupos) { bm_maior[i >> 5] = maior; bm_igual[i >> 5] = igual; }
        }
    }
    __syncthreads();
    // trechos contíguos por thread, para o prefixo dos iguais e a compactação seguirem a ordem dos índices; o trecho
    // é andado palavra a palavra dos mapas (popcount e ctz), não bit a bit: em 32k são 64 grupos por thread
    const int por = (grupos + 127) / 128;
    const int ini = min(grupos, tid * por), fim = min(grupos, ini + por);
    const int w0 = ini >> 5, w1 = (fim - 1) >> 5;  // só valem com fim > ini
    // palavra w do mapa com os bits fora de [ini, fim) zerados
    auto palavra = [&](const uint32_t* bm, int w) {
        uint32_t v = bm[w];
        const int lo = w * 32;
        if (ini > lo) v &= ~0u << (ini - lo);
        if (fim < lo + 32) v &= (1u << (fim - lo)) - 1u;
        return v;
    };
    int iguais = 0;
    if (fim > ini)
        for (int w = w0; w <= w1; ++w) iguais += __builtin_popcount(palavra(bm_igual, w));
    int total;
    int rank = qh_prefixo_cta(iguais, trabalho, total);
    int marcados = 0;
    if (fim > ini) {
        int rk = rank;
        for (int w = w0; w <= w1; ++w) {
            const int ig = __builtin_popcount(palavra(bm_igual, w));
            marcados += __builtin_popcount(palavra(bm_maior, w)) + min(max(iguais_tomar - rk, 0), ig);
            rk += ig;
        }
    }
    int escolhidos;
    int pos = qh_prefixo_cta(marcados, trabalho, escolhidos);
    if (fim > ini) {
        for (int w = w0; w <= w1; ++w) {
            uint32_t sel = palavra(bm_maior, w), ig = palavra(bm_igual, w);
            const int ig_n = __builtin_popcount(ig);
            // dos iguais da palavra entram os primeiros (menor índice) até completar iguais_tomar
            const int tomar = min(max(iguais_tomar - rank, 0), ig_n);
            for (int k = 0; k < tomar; ++k) {
                const uint32_t b = ig & (0u - ig);
                sel |= b;
                ig ^= b;
            }
            rank += ig_n;
            while (sel) {
                const int i = w * 32 + __builtin_ctz(sel);
                sel &= sel - 1u;
                #pragma unroll
                for (int e = 0; e < q3::COMPRESSAO; ++e) ids[pos * q3::COMPRESSAO + e] = i * q3::COMPRESSAO + e;
                ++pos;
            }
        }
    }
    for (int i = tid; i < cauda; i += 128) ids[escolhidos * q3::COMPRESSAO + i] = grupos * q3::COMPRESSAO + i;
    if (!tid) contagem[r] = escolhidos * q3::COMPRESSAO + cauda;
    __syncthreads();
}

/** Grupos por janela dos mapas de bits da seleção acima de 12288 grupos: os mesmos 2 × 384 palavras da FOLHA. */
inline constexpr int QSAHC_GRUPOS_JANELA_SELECAO = q3::GRUPOS_SELECAO_MAX;
static_assert(QSAHC_GRUPOS_JANELA_SELECAO % 32 == 0, "janela em palavras inteiras dos mapas de bits");

/**
 * Seleção do indexer de uma linha com o teto de grupos do programa acima de 12288 (até 65536), em 128 threads.
 *
 * @param c configuração do runtime
 * @param t tarefa (qh_contrato_selecionar, com GRUPOS > GRUPOS_SELECAO_MAX)
 * @return void
 * @llmdoc O texto de executar_qsahc_selecionar com uma única mudança: os dois mapas de bits (maior, igual) da FOLHA
 *   cobrem janelas sucessivas de QSAHC_GRUPOS_JANELA_SELECAO grupos em vez da linha inteira, porque 2 × 65536 bits não
 *   cabem nos 7.320 B da FOLHA. As quatro passadas do histograma (chaves relidas dos escores, histograma privado por
 *   onda) e o balde do 512º são os mesmos, sobre a linha inteira, então o limiar e o número de iguais a tomar são os
 *   mesmos. Cada janela, em ordem crescente, monta os seus mapas, anda trechos contíguos de ⌈n/128⌉ grupos por thread
 *   e soma ao prefixo dos iguais e ao destino dos escolhidos os totais das janelas anteriores (base_iguais e
 *   base_escolhidos): os iguais tomados continuam sendo os de menor índice da linha e os ids saem em ordem crescente,
 *   então ids e contagem saem iguais aos da primitiva para qualquer número de grupos. Uma janela só (até 12288 grupos)
 *   refaz exatamente as contas de executar_qsahc_selecionar. A função antiga continua inteira e é a que roda com
 *   GRUPOS ≤ 12288 (o despacho em qsahc_qsa_executar decide pelo parâmetro do programa).
 */
__device__ __noinline__ void executar_qsahc_selecionar_janelas(const ConfigRuntime& c, const TarefaGPU& t) {
    const auto* a = c.acessos + t.acessos_inicio;
    const int r = qh_uni(int(t.inicio)), tid = int(threadIdx.x);
    const uint64_t G = uint64_t(qh_uni(int(parametro(c, t, Parametro::GRUPOS))));
    const float* esc = qh_uni(qh_base<const float>(c, a[0]) + uint64_t(r) * G);
    const int tamanho = qh_uni(qh_base<const int>(c, a[1])[r] + 1);
    int* ids = qh_uni(qh_base<int>(c, a[2]) + size_t(r) * q3::TOKENS_MAX);
    int* contagem = qh_uni(qh_base<int>(c, a[3]));
    const int grupos = tamanho / q3::COMPRESSAO, cauda = tamanho - grupos * q3::COMPRESSAO;
    __syncthreads();  // a FOLHA pode estar em uso pela tarefa anterior do CTA
    if (grupos <= q3::GRUPOS_ORCAMENTO) {
        for (int i = tid; i < grupos * q3::COMPRESSAO + cauda; i += 128) ids[i] = i;
        if (!tid) contagem[r] = tamanho;
        return;
    }
    int* hist = reinterpret_cast<int*>(lds_folha());
    uint32_t* estado = reinterpret_cast<uint32_t*>(hist + 256);  // prefixo, máscara, restante
    int* trabalho = reinterpret_cast<int*>(estado + 4);
    constexpr int PALAVRAS = QSAHC_GRUPOS_JANELA_SELECAO / 32;
    uint32_t* bm_maior = reinterpret_cast<uint32_t*>(trabalho + 4);  // bit i: chave(j0 + i) > limiar
    uint32_t* bm_igual = bm_maior + PALAVRAS;                         // bit i: chave(j0 + i) == limiar
    if (!tid) { estado[0] = 0; estado[1] = 0; estado[2] = q3::GRUPOS_ORCAMENTO; }
    typedef const __attribute__((address_space(1))) float* Gf;
    const Gf eg = (Gf)esc;
    constexpr int LOTE = 8;
    int* hist_onda = reinterpret_cast<int*>(mk_lds_compart);
    int* meu_hist = hist_onda + 256 * int(threadIdx.x >> 5);
    __syncthreads();
    #pragma unroll 1
    for (int desloc = 24; desloc >= 0; desloc -= 8) {
        for (int i = tid; i < 4 * 256; i += 128) hist_onda[i] = 0;
        __syncthreads();
        const uint32_t prefixo = estado[0], mascara = estado[1];
        #pragma unroll 1
        for (int base = 0; base < grupos; base += 128 * LOTE) {
            uint32_t ch[LOTE];
            #pragma unroll
            for (int u = 0; u < LOTE; ++u) ch[u] = q3::chave_escore(eg[min(base + tid + 128 * u, grupos - 1)]);
            #pragma unroll
            for (int u = 0; u < LOTE; ++u) {
                const bool ok = base + tid + 128 * u < grupos && (ch[u] & mascara) == prefixo;
                if (ok) atomicAdd(&meu_hist[(ch[u] >> desloc) & 255u], 1);
            }
        }
        __syncthreads();
        for (int i = tid; i < 256; i += 128)
            hist[i] = hist_onda[i] + hist_onda[256 + i] + hist_onda[512 + i] + hist_onda[768 + i];
        __syncthreads();
        if (tid < 32) {
            int s = 0;
            #pragma unroll
            for (int j = 0; j < 8; ++j) s += hist[255 - 8 * tid - j];
            const int inc = q3::prefixo_wave32(s);
            const int exc = inc - s;
            const int k = int(estado[2]);
            if (exc < k && k <= inc) {
                int acum = exc;
                for (int j = 0; j < 8; ++j) {
                    const int b = 255 - 8 * tid - j;
                    if (acum + hist[b] >= k) {
                        estado[0] = prefixo | (uint32_t(b) << desloc);
                        estado[1] = mascara | (255u << desloc);
                        estado[2] = uint32_t(k - acum);
                        break;
                    }
                    acum += hist[b];
                }
            }
        }
        __syncthreads();
    }
    const uint32_t limiar = estado[0];
    const int iguais_tomar = int(estado[2]);
    int base_iguais = 0, base_escolhidos = 0;  // iguais e escolhidos das janelas anteriores (uniformes no CTA)
    #pragma unroll 1
    for (int j0 = 0; j0 < grupos; j0 += QSAHC_GRUPOS_JANELA_SELECAO) {
        const int nj = min(QSAHC_GRUPOS_JANELA_SELECAO, grupos - j0);
        __syncthreads();  // os mapas da janela anterior já foram consumidos
        #pragma unroll 1
        for (int base = 0; base < nj; base += 128 * LOTE) {
            uint32_t ch[LOTE];
            #pragma unroll
            for (int u = 0; u < LOTE; ++u) ch[u] = q3::chave_escore(eg[j0 + min(base + tid + 128 * u, nj - 1)]);
            #pragma unroll
            for (int u = 0; u < LOTE; ++u) {
                const int i = base + tid + 128 * u;
                const uint32_t maior = __builtin_amdgcn_ballot_w32(i < nj && ch[u] > limiar);
                const uint32_t igual = __builtin_amdgcn_ballot_w32(i < nj && ch[u] == limiar);
                if ((tid & 31) == 0 && i < nj) { bm_maior[i >> 5] = maior; bm_igual[i >> 5] = igual; }
            }
        }
        __syncthreads();
        const int por = (nj + 127) / 128;
        const int ini = min(nj, tid * por), fim = min(nj, ini + por);
        const int w0 = ini >> 5, w1 = (fim - 1) >> 5;  // só valem com fim > ini
        auto palavra = [&](const uint32_t* bm, int w) {
            uint32_t v = bm[w];
            const int lo = w * 32;
            if (ini > lo) v &= ~0u << (ini - lo);
            if (fim < lo + 32) v &= (1u << (fim - lo)) - 1u;
            return v;
        };
        int iguais = 0;
        if (fim > ini)
            for (int w = w0; w <= w1; ++w) iguais += __builtin_popcount(palavra(bm_igual, w));
        int total_iguais;
        int rank = base_iguais + qh_prefixo_cta(iguais, trabalho, total_iguais);
        int marcados = 0;
        if (fim > ini) {
            int rk = rank;
            for (int w = w0; w <= w1; ++w) {
                const int ig = __builtin_popcount(palavra(bm_igual, w));
                marcados += __builtin_popcount(palavra(bm_maior, w)) + min(max(iguais_tomar - rk, 0), ig);
                rk += ig;
            }
        }
        int escolhidos_janela;
        int pos = base_escolhidos + qh_prefixo_cta(marcados, trabalho, escolhidos_janela);
        if (fim > ini) {
            for (int w = w0; w <= w1; ++w) {
                uint32_t sel = palavra(bm_maior, w), ig = palavra(bm_igual, w);
                const int ig_n = __builtin_popcount(ig);
                const int tomar = min(max(iguais_tomar - rank, 0), ig_n);
                for (int k = 0; k < tomar; ++k) {
                    const uint32_t b = ig & (0u - ig);
                    sel |= b;
                    ig ^= b;
                }
                rank += ig_n;
                while (sel) {
                    const int i = j0 + w * 32 + __builtin_ctz(sel);
                    sel &= sel - 1u;
                    #pragma unroll
                    for (int e = 0; e < q3::COMPRESSAO; ++e) ids[pos * q3::COMPRESSAO + e] = i * q3::COMPRESSAO + e;
                    ++pos;
                }
            }
        }
        base_iguais += total_iguais;
        base_escolhidos += escolhidos_janela;
    }
    for (int i = tid; i < cauda; i += 128) ids[base_escolhidos * q3::COMPRESSAO + i] = grupos * q3::COMPRESSAO + i;
    if (!tid) contagem[r] = base_escolhidos * q3::COMPRESSAO + cauda;
    __syncthreads();
}

/**
 * Contrato da atenção parcial em bloco de linhas (QSA_ATENDER, CORPO 37).
 *
 * @param c configuração do runtime
 * @param t tarefa (cabeca = cabeça KV; inicio/quantidade = bloco de linhas; K_INICIO/K_QUANTIDADE = faixa de partes)
 * @return bool
 * @llmdoc 8 acessos: a0 Q BF16 [M][6144] inteiro; a1 cache K, a2 cache V BF16 inteiros; a3 tabela I32 inteira; a4 ids
 *   I32 [M][2051] inteiro; a5 contagem I32 [M]; a6 parciais O F32 [M][2][P][12][256] e a7 máximos/denominadores F32
 *   [M][2][P][12][2], inteiros (gravar). Parâmetros M, PARTES = P (≤ 256), QSA_BLOCK_N = tiles de 16 tokens por parte,
 *   TAMANHO = passo da tabela, K_INICIO/K_QUANTIDADE (partes da tarefa).
 */
__device__ bool qh_contrato_atender(const ConfigRuntime& c, const TarefaGPU& t) {
    const auto* a = c.acessos + t.acessos_inicio;
    const uint64_t m = parametro(c, t, Parametro::M), P = parametro(c, t, Parametro::PARTES),
                   tp = parametro(c, t, Parametro::QSA_BLOCK_N), p0 = parametro(c, t, Parametro::K_INICIO),
                   np = parametro(c, t, Parametro::K_QUANTIDADE), ini = t.inicio, q = t.quantidade;
    constexpr uint64_t TM = uint64_t(q3::TOKENS_MAX), O = uint64_t(q3::Q_POR_KV) * q3::DIM;
    if (t.acessos_quantidade != 8 || !m || m > 64 || !q || ini + q > m || t.cabeca < 0 || t.cabeca >= q3::CAB_KV || !P ||
        P > 256 || !tp || P * tp * q3::TILE < TM || !np || p0 + np > P)
        return false;
    return qh_span(c, a[0], 1, TipoDado::BF16, 0, m * QSAHC_Q, m * QSAHC_Q) && qh_inteiro(c, a[1], 1, TipoDado::BF16) &&
           qh_inteiro(c, a[2], 1, TipoDado::BF16) && qh_elem(c, a[1]) == qh_elem(c, a[2]) &&
           qh_inteiro(c, a[3], 1, TipoDado::I32) && qh_span(c, a[4], 1, TipoDado::I32, 0, m * TM, m * TM) &&
           qh_span(c, a[5], 1, TipoDado::I32, 0, m, m) &&
           qh_span(c, a[6], 2, TipoDado::F32, 0, m * q3::CAB_KV * P * O, m * q3::CAB_KV * P * O) &&
           qh_span(c, a[7], 2, TipoDado::F32, 0, m * q3::CAB_KV * P * q3::Q_POR_KV * 2,
                   m * q3::CAB_KV * P * q3::Q_POR_KV * 2);
}

/**
 * Parâmetros da atenção parcial da primitiva a partir dos acessos (qh_contrato_atender), uniformes.
 *
 * @param c configuração do runtime
 * @param t tarefa
 * @return q3::ParamAtencao: q, caches, tabela, ids, contagem, parciais, P e tiles por parte
 */
__device__ inline q3::ParamAtencao qh_param_atender(const ConfigRuntime& c, const TarefaGPU& t) {
    const auto* a = c.acessos + t.acessos_inicio;
    q3::ParamAtencao p{};
    p.tiles_por_parte = qh_uni(int(parametro(c, t, Parametro::QSA_BLOCK_N)));
    p.partes = qh_uni(int(parametro(c, t, Parametro::PARTES)));
    p.q = qh_uni(qh_base<const uint16_t>(c, a[0]));
    p.cache_k = qh_uni(qh_base<const uint16_t>(c, a[1]));
    p.cache_v = qh_uni(qh_base<const uint16_t>(c, a[2]));
    p.tabela = qh_uni(qh_base<const int>(c, a[3]));
    p.passo_tabela = qh_uni(int(parametro(c, t, Parametro::TAMANHO)));
    p.ids = qh_uni(qh_base<const int>(c, a[4]));
    p.contagem = qh_uni(qh_base<const int>(c, a[5]));
    p.parc_o = qh_uni(qh_base<float>(c, a[6]));
    p.parc_ml = qh_uni(qh_base<float>(c, a[7]));
    return p;
}

/**
 * Parâmetros da combinação da primitiva a partir dos acessos (qh_contrato_combinar), uniformes.
 *
 * @param c configuração do runtime
 * @param t tarefa
 * @return q3::ParamAtencao: parciais, contagem, entrada (gate), y, P e tiles por parte
 */
__device__ inline q3::ParamAtencao qh_param_combinar(const ConfigRuntime& c, const TarefaGPU& t) {
    const auto* a = c.acessos + t.acessos_inicio;
    q3::ParamAtencao p{};
    p.tiles_por_parte = qh_uni(int(parametro(c, t, Parametro::QSA_BLOCK_N)));
    p.partes = qh_uni(int(parametro(c, t, Parametro::PARTES)));
    p.parc_o = qh_uni(qh_base<float>(c, a[0]));
    p.parc_ml = qh_uni(qh_base<float>(c, a[1]));
    p.contagem = qh_uni(qh_base<const int>(c, a[2]));
    p.entrada = qh_uni(qh_base<const float>(c, a[3]));
    p.y = qh_uni(qh_base<uint16_t>(c, a[4]));
    return p;
}

/**
 * Um passo da atenção parcial em bloco de linhas: o Q de (linha, cabeça KV) vai para a arena e a wave w faz a parte
 * (grupo + w) pela qsa_atencao_onda da F3.
 *
 * @param c configuração do runtime
 * @param t tarefa (qh_contrato_atender)
 * @param pb primeira parte do grupo de 4
 * @param m linha
 * @return void
 * @llmdoc A conta de cada (parte, cabeça, linha) é a do kernel isolado (mesmos tiles por parte, mesma ordem); a tarefa
 *   em bloco só põe as linhas vizinhas da mesma parte uma logo depois da outra (MTP e prefill: a seleção das linhas
 *   vizinhas cobre quase os mesmos tokens, e a K/V relida vem do L2/MALL). Arena: Q [16][256] BF16 em 0 e P
 *   [4][16][16] F32 em 8192 (os endereços das linhas de V vêm por readlane, sem tabela na arena). Barreiras antes de
 *   cada cópia do Q e no fim.
 */
__device__ __noinline__ void qh_atender_passo(const ConfigRuntime& c, const TarefaGPU& t, int pb, int m) {
    const q3::ParamAtencao p = qh_param_atender(c, t);
    auto* q_lds = reinterpret_cast<uint16_t(*)[q3::DIM]>(mk_lds_compart);
    auto* p_lds = reinterpret_cast<float(*)[q3::TILE][q3::TILE]>(mk_lds_compart + 8192);
    const int onda = int(threadIdx.x >> 5), g = qh_uni(t.cabeca);
    const int pf = qh_uni(int(parametro(c, t, Parametro::K_INICIO) + parametro(c, t, Parametro::K_QUANTIDADE)));
    pb = qh_uni(pb);
    m = qh_uni(m);
    __syncthreads();
    q3::qsa_atencao_copiar_q(p, q_lds, g, m);
    __syncthreads();
    if (pb + onda < pf) q3::qsa_atencao_onda(p, q_lds, p_lds[onda], pb + onda, g, m);
}

/**
 * Atenção parcial em bloco de linhas: laço dos grupos de 4 partes e, em cada um, das linhas do bloco
 * (qh_atender_passo).
 *
 * @param c configuração do runtime
 * @param t tarefa (qh_contrato_atender)
 * @return void
 * @llmdoc Barreira no fim: a arena fica livre para a próxima tarefa do CTA.
 */
__device__ __noinline__ void executar_qsahc_atender(const ConfigRuntime& c, const TarefaGPU& t) {
    const int p0 = qh_uni(int(parametro(c, t, Parametro::K_INICIO))),
              pf = p0 + qh_uni(int(parametro(c, t, Parametro::K_QUANTIDADE)));
    const int m0 = qh_uni(int(t.inicio)), mf = qh_uni(int(t.inicio + t.quantidade));
    #pragma unroll 1
    for (int pb = p0; pb < pf; pb += q3::ONDAS_ATENCAO)
        #pragma unroll 1
        for (int m = m0; m < mf; ++m) qh_atender_passo(c, t, pb, m);
    __syncthreads();
}

/**
 * Contrato da combinação das parciais com o gate (SOMAR_PARCIAIS, CORPO 37).
 *
 * @param c configuração do runtime
 * @param t tarefa (inicio/quantidade = pares i = linha·24 + cabeça Q)
 * @return bool
 * @llmdoc 5 acessos: a0 parciais O e a1 máximos/denominadores F32 inteiros (ler; os mesmos tamanhos da atenção); a2
 *   contagem I32 [M]; a3 entrada F32 [M][13952] inteira (o gate); a4 y BF16 (início·256, q·256) de [M][6144].
 *   Parâmetros M, PARTES = P (≤ 256), QSA_BLOCK_N.
 */
__device__ bool qh_contrato_combinar(const ConfigRuntime& c, const TarefaGPU& t) {
    const auto* a = c.acessos + t.acessos_inicio;
    const uint64_t m = parametro(c, t, Parametro::M), P = parametro(c, t, Parametro::PARTES),
                   tp = parametro(c, t, Parametro::QSA_BLOCK_N), ini = t.inicio, q = t.quantidade;
    constexpr uint64_t O = uint64_t(q3::Q_POR_KV) * q3::DIM, D = uint64_t(q3::DIM);
    if (t.acessos_quantidade != 5 || !m || m > 64 || !P || P > 256 || !tp ||
        P * tp * q3::TILE < uint64_t(q3::TOKENS_MAX) || !q || ini + q > m * q3::CAB_Q)
        return false;
    return qh_span(c, a[0], 1, TipoDado::F32, 0, m * q3::CAB_KV * P * O, m * q3::CAB_KV * P * O) &&
           qh_span(c, a[1], 1, TipoDado::F32, 0, m * q3::CAB_KV * P * q3::Q_POR_KV * 2,
                   m * q3::CAB_KV * P * q3::Q_POR_KV * 2) &&
           qh_span(c, a[2], 1, TipoDado::I32, 0, m, m) &&
           qh_span(c, a[3], 1, TipoDado::F32, 0, m * QSAHC_LINHAS_ENTRADA, m * QSAHC_LINHAS_ENTRADA) &&
           qh_span(c, a[4], 2, TipoDado::BF16, ini * D, q * D, m * QSAHC_Q);
}

/**
 * Combinação das parciais e gate de cada par (linha, cabeça Q) da tarefa: qsa_combinar_cabeca da F3, uma wave por
 * par (NT = 32) quando a quantidade é múltipla de 4, senão o CTA inteiro por par (NT = 128).
 *
 * @param c configuração do runtime
 * @param t tarefa (qh_contrato_combinar)
 * @return void
 * @llmdoc Com 4 pares por vez a wave w faz o par início + 4k + w, com os seus pesos [256] e somas de wave [8] na
 *   arena (4 regiões de 264 floats): o persistente tem 4 waves por SIMD, e o par por wave põe 8 dims por thread com
 *   cargas independentes no laço das partes (o par por CTA deixava 2). A conta de cada par é a mesma com NT = 32 e
 *   128 (ver qsa_combinar_cabeca), então os bits não mudam. Barreira antes e depois de cada passo.
 */
__device__ __noinline__ void executar_qsahc_combinar(const ConfigRuntime& c, const TarefaGPU& t) {
    static_assert(4u * (256u + 8u) * sizeof(float) <= MK_LDS_COMPART_BYTES, "pesos e somas de 4 pares na arena");
    const q3::ParamAtencao p = qh_param_combinar(c, t);
    float* peso_s = reinterpret_cast<float*>(mk_lds_compart);
    const uint32_t ini = uint32_t(qh_uni(int(t.inicio))), q = uint32_t(qh_uni(int(t.quantidade)));
    if (q % 4u == 0) {
        const int onda = int(threadIdx.x >> 5), lane = int(threadIdx.x & 31u);
        float* peso_w = peso_s + onda * (256 + 8);
        #pragma unroll 1
        for (uint32_t i0 = ini; i0 < ini + q; i0 += 4) {
            __syncthreads();
            const int i = int(i0) + onda;
            q3::qsa_combinar_cabeca<32>(p, peso_w, peso_w + 256, i % q3::CAB_Q, i / q3::CAB_Q, lane);
        }
    } else {
        float* den = peso_s + 256;
        #pragma unroll 1
        for (uint32_t i = ini; i < ini + q; ++i) {
            __syncthreads();
            q3::qsa_combinar_cabeca<128>(p, peso_s, den, int(i % q3::CAB_Q), int(i / q3::CAB_Q), int(threadIdx.x));
        }
    }
    __syncthreads();
}

/**
 * Contrato das normas HC da F3 (NORMA CORPO 1 com o resíduo FP32): norma (3 acessos) ou combine + norma (6).
 *
 * @param c configuração do runtime
 * @param t tarefa (inicio/quantidade = pares i = linha·4 + ramo)
 * @return bool
 * @llmdoc Norma: a0 resíduo F32 (início·2560, q·2560) de [M][10240]; a1 peso da norma F32 [10240]; a2 normado BF16
 *   (início·2560, q·2560) de [M][10240]. Combine + norma: a0 resíduo F32 (span); a1 saída do bloco F32 [M][2560]
 *   inteira; a2 logits do inject F32 [M][4] inteiros; a3 resíduo novo F32 (span); a4 peso da norma; a5 normado BF16
 *   (span). Parâmetro M.
 */
__device__ bool qh_contrato_hc_norma(const ConfigRuntime& c, const TarefaGPU& t) {
    const auto* a = c.acessos + t.acessos_inicio;
    const uint64_t m = parametro(c, t, Parametro::M), ini = t.inicio, q = t.quantidade;
    constexpr uint64_t H = uint64_t(q3::HIDDEN);
    const uint64_t R = m * QSAHC_RESIDUO;
    if (t.opcode != uint32_t(Opcode::NORMA) || !m || m > 64 || !q || ini + q > m * q3::HC || blockDim.x != 128u) return false;
    if (t.acessos_quantidade == 3)
        return qh_span(c, a[0], 1, TipoDado::F32, ini * H, q * H, R) &&
               qh_span(c, a[1], 1, TipoDado::F32, 0, QSAHC_RESIDUO, QSAHC_RESIDUO) &&
               qh_span(c, a[2], 2, TipoDado::BF16, ini * H, q * H, R);
    return t.acessos_quantidade == 6 && qh_span(c, a[0], 1, TipoDado::F32, ini * H, q * H, R) &&
           qh_span(c, a[1], 1, TipoDado::F32, 0, m * H, m * H) &&
           qh_span(c, a[2], 1, TipoDado::F32, 0, m * q3::HC, m * q3::HC) &&
           qh_span(c, a[3], 2, TipoDado::F32, ini * H, q * H, R) && a[3].buffer != a[0].buffer &&
           qh_span(c, a[4], 1, TipoDado::F32, 0, QSAHC_RESIDUO, QSAHC_RESIDUO) &&
           qh_span(c, a[5], 2, TipoDado::BF16, ini * H, q * H, R);
}

/**
 * Normas HC da F3 de cada par (linha, ramo) da tarefa: hc_normar_ramo<COMBINAR, 128, true>.
 *
 * @param c configuração do runtime
 * @param t tarefa (qh_contrato_hc_norma)
 * @return void
 * @llmdoc Somas das 8 waves virtuais na arena; barreira antes de cada par e no fim. ANTECIPAR verdadeiro: as cargas
 *   de x, y e peso da linha saem antes da primeira gravação (no COMBINAR eram 20 idas e voltas em série por onda);
 *   os buffers lidos e gravados são distintos no contrato (a3 != a0 conferido acima; normado BF16 em banco próprio).
 */
__device__ __noinline__ void executar_qsahc_hc_norma(const ConfigRuntime& c, const TarefaGPU& t) {
    const auto* a = c.acessos + t.acessos_inicio;
    q3::ParamHCNorma p{};
    const bool combinar = t.acessos_quantidade == 6;
    p.x = qh_uni(qh_base<const float>(c, a[0]));
    if (combinar) {
        p.y_bloco = qh_uni(qh_base<const float>(c, a[1]));
        p.inject = qh_uni(qh_base<const float>(c, a[2]));
        p.x_saida = qh_uni(qh_base<float>(c, a[3]));
        p.w_norma = qh_uni(qh_base<const float>(c, a[4]));
        p.normado = qh_uni(qh_base<uint16_t>(c, a[5]));
    } else {
        p.w_norma = qh_uni(qh_base<const float>(c, a[1]));
        p.normado = qh_uni(qh_base<uint16_t>(c, a[2]));
    }
    float* parciais = reinterpret_cast<float*>(mk_lds_compart);
    #pragma unroll 1
    for (uint32_t i = t.inicio; i < t.inicio + t.quantidade; ++i) {
        __syncthreads();
        if (combinar) q3::hc_normar_ramo<true, 128, true>(p, parciais, int(i % q3::HC), int(i / q3::HC));
        else q3::hc_normar_ramo<false, 128, true>(p, parciais, int(i % q3::HC), int(i / q3::HC));
    }
    __syncthreads();
}

/**
 * Contrato das tarefas HC da F3 (qsahc_hc_forma verdadeira).
 *
 * @param c configuração do runtime
 * @param t tarefa
 * @return bool
 * @llmdoc GEMM: down+inject 324 x 10240, down do mixer final 320 x 10240 ou up+mistura 10240 x 320; NORMA: norma ou
 *   combine + norma.
 */
__device__ __noinline__ bool qsahc_hc_validar(const ConfigRuntime& c, const TarefaGPU& t) {
    if (t.opcode == uint32_t(Opcode::GEMM)) {
        const QhGemv cls = qh_gemv_classe(parametro(c, t, Parametro::N), parametro(c, t, Parametro::K));
        return (cls == QhGemv::HC_BAIXO || cls == QhGemv::HC_FINAL || cls == QhGemv::HC_CIMA) &&
               qh_contrato_gemv(c, t, cls);
    }
    return qh_contrato_hc_norma(c, t);
}

/**
 * Executa uma tarefa HC da F3 (contrato já aceito por qsahc_hc_validar).
 *
 * @param c configuração do runtime
 * @param t tarefa
 * @return void
 */
__device__ __forceinline__ void qsahc_hc_executar(const ConfigRuntime& c, const TarefaGPU& t) {
    if (t.opcode == uint32_t(Opcode::GEMM)) executar_qsahc_gemv(c, t);
    else executar_qsahc_hc_norma(c, t);
}

/**
 * Contrato das tarefas QSA da F3 (CORPO 37), pelo opcode.
 *
 * @param c configuração do runtime
 * @param t tarefa
 * @return bool
 * @llmdoc GEMM: entrada 13952 x 2560 ou o_proj 2560 x 6144; QSA_PREPARAR; QSA_PONTUAR; QSA_SELECIONAR; QSA_ATENDER;
 *   SOMAR_PARCIAIS (combinação). Outro opcode: recusado (DESCRITOR_INVALIDO).
 */
__device__ __noinline__ bool qsahc_qsa_validar(const ConfigRuntime& c, const TarefaGPU& t) {
    if (blockDim.x != 128u) return false;
    switch (static_cast<Opcode>(t.opcode)) {
    case Opcode::GEMM: {
        const QhGemv cls = qh_gemv_classe(parametro(c, t, Parametro::N), parametro(c, t, Parametro::K));
        return (cls == QhGemv::QSA_ENTRADA || cls == QhGemv::QSA_SAIDA) && qh_contrato_gemv(c, t, cls);
    }
    case Opcode::QSA_PREPARAR: return qh_contrato_preparar(c, t);
    case Opcode::QSA_PONTUAR: return qh_contrato_pontuar(c, t);
    case Opcode::QSA_SELECIONAR: return qh_contrato_selecionar(c, t);
    case Opcode::QSA_ATENDER: return qh_contrato_atender(c, t);
    case Opcode::SOMAR_PARCIAIS: return qh_contrato_combinar(c, t);
    default: return false;
    }
}

/**
 * Executa uma tarefa QSA da F3 (contrato já aceito por qsahc_qsa_validar).
 *
 * @param c configuração do runtime
 * @param t tarefa
 * @return void
 */
__device__ __forceinline__ void qsahc_qsa_executar(const ConfigRuntime& c, const TarefaGPU& t) {
    switch (static_cast<Opcode>(t.opcode)) {
    case Opcode::GEMM: executar_qsahc_gemv(c, t); return;
    case Opcode::QSA_PREPARAR: executar_qsahc_preparar(c, t); return;
    case Opcode::QSA_PONTUAR: executar_qsahc_pontuar(c, t); return;
    case Opcode::QSA_SELECIONAR:
        // teto de grupos do programa (uniforme): até 12288 a seleção de sempre; acima, os mapas de bits em janelas
        if (parametro(c, t, Parametro::GRUPOS) > uint64_t(q3::GRUPOS_SELECAO_MAX)) executar_qsahc_selecionar_janelas(c, t);
        else executar_qsahc_selecionar(c, t);
        return;
    case Opcode::QSA_ATENDER: executar_qsahc_atender(c, t); return;
    case Opcode::SOMAR_PARCIAIS: executar_qsahc_combinar(c, t); return;
    default: return;
    }
}
