/**
 * Corpo do roteador top-10 de 512 experts do core persistente (PORTE-395 INTEG, gfx1151, wave32): a implementação da
 * F3-MoE (corpo_router + parte de top-k do corpo_topk de moe_w4a16_device.h, d0784be4) adaptada ao contrato da
 * interface congelada da bancada (interface_roteador.h) e ao contrato do core descrito abaixo.
 *
 * Responsabilidades:
 * - escores: logits[m][e] = h[m]·W_gate[e] em FP32 (BF16 × BF16 exato, soma FP32 na ordem do corpo_router da F3:
 *   10 cargas b128 por lane, 8 fmaf por carga em cadeia, redução das 32 lanes por DPP row_xmask + v_permlanex16),
 *   8 linhas de W_gate por tarefa, 2 por wave: no M1 as duas avançam juntas em duas metades de K; nos demais M,
 *   uma por vez, todos os tokens com o peso da linha em registrador. h fica na LDS uma vez por tarefa até M_LDS
 *   tokens (acima disso é lido da global por linha, como antes da MOE-M1);
 * - cauda (último bloco que termina, contador atômico na área de trabalho): softmax FP32 dos 512, top-10 por torneio
 *   na wave com desempate pelo menor índice, pesos renormalizados FP32; grava ids [M][10] e pesos [M][10] em ordem
 *   de seleção (score decrescente).
 *
 * Contrato do core para este arquivo (o vencedor da bancada entra trocando este arquivo pela macro MK_ROTEADOR_ARQUIVO
 * do persistente.hip; a interface e o contrato numérico são os de interface_roteador.h):
 * - namespace `candidato`, com BLOCO (tem de ser 128: a CTA do core), blocos(m) (tarefas ROTEADOR do passo, 1..4096),
 *   BYTES_TRABALHO (área global do arquivo; o core acrescenta a sua linha de 128 B depois dela), LDS_BYTES (bytes da
 *   arena LDS-UNICA que rotear usa, ≤ 18.432) e `rotear(e, m, bloco, lds)`;
 * - M é de execução, 1..64 (decode M = 1/4 e prefill em blocos de até 64), e não parâmetro de template;
 * - o índice do bloco vem por argumento (no core, blockIdx é a CTA persistente) e a LDS é a arena recebida (nada de
 *   __shared__ no arquivo: a LDS do kernel é a soma dos __shared__ de todos os corpos);
 * - as `blocos(m)` tarefas rodam em CTAs e em ordem quaisquer, sem garantia de co-residência: nenhuma espera entre
 *   blocos; o "último que termina faz a etapa final" vale;
 * - a área de trabalho chega zerada no primeiro passo (o host zera na carga) e o arquivo a deixa como a achou nos
 *   contadores (o último bloco zera o seu): o programa estático reusa o binding em todos os passos e camadas;
 * - todas as 128 threads entram e saem de `rotear`.
 *
 * @package megakernel.native.gfx1151.f3_moe
 * @llmdoc Incluído no topo do persistente.hip pela macro MK_ROTEADOR_ARQUIVO (padrão este arquivo), fora de namespace,
 *     depois de moe_w4a16_device.h (reusa trocar_xor e somar_grupo da F3, as mesmas operações da primitiva isolada).
 *     A tarefa ROTEADOR (moe_w4a16.h) chama `candidato::rotear`. Com h = BF16 e a primitiva isolada alimentada com o
 *     mesmo h estendido a FP32, ids e pesos saem bit a bit iguais aos do corpo_router + corpo_topk da F3.
 *     Os escores do MoE em lote real (B7.1) ficam declarados sem condicional: o lote real é propriedade do modelo
 *     (propriedades_modelo::LOTE_REAL_MOE, ligado no Qwen3.8-Flash-Next e desligado no Qwen4-35B-A3B) e só a tarefa
 *     ROTEADOR do persistente os chama, dentro de `if constexpr`; a DLL também inclui este arquivo, mas nela o lote
 *     real não existe e ninguém os chama, então não geram código.
 */
#pragma once
#include <hip/hip_runtime.h>
#include <cstdint>
#include "interface_roteador.h"
#include "moe_w4a16_device.h"

// interface_roteador.h é a cópia congelada da bancada e guarda os seus próprios literais de OCULTO, EXPERTS e TOPK; a
// amarra com o cabeçalho único fica aqui, no corpo padrão do core, para a troca de modelo falhar na compilação até a
// cópia da bancada ser trocada junto.
static_assert(roteador::OCULTO == uint32_t(dimensoes_modelo::OCULTO) &&
                  roteador::EXPERTS == uint32_t(dimensoes_modelo::EXPERTS) &&
                  roteador::TOPK == uint32_t(dimensoes_modelo::TOPK),
              "interface_roteador.h (cópia da bancada) diferente do dimensoes_modelo.h");

namespace candidato {

constexpr uint32_t BLOCO = 128;                          ///< threads por tarefa (a CTA do core)
constexpr uint32_t ONDAS = BLOCO / 32;                   ///< waves por tarefa
constexpr uint32_t LINHAS_POR_ONDA = 2;            ///< linhas de W_gate por wave (a conta por linha não muda)
constexpr uint32_t LINHAS_POR_BLOCO = ONDAS * LINHAS_POR_ONDA;
constexpr uint32_t M_MAXIMO = 64;                        ///< tokens por passo admitidos
constexpr uint64_t BYTES_CONTADOR = 128;                 ///< linha do contador de blocos (início da área)
constexpr uint64_t BYTES_TRABALHO = BYTES_CONTADOR + uint64_t(M_MAXIMO) * roteador::EXPERTS * 4;  ///< + logits FP32
constexpr uint32_t M_LDS_ARENA = 3;                      ///< linhas de h que cabem na arena depois da marca
constexpr uint32_t M_LDS = 4;                            ///< tokens com h na LDS (até 3 na arena + 1 na FOLHA)
constexpr uint32_t BYTES_MARCA = 128;                    ///< linha da palavra do "último bloco" (início da arena)
constexpr uint32_t LDS_BYTES = BYTES_MARCA + M_LDS_ARENA * roteador::OCULTO * 2;  ///< marca + h BF16 [3][OCULTO] na arena
constexpr uint32_t CARGAS_K = roteador::OCULTO / 256;    ///< cargas b128 por lane e linha de W_gate
constexpr uint32_t METADE_K = CARGAS_K / 2;              ///< meia linha no caminho M = 1
constexpr uint32_t EXP_POR_LANE = roteador::EXPERTS / 32; ///< experts mantidos por lane na cauda
constexpr uint32_t M_LOTE_REAL_MAX = 16;                 ///< teto de tokens do streaming KT=256 (J2/J3/J4: M = 8, 12, 16)
constexpr uint32_t KT_LOTE_REAL = 256;                   ///< largura de streaming em K (BF16) na arena LDS
constexpr uint32_t B128_KT_LOTE = KT_LOTE_REAL / 8;      ///< blocos de 8 BF16 (uint4) por token em cada fatia KT
static_assert(roteador::OCULTO % KT_LOTE_REAL == 0, "roteador lote real: OCULTO múltiplo de KT=256");
static_assert(BYTES_MARCA + 2u * M_LOTE_REAL_MAX * KT_LOTE_REAL * 2u <= 18432u - 16u,
              "roteador lote real: buffer duplo KT=256 x M=16 cabe na arena LDS-UNICA");
static_assert(roteador::OCULTO % 256 == 0 && CARGAS_K % 2 == 0, "roteador: OCULTO múltiplo de 512");
static_assert(roteador::EXPERTS % 32 == 0, "roteador: EXPERTS múltiplo de 32");

/**
 * Tarefas ROTEADOR do passo.
 *
 * @param m tokens (1..64; não muda a partição)
 * @return uint32_t 64 (512 linhas / 8 por tarefa: uma rodada no grid de 80; com 4 linhas, 128 tarefas em duas
 *     rodadas, o ROTEADOR M = 1 levava 84 contra 74 µs, WSL)
 * @llmdoc As linhas são fixas por tarefa; os M tokens passam todos pelo peso em registrador.
 */
constexpr uint32_t blocos(uint32_t /*m*/) { return roteador::EXPERTS / LINHAS_POR_BLOCO; }

/**
 * Logits FP32 da área de trabalho ([M][512], depois do contador).
 *
 * @param e entradas do lançamento
 * @return ponteiro dos logits
 * @llmdoc Gravados pelos escores de todos os blocos e lidos pela cauda do último.
 */
__device__ __forceinline__ float* logits(const roteador::EntradaRoteador& e) {
    return reinterpret_cast<float*>(static_cast<unsigned char*>(e.trabalho) + BYTES_CONTADOR);
}

/**
 * Soma em cadeia dos 8 produtos BF16 × BF16 de uma carga b128 (a ordem do corpo_router da F3).
 *
 * @param v 8 pesos BF16 da lane (elementos 8c..8c+7 da linha)
 * @param xb 8 valores BF16 de h da lane (os mesmos elementos)
 * @param s acumulador FP32 (atualizado)
 * @return void
 * @llmdoc fmaf(peso, x, s) nos pares (lo, hi) de x, y, z, w; é a mesma cadeia por lane de antes da frente MOE-M1,
 *     então os escores não mudam de bits.
 */
__device__ __forceinline__ void acumular_b128(const uint4 v, const uint4 xb, float& s) {
    s = fmaf(__uint_as_float(v.x << 16), __uint_as_float(xb.x << 16), s);
    s = fmaf(__uint_as_float(v.x & 0xffff0000u), __uint_as_float(xb.x & 0xffff0000u), s);
    s = fmaf(__uint_as_float(v.y << 16), __uint_as_float(xb.y << 16), s);
    s = fmaf(__uint_as_float(v.y & 0xffff0000u), __uint_as_float(xb.y & 0xffff0000u), s);
    s = fmaf(__uint_as_float(v.z << 16), __uint_as_float(xb.z << 16), s);
    s = fmaf(__uint_as_float(v.z & 0xffff0000u), __uint_as_float(xb.z & 0xffff0000u), s);
    s = fmaf(__uint_as_float(v.w << 16), __uint_as_float(xb.w << 16), s);
    s = fmaf(__uint_as_float(v.w & 0xffff0000u), __uint_as_float(xb.w & 0xffff0000u), s);
}

/**
 * Escores de uma linha da wave para os M tokens, com h vindo de `h_base` (LDS ou global).
 *
 * @param w pesos da linha (10 b128 por lane, já carregados)
 * @param h_base h BF16 [M][2560] (b128), na LDS ou na global
 * @param m tokens
 * @param lg logits da área de trabalho
 * @param r linha de W_gate
 * @param lane lane da wave
 * @return void
 * @llmdoc Por token: 10 cargas de h e a cadeia de fmaf na ordem de sempre, depois f3moe::somar_grupo<32>.
 */
template <class P>
__device__ __forceinline__ void escores_linha(const uint4 (&w)[roteador::OCULTO / 256], P h_base, uint32_t m, float* lg,
                                              uint32_t r, uint32_t lane) {
#pragma unroll 1
    for (uint32_t mm = 0; mm < m; ++mm) {
        P xm = h_base + size_t(mm) * (roteador::OCULTO / 8);
        float s = 0.f;
#pragma unroll
        for (uint32_t c = 0; c < roteador::OCULTO / 256; ++c) acumular_b128(w[c], xm[c * 32 + lane], s);
        s = f3moe::somar_grupo<32>(s);
        if (lane == 0) lg[size_t(mm) * roteador::EXPERTS + r] = s;
    }
}

/**
 * Escores de uma linha da wave para os M tokens, com h bipartido entre arena (linhas 0..2) e FOLHA (linha 3).
 *
 * @param w pesos da linha (CARGAS_K b128 por lane, já carregados)
 * @param h_arena h BF16 [0..2][OCULTO] na arena LDS
 * @param h_folha h BF16 [3][OCULTO] na FOLHA LDS
 * @param m tokens (2..4)
 * @param lg logits da área de trabalho
 * @param r linha de W_gate
 * @param lane lane da wave
 * @return void
 * @llmdoc A2.3: elimina releituras globais de h em M = 4 (verify MTP) usando lds_folha para a 4ª linha (δ = 0).
 */
__device__ __forceinline__ void escores_linha_lds_bipartida(const uint4 (&w)[CARGAS_K], const uint4* h_arena,
                                                            const uint4* h_folha, uint32_t m, float* lg,
                                                            uint32_t r, uint32_t lane) {
#pragma unroll 1
    for (uint32_t mm = 0; mm < m; ++mm) {
        const uint4* xm = (mm < M_LDS_ARENA) ? (h_arena + size_t(mm) * (roteador::OCULTO / 8)) : h_folha;
        float s = 0.f;
#pragma unroll
        for (uint32_t c = 0; c < CARGAS_K; ++c) acumular_b128(w[c], xm[c * 32 + lane], s);
        s = f3moe::somar_grupo<32>(s);
        if (lane == 0) lg[size_t(mm) * roteador::EXPERTS + r] = s;
    }
}

/**
 * Escores das 8 linhas de W_gate na forma por vagas (V = 2, 3 ou 4 vagas de 4 tokens, total 8/12/16 tokens) com
 * streaming de h em blocos KT = 256 BF16 na arena LDS (buffer duplo) e leitura única de W_gate por linha.
 *
 * @tparam V número de vagas do lote (2, 3 ou 4)
 * @param h_vagas ponteiros de ativação BF16 [4][OCULTO] de cada vaga
 * @param w_ptr pesos W_gate BF16 [EXPERTS][OCULTO] compartilhados
 * @param lg_vagas ponteiros de saída de logits FP32 [4][EXPERTS] de cada vaga
 * @param bloco índice da tarefa ROTEADOR (0..blocos(4) - 1)
 * @param lds arena LDS-UNICA (streaming inicia em lds + BYTES_MARCA)
 * @return void
 * @llmdoc B7.1a: lê cada linha de W_gate 1x para todas as V vagas sem cópia de ativação e sem alterar TSV/VRAM;
 *     acumulação FP32 na mesma ordem crescente de K de escores_linha (δ = 0 exato).
 */
template <uint32_t V>
__device__ __forceinline__ void escores_lote_vagas_streaming_lds(const uint16_t* const (&h_vagas)[V],
                                                                 const uint16_t* w_ptr, float* const (&lg_vagas)[V],
                                                                 uint32_t bloco, unsigned char* lds) {
    static_assert(V >= 2u && V <= 4u && 4u * V <= M_LOTE_REAL_MAX,
                  "roteador por vagas: V deve ser 2, 3 ou 4 (4*V <= 16)");
    constexpr uint32_t M_TOT = 4u * V;
    const uint32_t onda = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t r0 = (bloco * ONDAS + onda) * LINHAS_POR_ONDA;
    const uint4* w0_row = reinterpret_cast<const uint4*>(w_ptr + size_t(r0) * roteador::OCULTO);
    const uint4* w1_row = reinterpret_cast<const uint4*>(w_ptr + size_t(r0 + 1u) * roteador::OCULTO);
    constexpr uint32_t B128_LINHA = roteador::OCULTO / 8;
    constexpr uint32_t STRIDE_BUF = M_TOT * B128_KT_LOTE;
    uint4* buf_base = reinterpret_cast<uint4*>(lds + BYTES_MARCA);

    auto ptr_vaga = [](const uint16_t* const (&arr)[V], uint32_t v) -> const uint16_t* {
        if constexpr (V == 2u) return v == 0u ? arr[0] : arr[1];
        else if constexpr (V == 3u) return v == 0u ? arr[0] : (v == 1u ? arr[1] : arr[2]);
        else return v < 2u ? (v == 0u ? arr[0] : arr[1]) : (v == 2u ? arr[2] : arr[3]);
    };
    auto lg_vaga = [](float* const (&arr)[V], uint32_t v) -> float* {
        if constexpr (V == 2u) return v == 0u ? arr[0] : arr[1];
        else if constexpr (V == 3u) return v == 0u ? arr[0] : (v == 1u ? arr[1] : arr[2]);
        else return v < 2u ? (v == 0u ? arr[0] : arr[1]) : (v == 2u ? arr[2] : arr[3]);
    };

    auto carregar_fatia_h = [&](uint32_t c_idx, uint4* dst) {
        constexpr uint32_t TOTAL = M_TOT * B128_KT_LOTE;
#pragma unroll 1
        for (uint32_t i = threadIdx.x; i < TOTAL; i += BLOCO) {
            const uint32_t tok = i / B128_KT_LOTE;
            const uint32_t q = i - tok * B128_KT_LOTE;
            const uint32_t v = tok >> 2;
            const uint32_t dm = tok & 3u;
            const uint4* h_glb = reinterpret_cast<const uint4*>(ptr_vaga(h_vagas, v));
            dst[i] = h_glb[size_t(dm) * B128_LINHA + size_t(c_idx) * B128_KT_LOTE + q];
        }
    };

    float s0[M_TOT], s1[M_TOT];
#pragma unroll
    for (uint32_t mm = 0; mm < M_TOT; ++mm) {
        s0[mm] = 0.f;
        s1[mm] = 0.f;
    }

    carregar_fatia_h(0u, buf_base);
    __syncthreads();

#pragma unroll 1
    for (uint32_t c = 0; c < CARGAS_K; ++c) {
        const uint4* buf_atual = buf_base + (c & 1u) * STRIDE_BUF;
        const uint4 wv0 = w0_row[c * 32u + lane];
        const uint4 wv1 = w1_row[c * 32u + lane];
        if (c + 1u < CARGAS_K) carregar_fatia_h(c + 1u, buf_base + ((c + 1u) & 1u) * STRIDE_BUF);
        __builtin_amdgcn_sched_barrier(0);
#pragma unroll
        for (uint32_t mm = 0; mm < M_TOT; ++mm) {
            const uint4 xb = buf_atual[mm * B128_KT_LOTE + lane];
            acumular_b128(wv0, xb, s0[mm]);
            acumular_b128(wv1, xb, s1[mm]);
        }
        __syncthreads();
    }

#pragma unroll
    for (uint32_t mm = 0; mm < M_TOT; ++mm) {
        const float v0 = f3moe::somar_grupo<32>(s0[mm]);
        const float v1 = f3moe::somar_grupo<32>(s1[mm]);
        if (lane == 0) {
            const uint32_t v = mm >> 2;
            const uint32_t dm = mm & 3u;
            float* lg_dst = lg_vaga(lg_vagas, v);
            lg_dst[size_t(dm) * roteador::EXPERTS + r0] = v0;
            lg_dst[size_t(dm) * roteador::EXPERTS + r0 + 1u] = v1;
        }
    }
}

/**
 * Escores das 8 linhas de W_gate da tarefa para os M tokens.
 *
 * @param e entradas (h BF16 [M][OCULTO], w_gate BF16 [EXPERTS][OCULTO], trabalho)
 * @param m tokens
 * @param bloco tarefa (0..blocos(m) − 1)
 * @param lds arena LDS-UNICA (h BF16 [0..2][OCULTO] depois da marca, quando m ≤ M_LDS efetivo)
 * @param lds_folha região FOLHA opcional para a 4ª linha de h em M = 4 (A2.3; nullptr mantém M_LDS = 3)
 * @return void
 * @llmdoc A2.3: quando lds_folha != nullptr, M = 4 reside 100% em LDS (linhas 0..2
 *     na arena, linha 3 na FOLHA), eliminando EXPERTS releituras globais de h por camada sem mudar a ordem das FMAs.
 *     Acima de m_lds_efetivo, h é lido da global por linha (escores_linha com h_glb), nos dois modelos. O streaming
 *     KT=256 do lote real (B7.1) não passa por aqui: a tarefa ROTEADOR de moe_w4a16.h chama
 *     escores_lote_vagas_streaming_lds na forma por vagas quando propriedades_modelo::LOTE_REAL_MOE vale.
 */
__device__ __forceinline__ void escores(const roteador::EntradaRoteador& e, uint32_t m, uint32_t bloco,
                                        unsigned char* lds, unsigned char* lds_folha = nullptr) {
    const uint32_t onda = threadIdx.x / 32, lane = threadIdx.x % 32;
    float* lg = logits(e);
    uint4* h_lds = reinterpret_cast<uint4*>(lds + BYTES_MARCA);
    uint4* h_folha = reinterpret_cast<uint4*>(lds_folha);
    const uint4* h_glb = reinterpret_cast<const uint4*>(e.h);
    const uint32_t m_lds_efetivo = lds_folha != nullptr ? M_LDS : M_LDS_ARENA;
    const bool na_lds = m <= m_lds_efetivo;
    constexpr uint32_t B128_LINHA = roteador::OCULTO / 8;
    if (na_lds) {
        const uint32_t m_arena = m < M_LDS_ARENA ? m : M_LDS_ARENA;
        const uint32_t total_arena = m_arena * B128_LINHA;
        for (uint32_t i = threadIdx.x; i < total_arena; i += BLOCO) h_lds[i] = h_glb[i];
        if (m > M_LDS_ARENA && h_folha != nullptr) {
            const uint4* src3 = h_glb + size_t(M_LDS_ARENA) * B128_LINHA;
            for (uint32_t i = threadIdx.x; i < B128_LINHA; i += BLOCO) h_folha[i] = src3[i];
        }
        __syncthreads();
    }
    // @llmdoc M1: duas linhas em voo, em duas metades de K. Só 10 b128 de peso vivos, como no caminho de uma
    // linha; cada acumulador mantém c = 0..CARGAS_K-1 e os oito fmaf por c, sem repartir nem reassociar a soma.
    if (m == 1) {
        const uint32_t r = (bloco * ONDAS + onda) * LINHAS_POR_ONDA;
        float s[2] = {0.f, 0.f};
#pragma unroll 1
        for (uint32_t metade = 0; metade < 2; ++metade) {
            uint4 w[2][METADE_K];
#pragma unroll
            for (uint32_t j = 0; j < 2; ++j)
#pragma unroll
                for (uint32_t c = 0; c < METADE_K; ++c)
                    w[j][c] = reinterpret_cast<const uint4*>(e.w_gate + size_t(r + j) * roteador::OCULTO)
                        [(metade * METADE_K + c) * 32 + lane];
#pragma unroll
            for (uint32_t c = 0; c < METADE_K; ++c) {
                const uint4 h = h_lds[(metade * METADE_K + c) * 32 + lane];
#pragma unroll
                for (uint32_t j = 0; j < 2; ++j) acumular_b128(w[j][c], h, s[j]);
            }
        }
#pragma unroll
        for (uint32_t j = 0; j < 2; ++j) {
            const float soma = f3moe::somar_grupo<32>(s[j]);
            if (lane == 0) lg[r + j] = soma;
        }
        return;
    }
#pragma unroll 1
    for (uint32_t j = 0; j < LINHAS_POR_ONDA; ++j) {
        const uint32_t r = (bloco * ONDAS + onda) * LINHAS_POR_ONDA + j;
        uint4 w[CARGAS_K];
#pragma unroll
        for (uint32_t c = 0; c < CARGAS_K; ++c)
            w[c] = reinterpret_cast<const uint4*>(e.w_gate + size_t(r) * roteador::OCULTO)[c * 32 + lane];
        if (na_lds) {
            if (m <= M_LDS_ARENA) escores_linha(w, static_cast<const uint4*>(h_lds), m, lg, r, lane);
            else escores_linha_lds_bipartida(w, static_cast<const uint4*>(h_lds),
                                             static_cast<const uint4*>(h_folha), m, lg, r, lane);
        } else {
            escores_linha(w, h_glb, m, lg, r, lane);
        }
    }
}

/**
 * Um passo do torneio (prob maior; empate pelo menor índice) com a lane l ^ D.
 *
 * @param bv prob do candidato da lane (atualizada)
 * @param bi índice do candidato da lane (atualizado)
 * @return void
 * @llmdoc O F3MOE_PASSO do corpo_topk da F3, por DPP row_xmask (D < 16) ou v_permlanex16 (D = 16).
 */
template <int D> __device__ __forceinline__ void passo_torneio(float& bv, int& bi) {
    const float ov = f3moe::trocar_xor<D>(bv);
    const int oi = f3moe::trocar_xor_int<D>(bi);
    if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
}

/**
 * Softmax FP32 + top-TOPK por torneio na wave para um único token.
 *
 * @param lg logits FP32 [EXPERTS] do token
 * @param lane lane da wave (0..31)
 * @param escolhido_i saída: índices dos TOPK experts vencedores
 * @param escolhido_v saída: probabilidades softmax dos TOPK experts vencedores
 * @param soma_top saída: soma das TOPK probabilidades para renormalização
 * @return void
 * @llmdoc Compartilhado por cauda() (bancada isolada) e pela cauda fundida com tabela de slots (A2.3), com exatamente
 *     as mesmas operações FP32 e desempate pelo menor índice (δ = 0).
 */
__device__ __forceinline__ void cauda_token(const float* lg, uint32_t lane, int (&escolhido_i)[roteador::TOPK],
                                            float (&escolhido_v)[roteador::TOPK], float& soma_top) {
    float v[EXP_POR_LANE];
    float mx = -INFINITY;
#pragma unroll
    for (int j = 0; j < int(EXP_POR_LANE); ++j) {
        v[j] = lg[lane + 32 * j];
        mx = fmaxf(mx, v[j]);
    }
    mx = fmaxf(mx, f3moe::trocar_xor<1>(mx));
    mx = fmaxf(mx, f3moe::trocar_xor<2>(mx));
    mx = fmaxf(mx, f3moe::trocar_xor<4>(mx));
    mx = fmaxf(mx, f3moe::trocar_xor<8>(mx));
    mx = fmaxf(mx, f3moe::trocar_xor<16>(mx));
    float soma = 0.f;
#pragma unroll
    for (int j = 0; j < int(EXP_POR_LANE); ++j) {
        v[j] = expf(v[j] - mx);
        soma += v[j];
    }
    soma = f3moe::somar_grupo<32>(soma);
#pragma unroll
    for (int j = 0; j < int(EXP_POR_LANE); ++j) v[j] = v[j] / soma;
    soma_top = 0.f;
#pragma unroll
    for (uint32_t k = 0; k < roteador::TOPK; ++k) {
        float bv = v[0];
        int bi = int(lane);
#pragma unroll
        for (int j = 1; j < int(EXP_POR_LANE); ++j)
            if (v[j] > bv) { bv = v[j]; bi = int(lane) + 32 * j; }
        passo_torneio<1>(bv, bi);
        passo_torneio<2>(bv, bi);
        passo_torneio<4>(bv, bi);
        passo_torneio<8>(bv, bi);
        passo_torneio<16>(bv, bi);
        escolhido_v[k] = bv;
        escolhido_i[k] = bi;
        soma_top += bv;
#pragma unroll
        for (int j = 0; j < int(EXP_POR_LANE); ++j)
            if (bi == int(lane) + 32 * j) v[j] = -1.f;
    }
}

/**
 * Cauda: top-TOPK e pesos renormalizados dos M tokens a partir dos logits da área de trabalho.
 *
 * @param e entradas (trabalho com os logits completos; saídas ids e pesos)
 * @param m tokens
 * @return void
 * @llmdoc Wave w trata os tokens w, w + 4, ... chamando cauda_token.
 */
__device__ __forceinline__ void cauda(const roteador::EntradaRoteador& e, uint32_t m) {
    const uint32_t onda = threadIdx.x / 32, lane = threadIdx.x % 32;
    const float* lgb = logits(e);
#pragma unroll 1
    for (uint32_t mm = onda; mm < m; mm += ONDAS) {
        float escolhido_v[roteador::TOPK];
        int escolhido_i[roteador::TOPK];
        float soma_top = 0.f;
        cauda_token(lgb + size_t(mm) * roteador::EXPERTS, lane, escolhido_i, escolhido_v, soma_top);
#pragma unroll
        for (uint32_t k = 0; k < roteador::TOPK; ++k) {
            if (lane == k) {
                e.ids[mm * roteador::TOPK + k] = escolhido_i[k];
                e.pesos[mm * roteador::TOPK + k] = escolhido_v[k] / soma_top;
            }
        }
    }
}

/**
 * Último de `total` blocos a passar pelo contador (todas as threads recebem a resposta).
 *
 * @param contador palavra de agente (zero entre passos)
 * @param total blocos que passam pelo contador no passo
 * @param marca palavra de LDS para a resposta
 * @return bool este bloco é o último
 * @llmdoc Cada thread fecha as próprias gravações com um release de agente (no gfx11, a espera de vmcnt e vscnt, sem
 *     invalidar L0/GL1: o __threadfence seq_cst invalidava o GL1 do Shader Array em todos os blocos), barreira, a
 *     thread 0 soma 1 com release de agente; o último zera o contador (todos já somaram) e, depois da barreira, todas
 *     as threads do último fazem o acquire de agente antes de ler o que os outros blocos gravaram.
 */
__device__ __forceinline__ bool ultimo_bloco(uint32_t* contador, uint32_t total, uint32_t* marca) {
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent");
    __syncthreads();
    if (threadIdx.x == 0) {
        const uint32_t antes = __hip_atomic_fetch_add(contador, 1u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
        const bool ultimo = antes + 1 == total;
        if (ultimo) __hip_atomic_store(contador, 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
        *marca = ultimo ? 1u : 0u;
    }
    __syncthreads();
    const bool ultimo = *marca != 0;
    __syncthreads();
    if (ultimo) __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");
    return ultimo;
}

/**
 * Roteia os M tokens com suporte à região FOLHA (M_LDS = 4) para o core persistente.
 *
 * @param e entradas e saídas do passo (interface_roteador.h)
 * @param m tokens (1..64)
 * @param bloco tarefa (0..blocos(m) − 1)
 * @param lds arena LDS-UNICA
 * @param lds_folha região FOLHA LDS (opcional; nullptr opera com M_LDS = 3)
 * @return void
 * @llmdoc A2.3: mantém rotear() compatível com a bancada e permite ao core habilitar M_LDS = 4 com lds_folha.
 */
__device__ __forceinline__ void rotear_core(const roteador::EntradaRoteador& e, uint32_t m, uint32_t bloco,
                                            unsigned char* lds, unsigned char* lds_folha) {
    escores(e, m, bloco, lds, lds_folha);
    if (ultimo_bloco(static_cast<uint32_t*>(e.trabalho), blocos(m), reinterpret_cast<uint32_t*>(lds))) cauda(e, m);
}

/**
 * Roteia os M tokens: escores da tarefa e, no último bloco, a cauda (ids e pesos).
 *
 * @param e entradas e saídas do passo (interface_roteador.h)
 * @param m tokens (1..64)
 * @param bloco tarefa (0..blocos(m) − 1)
 * @param lds arena LDS-UNICA (LDS_BYTES usados: marca na primeira linha, h BF16 depois quando m ≤ M_LDS)
 * @return void
 * @llmdoc Chamado pelas 128 threads da tarefa; devolve com a LDS livre (barreira depois da última leitura da marca;
 *     as leituras de h na LDS terminam antes da primeira barreira de ultimo_bloco).
 */
__device__ __forceinline__ void rotear(const roteador::EntradaRoteador& e, uint32_t m, uint32_t bloco, unsigned char* lds) {
    rotear_core(e, m, bloco, lds, nullptr);
}

}  // namespace candidato
