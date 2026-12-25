// Conversões, redução e tipos vetoriais comuns da GDN e das densas W8A16 no gfx1151 (wave32).
//
// Responsabilidades:
// - fixar as dimensões da GDN a partir de dimensoes_modelo.h e os ponteiros de uma camada (ParametrosGDN);
// - converter BF16 e FP32, INT8 em BF16 e ler fragmentos de 16 BF16 da LDS para o WMMA;
// - somar as 32 lanes de uma wave por DPP row_xmask + v_permlanex16, sem ds_bpermute;
// - carregar 16 B de peso com ou sem a flag não temporal, sigmoide e softplus.
//
// @package megakernel.native.gfx1151.f3_gdn
// @llmdoc Device só: nenhum kernel nem alocação aqui.
#pragma once
#include <hip/hip_runtime.h>
#include <stdint.h>
#include <type_traits>
#include "../dimensoes_modelo.h"

namespace f3_gdn {

constexpr int HIDDEN = dimensoes_modelo::OCULTO;             // entrada do in_proj e saída do out_proj
constexpr int CABECAS_K = dimensoes_modelo::GDN_CABECAS_QK;  // cabeças q/k
constexpr int CABECAS_V = dimensoes_modelo::GDN_CABECAS_V;   // cabeças v (e de estado)
constexpr int DIM = dimensoes_modelo::GDN_DIM_CABECA;        // dim de cabeça (k e v)
constexpr int DK = CABECAS_K * DIM;   // 2048
constexpr int DV = CABECAS_V * DIM;   // 6144
constexpr int CANAIS_CONV = 2 * DK + DV;           // 10240
constexpr int LINHA_Z = CANAIS_CONV;               // 10240
constexpr int LINHA_A = LINHA_Z + DV;              // 16384
constexpr int LINHA_B = LINHA_A + CABECAS_V;       // 16432
constexpr int LINHAS_IN = LINHA_B + CABECAS_V;     // 16480
constexpr int HIST = 3;                            // kernel da conv − 1
constexpr int ONDA = 32;                           // wave32 do gfx1151
constexpr int ANEL_CONV = 8;                       // posições do anel da conv (potência de 2)

/**
 * Elemento do anel da conv curta que guarda a entrada de um canal numa posição.
 *
 * @param canal canal q, k ou v no leiaute de produção (0..CANAIS_CONV-1)
 * @param posicao posição antes do módulo; basta não ser negativa
 * @return uint32_t índice em F32 [ANEL_CONV][CANAIS_CONV]
 * @llmdoc Os canais de uma posição são vizinhos: ler as três do histórico traz só essas três linhas da memória, e
 *   gravar uma posição preenche linhas inteiras. É a única regra do leiaute, usada pelo prefill e pelo decode.
 */
__host__ __device__ constexpr uint32_t indice_anel_conv(int canal, int posicao) {
    return uint32_t(posicao & (ANEL_CONV - 1)) * uint32_t(CANAIS_CONV) + uint32_t(canal);
}

/**
 * Converte BF16 (bits) em FP32, exato.
 *
 * @param b bits do BF16
 * @return float
 * @llmdoc Só deslocamento: o BF16 é a metade alta do FP32.
 */
__device__ __forceinline__ float bf16_para_f32(uint32_t b) { return __uint_as_float(b << 16); }

/**
 * Converte FP32 em BF16 por arredondamento ao par mais próximo (o mesmo do `.to(torch.bfloat16)`).
 *
 * @param f valor FP32 finito
 * @return bits do BF16
 * @llmdoc O gfx1151 não tem v_cvt_pk_bf16_f32; a soma de 0x7FFF + bit de paridade faz o RNE. Valores não finitos
 *     não são tratados (a GDN não os produz com entrada finita).
 */
__device__ __forceinline__ uint16_t f32_para_bf16(float f) {
    const uint32_t u = __float_as_uint(f);
    return uint16_t((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
}

/**
 * Soma de um valor por todas as 32 lanes da wave.
 *
 * @param v parcela da lane
 * @return a soma, igual em todas as lanes
 * @llmdoc Borboleta de 5 passos: DPP row_xmask 1, 2, 4, 8 (VALU pura, dentro da linha de 16 lanes) e
 *     v_permlanex16_b32 entre as duas linhas; nada de ds_bpermute (o __shfl_xor do gfx11), row_bcast nem permlane64.
 *     Mesma ordem de soma da borboleta por __shfl_xor (bits iguais).
 */
__device__ __forceinline__ float somar_onda(float v) {
    auto xmask = [](float x, auto d) {
        constexpr int D = decltype(d)::value;
        const int i = __float_as_int(x);
        if constexpr (D < 16)
            return __int_as_float(__builtin_amdgcn_mov_dpp(i, 0x160 + D, 0xf, 0xf, false));
        else
            return __int_as_float(__builtin_amdgcn_permlanex16(i, i, 0x76543210u, 0xfedcba98u, false, false));
    };
    v += xmask(v, std::integral_constant<int, 1>{});
    v += xmask(v, std::integral_constant<int, 2>{});
    v += xmask(v, std::integral_constant<int, 4>{});
    v += xmask(v, std::integral_constant<int, 8>{});
    v += xmask(v, std::integral_constant<int, 16>{});
    return v;
}

/** Vetor nativo de 4 int32 (16 B), aceito pelo __builtin_nontemporal_load. */
typedef int32_t v4i32 __attribute__((ext_vector_type(4)));

/**
 * Carga de 16 B do peso, com ou sem flag não-temporal (slc dlc).
 *
 * @tparam NT true = __builtin_nontemporal_load (caminhos B1 sem reuso intra-CTA); false = carga cacheável L0/GL1
 *   (caminhos _partes com até 4 waves compartilhando o mesmo peso no WGP)
 * @param p endereço alinhado a 16 B
 * @return os 16 bytes
 * @llmdoc No gfx11 o não temporal vira global_load_b128 com slc dlc (streaming no L2). Nos caminhos _partes,
 *     NT = false evita miss forçado de L0/GL1 entre waves da mesma CTA; bits iguais (δ = 0).
 */
template <bool NT = true>
__device__ __forceinline__ v4i32 carregar_peso(const v4i32* p) {
    if constexpr (NT) return __builtin_nontemporal_load(p);
    else return *p;
}

/** Fragmento de 16 BF16 (bits) por lane, operando A ou B do WMMA wave32. */
typedef short v16i16 __attribute__((ext_vector_type(16)));
/** Acumulador FP32 do WMMA 16×16 em wave32 (8 por lane). */
typedef float v8f32 __attribute__((ext_vector_type(8)));

/**
 * Converte 16 INT8 (4 dwords) em 16 BF16 empacotados, exato.
 *
 * @param w 16 bytes do peso (elemento e no byte e)
 * @return fragmento com o elemento e na posição e
 * @llmdoc INT8 → FP32 (v_bfe_i32 + v_cvt_f32_i32) e metade alta do FP32 (|w| ≤ 127 tem ≤ 7 bits significativos,
 *     cabe exato no BF16); v_perm_b32 junta dois BF16 por dword.
 */
__device__ __forceinline__ v16i16 int8_para_bf16(v4i32 w) {
    v16i16 r;
    uint32_t* d = reinterpret_cast<uint32_t*>(&r);
#pragma unroll
    for (int e = 0; e < 16; e += 2) {
        const uint32_t dw = uint32_t(w[e >> 2]);
        const uint32_t f0 = __float_as_uint(float(int32_t(dw << (24 - 8 * (e & 3))) >> 24));
        const uint32_t f1 = __float_as_uint(float(int32_t(dw << (24 - 8 * ((e + 1) & 3))) >> 24));
        d[e >> 1] = __builtin_amdgcn_perm(f1, f0, 0x07060302u);
    }
    return r;
}

/**
 * Lê 16 BF16 (32 B) da LDS em duas cargas de 16 B.
 *
 * @param p endereço alinhado a 16 B
 * @return fragmento
 * @llmdoc Duas ds_load_b128; a linha da LDS tem passo de 16 B, não de 32 B.
 */
__device__ __forceinline__ v16i16 ler_fragmento(const uint16_t* p) {
    union {
        uint4 u[2];
        v16i16 v;
    } r;
    r.u[0] = reinterpret_cast<const uint4*>(p)[0];
    r.u[1] = reinterpret_cast<const uint4*>(p)[1];
    return r.v;
}



/**
 * Função logística em FP32.
 *
 * @param x valor
 * @return 1 / (1 + e^−x)
 * @llmdoc __expf (v_exp_f32 com fator log2 e); diferença de arredondamento dentro do contrato de tolerância.
 */
__device__ __forceinline__ float sigmoide(float x) { return 1.f / (1.f + __expf(-x)); }

/**
 * Softplus com o limiar 20 do torch.nn.functional.softplus.
 *
 * @param x valor
 * @return log(1 + e^x), ou x acima de 20
 * @llmdoc Igual ao padrão do PyTorch (beta 1, threshold 20).
 */
__device__ __forceinline__ float softplus(float x) { return x > 20.f ? x : log1pf(__expf(x)); }

/**
 * Parâmetros fixos de uma camada GDN para a recorrência.
 *
 * @llmdoc Ponteiros de device; conv em FP32 [10240][4] (BF16 do checkpoint convertido sem perda).
 */
struct ParametrosGDN {
    const float* conv;    // [CANAIS_CONV][4]
    const float* alog;    // [CABECAS_V]
    const float* dtb;     // [CABECAS_V]
    const float* normw;   // [DIM]
};

}  // namespace f3_gdn
