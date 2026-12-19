/**
 * Primitivas OCP FP8 E4M3FN para o modo opt-in `--kv-cache fp8` da QSA (Fase 4).
 *
 * Responsabilidades:
 * - quantizar 8 elementos FP32 de uma lane da wave32 para FP8 E4M3FN (escala FP32 por token e por cabeça KV,
 *   empacotados em `uint2` = 8 bytes/lane, sem NaN e com arredondamento ao par mais próximo);
 * - desquantizar `uint2` (8 FP8 E4M3FN) diretamente para `uint4` (8 BF16 exatos para o WMMA 16x16x16 de K, sem
 *   multiplicar 256 elementos pela escala — a escala K entra uma única vez nos 8 produtos escalares pós-WMMA);
 * - desquantizar `uint2` (8 FP8 E4M3FN) com escala FP32 para `float[8]` no caminho PV de V;
 * - definir a geometria única do banco contíguo (dados `U8[P][16][CAB_KV][DIM]` + cauda alinhada a 256 B de
 *   escalas `F32[P][16][CAB_KV]`) compartilhada entre HOST e device.
 *
 * @package megakernel.native.gfx1151.f3_qsahc
 * @llmdoc Todo valor finito OCP FP8 E4M3FN (normal e subnormal `m * 2^-9`) é representável sem perda em BF16 e FP32.
 *   O padrão de produção continua sendo BF16 (`kv_cache=bf16`, δ = 0 bit-exato); estas primitivas entram somente
 *   quando o usuário seleciona explicitamente `kv_cache=fp8` / `--kv-cache fp8`, mantendo `compressed_key_cache`
 *   sempre em BF16 para preservar intacta a seleção top-512 do indexador QSA.
 */
#pragma once
#include <cstdint>
#include "../dimensoes_modelo.h"

namespace megakernel::f3_qsahc {

/** @llmdoc Maior valor finito do OCP FP8 E4M3FN (`0x7E` = 1.75 × 2^8 = 448.0). */
inline constexpr float FP8_E4M3FN_MAX_FINITO = 448.0f;

/**
 * Bytes da região de dados FP8 de um banco `k_cache` ou `v_cache` para `totalPaginas` páginas físicas.
 * @param totalPaginas quantidade de páginas físicas de 16 tokens no banco
 * @return uint64_t bytes de dados `uint8_t[totalPaginas][16][CAB_KV][DIM]`
 */
inline constexpr uint64_t kv_fp8_bytes_dados_banco(uint32_t totalPaginas) noexcept {
    return uint64_t(totalPaginas) * 16ull * uint64_t(dimensoes_modelo::ATENCAO_DIM_KV);
}

/**
 * Deslocamento em bytes (alinhado a 256 B) onde começa a tabela de escalas FP32 dentro do banco KV FP8.
 * @param totalPaginas quantidade de páginas físicas de 16 tokens no banco
 * @return uint64_t offset em bytes a partir do ponteiro base do banco
 */
inline constexpr uint64_t kv_fp8_offset_escala_banco(uint32_t totalPaginas) noexcept {
    return (kv_fp8_bytes_dados_banco(totalPaginas) + 255ull) & ~255ull;
}

/**
 * Bytes da tabela de escalas FP32 (`[totalPaginas][16][CAB_KV]`) de um banco KV FP8.
 * @param totalPaginas quantidade de páginas físicas de 16 tokens no banco
 * @return uint64_t bytes de escalas FP32
 */
inline constexpr uint64_t kv_fp8_bytes_escala_banco(uint32_t totalPaginas) noexcept {
    return uint64_t(totalPaginas) * 16ull * uint64_t(dimensoes_modelo::ATENCAO_CABECAS_KV) * sizeof(float);
}

/**
 * Tamanho total em bytes de um banco `k_cache` ou `v_cache` em modo FP8 (dados + cauda de escalas FP32).
 * @param totalPaginas quantidade de páginas físicas de 16 tokens no banco
 * @return uint64_t bytes totais antes do alinhamento final de alocação
 */
inline constexpr uint64_t kv_fp8_bytes_totais_banco(uint32_t totalPaginas) noexcept {
    return kv_fp8_offset_escala_banco(totalPaginas) + kv_fp8_bytes_escala_banco(totalPaginas);
}

#if defined(__HIPCC__)

/**
 * Máximo absoluto das 32 lanes da wave32 (DPP row_xmask + permlanex16).
 * @param v valor não negativo da lane
 * @return float máximo da wave, em todas as lanes
 * @llmdoc 4 passos DPP + 1 permlanex16 (mesmo padrão de soma_wave32 / max_linha16).
 */
__device__ __forceinline__ float max_wave32_fp8(float v) {
    v = fmaxf(v, __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(v), 0x161, 0xf, 0xf, false)));
    v = fmaxf(v, __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(v), 0x162, 0xf, 0xf, false)));
    v = fmaxf(v, __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(v), 0x164, 0xf, 0xf, false)));
    v = fmaxf(v, __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(v), 0x168, 0xf, 0xf, false)));
    const float outro = __int_as_float(__builtin_amdgcn_permlanex16(__float_as_int(v), __float_as_int(v),
                                                                    0x76543210u, 0xfedcba98u, false, false));
    return fmaxf(v, outro);
}

/**
 * Converte FP32 escalado finito (esperado em `[-448, +448]`) para OCP FP8 E4M3FN com arredondamento ao par e saturação.
 * @param x valor FP32 escalado finito
 * @return uint8_t código FP8 E4M3FN finito (nunca emite NaN `0x7F`/`0xFF`; entradas não finitas são detectadas antes
 *   em `preparar_item_QSA_representacao` via `__any(!isfinite)` e propagadas como `NaN` na escala FP32 da cabeça)
 * @llmdoc Trata subnormais (`|x| < 2^-6`, passo `2^-9`) via `__float2int_rn(ax * 512.0f)` com transição exata `8 -> 0x08`
 *   e normais via arredondamento ties-to-even dos bits de mantissa FP32 [22:20].
 */
__device__ __forceinline__ uint8_t f32_para_fp8_e4m3fn(float x) {
    const uint32_t u = __float_as_uint(x);
    const uint32_t sign = (u >> 24) & 0x80u;
    const float ax = fabsf(x);
    if (!(ax < FP8_E4M3FN_MAX_FINITO)) return uint8_t(sign | 0x7Eu);
    if (ax < (1.0f / 64.0f)) {
        const uint32_t q = uint32_t(__float2int_rn(ax * 512.0f));
        return uint8_t(sign | q);
    }
    const uint32_t mag = u & 0x7FFFFFFFu;
    const uint32_t lsb = (mag >> 20) & 1u;
    const uint32_t rounded = mag + 0x7FFFFu + lsb;
    const uint32_t e_f32 = (rounded >> 23) & 0xFFu;
    const uint32_t m_fp8 = (rounded >> 20) & 0x07u;
    const uint32_t e_fp8 = e_f32 - 120u;
    const uint32_t code = (e_fp8 << 3) | m_fp8;
    return uint8_t(sign | (code > 0x7Eu ? 0x7Eu : code));
}

/**
 * Converte um byte OCP FP8 E4M3FN finito para o padrão de bits FP32 exato (sem escala e 100% sem desvios).
 * @param b byte FP8 E4M3FN finito (`0x00..0x7E` / `0x80..0xFE`)
 * @return uint32_t bits IEEE-754 FP32 exatos (16 bits baixos sempre zero)
 * @llmdoc Totalmente branchless e imune a flush-to-zero (FTZ): normais (`a >= 8`) somam o viés `120 << 23`;
 *   subnormais (`a < 8`, `m * 2^-9`) calculam `(1 + m/8)*2^-6 - 2^-6` em FP32 normal e selecionam via `v_cndmask_b32`.
 */
__device__ __forceinline__ uint32_t fp8_e4m3fn_para_f32_bits(uint8_t b) {
    const uint32_t s = uint32_t(b & 0x80u) << 24;
    const uint32_t a = uint32_t(b & 0x7Fu);
    const uint32_t norm = (a << 20) + (120u << 23);
    const uint32_t sub = __float_as_uint(__uint_as_float((121u << 23) | (a << 20)) - 0.015625f);
    return s | ((a >= 8u) ? norm : sub);
}

/**
 * Converte um byte OCP FP8 E4M3FN finito para FP32 exato (sem escala, sem desvios).
 * @param b byte FP8 E4M3FN
 * @return float valor FP32 exato
 */
__device__ __forceinline__ float fp8_e4m3fn_para_f32(uint8_t b) {
    return __uint_as_float(fp8_e4m3fn_para_f32_bits(b));
}

/**
 * Converte um byte OCP FP8 E4M3FN finito para BF16 exato (sem escala, sem desvios).
 * @param b byte FP8 E4M3FN
 * @return uint16_t bits BF16 exatos
 * @llmdoc Todo subnormal e normal E4M3FN finito tem os 16 bits baixos de FP32 zerados (menor bit = bit 20).
 */
__device__ __forceinline__ uint16_t fp8_e4m3fn_para_bf16(uint8_t b) {
    return uint16_t(fp8_e4m3fn_para_f32_bits(b) >> 16);
}

/**
 * Desempacota 8 bytes OCP FP8 E4M3FN (`uint2`) em 8 BF16 (`uint4`) para o operando A do WMMA de K (sem desvios).
 * @param pk 8 bytes FP8 empacotados em `(x, y)`
 * @return uint4 8 BF16 empacotados em `(x, y, z, w)`
 */
__device__ __forceinline__ uint4 fp8x8_para_bf16x8(uint2 pk) {
    const uint32_t f0 = fp8_e4m3fn_para_f32_bits(uint8_t(pk.x & 0xFFu));
    const uint32_t f1 = fp8_e4m3fn_para_f32_bits(uint8_t((pk.x >> 8) & 0xFFu));
    const uint32_t f2 = fp8_e4m3fn_para_f32_bits(uint8_t((pk.x >> 16) & 0xFFu));
    const uint32_t f3 = fp8_e4m3fn_para_f32_bits(uint8_t((pk.x >> 24) & 0xFFu));
    const uint32_t f4 = fp8_e4m3fn_para_f32_bits(uint8_t(pk.y & 0xFFu));
    const uint32_t f5 = fp8_e4m3fn_para_f32_bits(uint8_t((pk.y >> 8) & 0xFFu));
    const uint32_t f6 = fp8_e4m3fn_para_f32_bits(uint8_t((pk.y >> 16) & 0xFFu));
    const uint32_t f7 = fp8_e4m3fn_para_f32_bits(uint8_t((pk.y >> 24) & 0xFFu));
    return make_uint4((f0 >> 16) | f1, (f2 >> 16) | f3, (f4 >> 16) | f5, (f6 >> 16) | f7);
}

/**
 * Desempacota 8 bytes OCP FP8 E4M3FN (`uint2`) em 8 floats multiplicados por `escala` para o laço PV de V.
 * @param pk 8 bytes FP8 empacotados em `(x, y)`
 * @param escala escala FP32 do token/cabeça KV
 * @param out saída `float[8]` desquantizada
 * @return void
 */
__device__ __forceinline__ void fp8x8_para_f32_escalado(uint2 pk, float escala, float out[8]) {
    out[0] = fp8_e4m3fn_para_f32(uint8_t(pk.x & 0xFFu)) * escala;
    out[1] = fp8_e4m3fn_para_f32(uint8_t((pk.x >> 8) & 0xFFu)) * escala;
    out[2] = fp8_e4m3fn_para_f32(uint8_t((pk.x >> 16) & 0xFFu)) * escala;
    out[3] = fp8_e4m3fn_para_f32(uint8_t((pk.x >> 24) & 0xFFu)) * escala;
    out[4] = fp8_e4m3fn_para_f32(uint8_t(pk.y & 0xFFu)) * escala;
    out[5] = fp8_e4m3fn_para_f32(uint8_t((pk.y >> 8) & 0xFFu)) * escala;
    out[6] = fp8_e4m3fn_para_f32(uint8_t((pk.y >> 16) & 0xFFu)) * escala;
    out[7] = fp8_e4m3fn_para_f32(uint8_t((pk.y >> 24) & 0xFFu)) * escala;
}

#endif  // __HIPCC__

}  // namespace megakernel::f3_qsahc
