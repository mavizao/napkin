/**
 * Compressão sem perda (lossless, δ = 0) Delta-E8M0 v2 para bancos de escalas MXFP4 do MoE em gfx1151.
 *
 * Responsabilidades:
 * - definir o formato binário contíguo `Delta-E8M0` em super-blocos de 256 escalas com acesso aleatório O(1) na GPU
 *   (cabeçalho de 8 B + plano base de 1 bit `{base, base + 1}` de 32 B por super-bloco + fluxo esparso alinhado a 4 B
 *   indexado por `popcount` em grupos de 16 escalas, sem laços, sem LDS e com 0 B/lane de spill);
 * - fornecer os leitores inline `__device__` de acesso arbitrário (`ler_escala_delta_e8m0`, `ler_escala_fixo_delta_e8m0`)
 *   e os leitores escalares uniformes por `wave32` (`ler_escala_onda32_visao_delta_e8m0`, `ler_escala_onda32_delta_e8m0`,
 *   `PrefetchOnda32DeltaE8M0`, `preparar_onda32_lote_delta_e8m0` e `ler_escalas_onda32_lote_delta_e8m0`), que movem as
 *   leituras de escala dos laços VALU de VMEM (`TCP`) para cargas escalares SMEM (`K$`) com desvio escalar de 1 ciclo;
 * - fornecer os kernels paralelos em 2 passadas de compressão na GPU e o verificador exaustivo de roundtrip bit a bit
 *   para ambos os leitores (arbitrário e uniforme por `wave32`).
 *
 * @package megakernel.native.gfx1151
 * @llmdoc Cada banco `Delta-E8M0` começa com `CabecalhoBancoDeltaE8M0` (16 B, mágica `0xFFFE4445u`), seguido por:
 *   1) `uint64_t cabecalhos[num_sb]` (8 B/super-bloco: bits 0..31 = `off_exc` múltiplo de 4; bits 32..39 = `base0` das
 *      escalas 0..127; bits 40..47 = `base1` das escalas 128..255; bits 48..63 = `mascara_grupos16`);
 *   2) `uint32_t planos_b0[num_sb * 8]` (32 B/super-bloco: 1 bit por escala para `{base, base + 1}`);
 *   3) `uint8_t fluxo_exc[bytes_fluxo_exc]` (para cada super-bloco com `mascara_grupos16 != 0`, `kc` descritores
 *      `uint32_t` `(desl_raw << 16) | em16` seguidos pelos bytes `E8M0` brutos das exceções, acolchoados a 4 B).
 *   Qualquer sequência arbitrária de bytes `0..255` é reconstruída bit a bit sem perda (`δ = 0`).
 */
#pragma once

#include <hip/hip_runtime.h>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

namespace mxfp4_delta_e8m0 {

/**
 * Converte um texto de configuração (`"1"`, `"sim"`, `"0"`, `"nao"`) para booleano `Delta-E8M0` com falha ruidosa.
 *
 * @param valor string não vazia a interpretar
 * @param origem nome da opção ou variável de ambiente para diagnóstico
 * @return bool verdadeiro para `"1"` ou `"sim"`, falso para `"0"` ou `"nao"`
 * @throws std::invalid_argument quando `valor` não casa com nenhum dos 4 literais canônicos
 * @llmdoc Impede desligamento silencioso por grafias como `"SIM"`, `"true"` ou `"on"`.
 */
inline bool interpretar_delta_e8m0_texto(const char* valor, const char* origem) {
    if (!valor || valor[0] == '\0') {
        throw std::invalid_argument(std::string(origem) + " requires sim|nao|1|0 (received empty)");
    }
    if (std::strcmp(valor, "1") == 0 || std::strcmp(valor, "sim") == 0) return true;
    if (std::strcmp(valor, "0") == 0 || std::strcmp(valor, "nao") == 0) return false;
    throw std::invalid_argument(std::string(origem) + " accepts only sim|nao|1|0: " + valor);
}

/**
 * Lê e valida `MK395_DELTA_E8M0` do ambiente sem engolir valores inválidos.
 *
 * @param definido_out recebe `true` se a variável estiver presente e não vazia no ambiente
 * @return bool valor interpretado (`false` quando ausente/vazia)
 * @throws std::invalid_argument quando `MK395_DELTA_E8M0` contém valor fora de `sim|nao|1|0`
 * @llmdoc Sempre valida a sintaxe mesmo quando o chamador decide não ativar o modo fora de `serve_lote`.
 */
inline bool ler_delta_e8m0_ambiente_opcional(bool& definido_out) {
    const char* env = std::getenv("MK395_DELTA_E8M0");
    if (!env || env[0] == '\0') {
        definido_out = false;
        return false;
    }
    definido_out = true;
    return interpretar_delta_e8m0_texto(env, "MK395_DELTA_E8M0");
}

/**
 * Assinatura mágica no início de todo banco comprimido Delta-E8M0 (`0x45, 0x44, 0xFE, 0xFF`).
 * @llmdoc Os bytes `0xFE` (254) e `0xFF` (255, E8M0 NaN) são estritamente maiores que `E8M0_MAXIMO_KERNEL = 240`,
 *   garantindo disjunção matemática absoluta contra qualquer tensor de escalas E8M0 bruto válido.
 */
inline constexpr uint32_t MAGICA_DELTA_E8M0 = 0xFFFE4445u;

/** Quantidade de escalas E8M0 por super-bloco (exatamente 8 palavras de wave32 = 16 grupos de 16 escalas). */
inline constexpr uint32_t ESCALAS_POR_SUPERBLOCO = 256u;

/** Cabeçalho fixo de 16 bytes no início de um banco comprimido Delta-E8M0. */
struct alignas(16) CabecalhoBancoDeltaE8M0 {
    uint32_t magica;           ///< MAGICA_DELTA_E8M0 (0xFFFE4445u)
    uint32_t bytes_brutos;     ///< quantidade exata de escalas E8M0 originais no banco
    uint32_t num_superblocos;  ///< ceil(bytes_brutos / 256)
    uint32_t bytes_fluxo_exc;  ///< tamanho em bytes (múltiplo de 4) da seção fluxo_exc
};
static_assert(sizeof(CabecalhoBancoDeltaE8M0) == 16u, "CabecalhoBancoDeltaE8M0 must have exactly 16 bytes");

#if defined(__HIP_DEVICE_COMPILE__)
using PtrConstU64DeltaE8M0 = const uint64_t __attribute__((address_space(4))) *;
using PtrConstU32DeltaE8M0 = const uint32_t __attribute__((address_space(4))) *;
using PtrConstU8DeltaE8M0 = const uint8_t __attribute__((address_space(4))) *;
#else
using PtrConstU64DeltaE8M0 = const uint64_t*;
using PtrConstU32DeltaE8M0 = const uint32_t*;
using PtrConstU8DeltaE8M0 = const uint8_t*;
#endif

/** Ponteiros constantes (`address_space(4)` no device -> cache escalar `K$` / `SMEM`) de um banco Delta-E8M0. */
struct VisaoDeltaE8M0 {
    PtrConstU64DeltaE8M0 cabecalhos;  ///< [num_superblocos] descritores de 64 bits
    PtrConstU32DeltaE8M0 planos_b0;   ///< [num_superblocos * 8] bitmaps de 1 bit ({base, base + 1})
    PtrConstU8DeltaE8M0 fluxo_exc;    ///< fluxo compacto alinhado a 4 B de grupos com exceção
};

/**
 * Calcula o número de super-blocos de 256 escalas necessários para `bytes_brutos` escalas.
 *
 * @param bytes_brutos total de escalas E8M0 no banco bruto
 * @return uint32_t quantidade de super-blocos
 * @llmdoc Retorna 0 apenas se `bytes_brutos == 0`.
 */
__host__ __device__ __forceinline__ constexpr uint32_t contar_superblocos_delta_e8m0(uint32_t bytes_brutos) noexcept {
    return (bytes_brutos + ESCALAS_POR_SUPERBLOCO - 1u) >> 8;
}

/**
 * Calcula o tamanho total em bytes de um banco Delta-E8M0 dado `num_sb` e `bytes_fluxo_exc`.
 *
 * @param num_sb número de super-blocos de 256 escalas
 * @param bytes_fluxo_exc bytes alinhados a 4 B do fluxo de exceções
 * @return size_t bytes totais do banco comprimido
 * @llmdoc `16 + num_sb * 40 + bytes_fluxo_exc`.
 */
__host__ __device__ __forceinline__ constexpr size_t calcular_bytes_banco_delta_e8m0(
    uint32_t num_sb, uint32_t bytes_fluxo_exc) noexcept {
    return 16u + size_t(num_sb) * 40u + size_t(bytes_fluxo_exc);
}

/**
 * Abre uma `VisaoDeltaE8M0` no espaço de memória constante (`SMEM`) quando `NUM_SB` é conhecido em compilação.
 *
 * @tparam NUM_SB quantidade exata de super-blocos do banco (ex.: `(EXPERTS + 1) * BYTES_ESCALA / 256` no MoE)
 * @param banco ponteiro alinhado a 16 B para o início do banco Delta-E8M0
 * @return VisaoDeltaE8M0 ponteiros constantes das três seções calculados apenas por deslocamento imediato
 * @llmdoc Permite ao backend AMDGPU emitir `s_load_b128`/`s_load_b256` escalares puros na fila `kmcnt` (separada de `vmcnt`).
 */
template <uint32_t NUM_SB>
__host__ __device__ __forceinline__ VisaoDeltaE8M0 abrir_visao_delta_e8m0_fixo(const uint8_t* banco) noexcept {
#if defined(__HIP_DEVICE_COMPILE__)
    return VisaoDeltaE8M0{
        __builtin_bit_cast(PtrConstU64DeltaE8M0, banco + 16u),
        __builtin_bit_cast(PtrConstU32DeltaE8M0, banco + 16u + size_t(NUM_SB) * 8u),
        __builtin_bit_cast(PtrConstU8DeltaE8M0, banco + 16u + size_t(NUM_SB) * 40u),
    };
#else
    return VisaoDeltaE8M0{
        reinterpret_cast<const uint64_t*>(banco + 16u),
        reinterpret_cast<const uint32_t*>(banco + 16u + size_t(NUM_SB) * 8u),
        banco + 16u + size_t(NUM_SB) * 40u,
    };
#endif
}

/**
 * Abre uma `VisaoDeltaE8M0` lendo `num_superblocos` do cabeçalho de 16 B do banco.
 *
 * @param banco ponteiro alinhado a 16 B para o início do banco Delta-E8M0
 * @return VisaoDeltaE8M0 ponteiros constantes das três seções
 * @llmdoc Usado pelo verificador de roundtrip para qualquer banco Delta-E8M0 arbitrário.
 */
__host__ __device__ __forceinline__ VisaoDeltaE8M0 abrir_visao_delta_e8m0(const uint8_t* banco) noexcept {
#if defined(__HIP_DEVICE_COMPILE__)
    const uint32_t num_sb = __builtin_bit_cast(PtrConstU32DeltaE8M0, banco)[2];
    return VisaoDeltaE8M0{
        __builtin_bit_cast(PtrConstU64DeltaE8M0, banco + 16u),
        __builtin_bit_cast(PtrConstU32DeltaE8M0, banco + 16u + size_t(num_sb) * 8u),
        __builtin_bit_cast(PtrConstU8DeltaE8M0, banco + 16u + size_t(num_sb) * 40u),
    };
#else
    const uint32_t num_sb = reinterpret_cast<const CabecalhoBancoDeltaE8M0*>(banco)->num_superblocos;
    return VisaoDeltaE8M0{
        reinterpret_cast<const uint64_t*>(banco + 16u),
        reinterpret_cast<const uint32_t*>(banco + 16u + size_t(num_sb) * 8u),
        banco + 16u + size_t(num_sb) * 40u,
    };
#endif
}

/**
 * Conta bits 1 em uma palavra de 32 bits tanto no HOST quanto no dispositivo AMDGCN.
 *
 * @param x máscara de 32 bits
 * @return uint32_t quantidade de bits ativos (`0..32`)
 * @llmdoc Emite `v_bcnt_u32_b32` / `s_bcnt1_i32_b32` de ciclo único no `gfx1151`.
 */
__host__ __device__ __forceinline__ uint32_t popcount32_delta_e8m0(uint32_t x) noexcept {
#if defined(__HIP_DEVICE_COMPILE__)
    return uint32_t(__popc(x));
#else
    return uint32_t(__builtin_popcount(x));
#endif
}

/**
 * Emite apenas as duas cargas constantes de 32 bits (`hi` e `b0_word`) de uma escala em posição arbitrária `idx`,
 * sem nenhuma operação ALU dependente (ideal para software-pipelining antes de `__builtin_amdgcn_sched_barrier(0)`).
 *
 * @tparam NUM_SB quantidade constante de super-blocos do banco MoE
 * @param banco ponteiro escalar do banco Delta-E8M0
 * @param idx índice linear da escala (`exp_off_s + desl_s`)
 * @param hi_out recebe a metade alta de 32 bits do descritor `cabecalhos[sb]` (`base0 | base1<<8 | mask16<<16`)
 * @param b0_out recebe a palavra `planos_b0[(sb << 3) | (loc >> 5)]`
 * @return void
 * @llmdoc Dispara duas cargas puras de 32 bits sem `s_waitcnt`; `off_exc` só é lido no ramo frio (<5%) de
 *   `finalizar_escala_fixo_delta_e8m0`.
 */
template <uint32_t NUM_SB>
__device__ __forceinline__ void emitir_escala_fixo_delta_e8m0(const uint8_t* banco,
                                                              uint32_t idx,
                                                              uint32_t& hi_out,
                                                              uint32_t& b0_out) noexcept {
    const uint32_t sb = idx >> 8;
    const uint32_t loc = idx & 255u;
    const auto cab_u32 = __builtin_bit_cast(PtrConstU32DeltaE8M0, banco + 16u);
    const auto b0_ptr = __builtin_bit_cast(PtrConstU32DeltaE8M0, banco + 16u + size_t(NUM_SB) * 8u);
    hi_out = cab_u32[(sb << 1) | 1u];
    b0_out = b0_ptr[(sb << 3) | (loc >> 5)];
}

/**
 * Conclui a decodificação O(1) de uma escala pré-carregada por `emitir_escala_fixo_delta_e8m0`.
 *
 * @tparam NUM_SB quantidade constante de super-blocos do banco MoE
 * @param banco ponteiro escalar do banco Delta-E8M0
 * @param idx índice linear da escala (`exp_off_s + desl_s`)
 * @param hi metade alta pré-carregada de `cabecalhos[sb]`
 * @param b0_word palavra pré-carregada de `planos_b0`
 * @return uint32_t código E8M0 exato (`δ = 0`)
 * @llmdoc No caso comum (>95%), executa apenas 4 instruções VALU em registradores, com 0 acessos de memória.
 */
template <uint32_t NUM_SB>
__device__ __forceinline__ uint32_t finalizar_escala_fixo_delta_e8m0(const uint8_t* banco,
                                                                     uint32_t idx,
                                                                     uint32_t hi,
                                                                     uint32_t b0_word) noexcept {
    const uint32_t loc = idx & 255u;
    const uint32_t base = (loc < 128u) ? (hi & 0xFFu) : ((hi >> 8) & 0xFFu);
    uint32_t val = base + ((b0_word >> (loc & 31u)) & 1u);
    const uint32_t mask16 = hi >> 16;
    const uint32_t g16 = loc >> 4;
    if (__builtin_expect(((mask16 >> g16) & 1u) != 0u, 0)) {
        uint32_t idx_frio = idx;
        asm volatile("" : "+v"(idx_frio));
        const uint32_t sb_frio = idx_frio >> 8;
        const uint32_t loc_frio = idx_frio & 255u;
        const uint32_t g16_frio = loc_frio >> 4;
        const auto cab_u32 = __builtin_bit_cast(PtrConstU32DeltaE8M0, banco + 16u);
        const auto fexc_base = __builtin_bit_cast(PtrConstU8DeltaE8M0, banco + 16u + size_t(NUM_SB) * 40u);
        const uint32_t off_exc = cab_u32[sb_frio << 1];
        const uint32_t ord_g = popcount32_delta_e8m0(mask16 & ((1u << g16_frio) - 1u));
        const uint32_t desc = __builtin_bit_cast(PtrConstU32DeltaE8M0, fexc_base + off_exc)[ord_g];
        const uint32_t em16 = desc & 0xFFFFu;
        const uint32_t p16 = loc_frio & 15u;
        if ((em16 >> p16) & 1u) {
            const uint32_t ord_e = popcount32_delta_e8m0(em16 & ((1u << p16) - 1u));
            val = uint32_t(fexc_base[off_exc + (desc >> 16) + ord_e]);
        }
    }
    return val;
}

/**
 * Decodifica em O(1) uma única escala E8M0 em posição linear arbitrária `idx` a partir de uma `VisaoDeltaE8M0`.
 *
 * @param v visão aberta do banco Delta-E8M0
 * @param idx índice linear da escala no banco original (`0 <= idx < bytes_brutos`)
 * @return uint32_t código E8M0 exato (`0..255`, idêntico bit a bit ao original)
 * @llmdoc Lê apenas os 32 bits altos de `cabecalhos[sb]` no caminho comum (>95%), buscando `off_exc` somente se o
 *   grupo de 16 escalas tiver bit ativo em `mask16`.
 */
__host__ __device__ __forceinline__ uint32_t ler_escala_delta_e8m0(const VisaoDeltaE8M0& v, uint32_t idx) noexcept {
    const uint32_t sb = idx >> 8;
    const uint32_t loc = idx & 255u;
#if defined(__HIP_DEVICE_COMPILE__)
    const auto cab_u32 = __builtin_bit_cast(PtrConstU32DeltaE8M0, v.cabecalhos);
#else
    const auto cab_u32 = reinterpret_cast<const uint32_t*>(v.cabecalhos);
#endif
    const uint32_t hi = cab_u32[(sb << 1) | 1u];
    const uint32_t base = (loc < 128u) ? (hi & 0xFFu) : ((hi >> 8) & 0xFFu);
    const uint32_t b0_word = v.planos_b0[(sb << 3) | (loc >> 5)];
    uint32_t val = base + ((b0_word >> (loc & 31u)) & 1u);
    const uint32_t mask16 = hi >> 16;
    const uint32_t g16 = loc >> 4;
    if (__builtin_expect(((mask16 >> g16) & 1u) != 0u, 0)) {
        uint32_t idx_frio = idx;
#if defined(__HIP_DEVICE_COMPILE__)
        asm volatile("" : "+v"(idx_frio));
#endif
        const uint32_t sb_frio = idx_frio >> 8;
        const uint32_t loc_frio = idx_frio & 255u;
        const uint32_t g16_frio = loc_frio >> 4;
        const uint32_t off_exc = cab_u32[sb_frio << 1];
        const uint32_t ord_g = popcount32_delta_e8m0(mask16 & ((1u << g16_frio) - 1u));
#if defined(__HIP_DEVICE_COMPILE__)
        const uint32_t desc = __builtin_bit_cast(PtrConstU32DeltaE8M0, v.fluxo_exc + off_exc)[ord_g];
#else
        const uint32_t desc = reinterpret_cast<const uint32_t*>(v.fluxo_exc + off_exc)[ord_g];
#endif
        const uint32_t em16 = desc & 0xFFFFu;
        const uint32_t p16 = loc_frio & 15u;
        if ((em16 >> p16) & 1u) {
            const uint32_t ord_e = popcount32_delta_e8m0(em16 & ((1u << p16) - 1u));
            val = uint32_t(v.fluxo_exc[off_exc + (desc >> 16) + ord_e]);
        }
    }
    return val;
}

/**
 * Decodifica em O(1) uma escala E8M0 em posição arbitrária `idx` diretamente do ponteiro `banco` com `NUM_SB` fixo.
 *
 * @tparam NUM_SB quantidade exata de super-blocos do banco MoE em tempo de compilação
 * @param banco ponteiro escalar (SGPR) do início do banco Delta-E8M0
 * @param idx índice linear da escala (`exp_off_s + desl`)
 * @return uint32_t código E8M0 exato (`δ = 0`)
 * @llmdoc Não materializa ponteiros derivados em VGPRs: usa deslocamentos constantes imediatos sobre o SGPR `banco`.
 */
template <uint32_t NUM_SB>
__host__ __device__ __forceinline__ uint32_t ler_escala_fixo_delta_e8m0(const uint8_t* banco, uint32_t idx) noexcept {
    return ler_escala_delta_e8m0(abrir_visao_delta_e8m0_fixo<NUM_SB>(banco), idx);
}

/**
 * Decodifica um bloco alinhado de 32 escalas consecutivas `[w32_uniforme * 32 + lane]` em uma `wave32` uniforme.
 *
 * @param v visão constante (`SMEM`) do banco Delta-E8M0
 * @param w32_uniforme índice do bloco de 32 escalas (`idx >> 5`), idêntico em todas as lanes ativas da wave
 * @param lane índice da lane na wave (`0..31`, correspondendo a `idx & 31`)
 * @return uint32_t código E8M0 exato (`δ = 0`) da posição `(w32_uniforme << 5) | lane`
 * @llmdoc Emite `s_load_b64` e `s_load_b32` reais no cache escalar `K$` (`address_space(4)`, fila `kmcnt` disjunta de `vmcnt`)
 *   e avalia `((mask16 >> g16_0) & 3u) != 0u` por desvio escalar `s_cbranch_scc0`.
 */
__device__ __forceinline__ uint32_t ler_escala_onda32_visao_delta_e8m0(const VisaoDeltaE8M0& v,
                                                                       uint32_t w32_uniforme,
                                                                       uint32_t lane) noexcept {
    const uint32_t w32 = __builtin_amdgcn_readfirstlane(w32_uniforme);
    const uint32_t sb = w32 >> 3;
    const uint32_t w_sb = w32 & 7u;
    const uint64_t cab = v.cabecalhos[sb];
    const uint32_t b0_word = v.planos_b0[w32];
    const uint32_t hi = uint32_t(cab >> 32);
    const uint32_t base = (w_sb < 4u) ? (hi & 0xFFu) : ((hi >> 8) & 0xFFu);
    uint32_t val = base + ((b0_word >> lane) & 1u);
    const uint32_t mask16 = hi >> 16;
    const uint32_t g16_0 = w_sb << 1;
    if (__builtin_expect(((mask16 >> g16_0) & 3u) != 0u, 0)) {
        uint32_t lane_fria = lane;
        asm volatile("" : "+v"(lane_fria));
        const uint32_t g16 = g16_0 | (lane_fria >> 4);
        if ((mask16 >> g16) & 1u) {
            const uint32_t off_exc = uint32_t(cab);
            const uint32_t ord_g = popcount32_delta_e8m0(mask16 & ((1u << g16) - 1u));
            const PtrConstU8DeltaE8M0 fexc = v.fluxo_exc + off_exc;
            const uint32_t desc = __builtin_bit_cast(PtrConstU32DeltaE8M0, fexc)[ord_g];
            const uint32_t em16 = desc & 0xFFFFu;
            const uint32_t p16 = lane_fria & 15u;
            if ((em16 >> p16) & 1u) {
                const uint32_t ord_e = popcount32_delta_e8m0(em16 & ((1u << p16) - 1u));
                val = uint32_t(fexc[(desc >> 16) + ord_e]);
            }
        }
    }
    return val;
}

/**
 * Decodifica um bloco alinhado de 32 escalas `[w32_uniforme * 32 + lane]` diretamente de `banco` com `NUM_SB` fixo.
 *
 * @tparam NUM_SB total constante de super-blocos do banco MoE
 * @param banco ponteiro escalar (SGPR) do banco Delta-E8M0
 * @param w32_uniforme índice uniforme do grupo de 32 escalas (`(exp_off_s + off_s_base) >> 5`)
 * @param lane índice da lane na wave (`0..31`)
 * @return uint32_t código E8M0 exato (`δ = 0`)
 * @llmdoc Wrapper com `NUM_SB` constante em compilação sobre `ler_escala_onda32_visao_delta_e8m0`.
 */
template <uint32_t NUM_SB>
__device__ __forceinline__ uint32_t ler_escala_onda32_delta_e8m0(const uint8_t* banco,
                                                                 uint32_t w32_uniforme,
                                                                 uint32_t lane) noexcept {
    return ler_escala_onda32_visao_delta_e8m0(abrir_visao_delta_e8m0_fixo<NUM_SB>(banco), w32_uniforme, lane);
}

/**
 * Estado escalar em SGPRs (0 VGPRs) para pré-carregar assincronamente via SMEM (`s_load_b32` + `s_load_b256`) `T`
 * blocos consecutivos de 32 escalas antes de um laço VALU e decodificá-los após o término das FMAs.
 *
 * @tparam NUM_SB total constante de super-blocos do banco MoE (`>= 1`)
 * @tparam T quantidade de passos `q` no ladrilho (`1 <= T <= 10`, para qualquer paridade de `w32_0`)
 * @llmdoc Como `planos_b0` (`NUM_SB * 8 >= 8` palavras `uint32_t`) sucede `cabecalhos[NUM_SB]` na mesma alocação,
 *   as leituras `cab_u32[((sb0 + k) << 1) | 1u]` (`k = 0..1` para `T <= 8`, `k = 0..2` para `T >= 9`) caem sempre
 *   dentro do buffer alocado para qualquer `0 <= sb0 < NUM_SB`, suportando `w32_0` par ou ímpar cruzando até 3
 *   super-blocos sem desvios na emissão e com um único `s_cbranch_scc0` frio em `decodificar_todos`.
 */
template <uint32_t NUM_SB, int T>
struct PrefetchOnda32DeltaE8M0 {
    static_assert(T >= 1 && T <= 10, "T must be in 1..10");
    static_assert(NUM_SB >= 1u, "NUM_SB must be >= 1");
    uint32_t hi0;
    uint32_t hi1;
    uint32_t b0[T];

    /**
     * Decodifica todos os `T` blocos pré-carregados em um laço linear + um único `s_cbranch_scc0` frio.
     *
     * @param banco ponteiro escalar (SGPR) do banco Delta-E8M0
     * @param w32_base_uniforme índice inicial uniforme dos `T` blocos (qualquer paridade)
     * @param lane índice da lane na wave (`0..31`)
     * @param saida arranjo `[T]` preenchido com os códigos E8M0 exatos (`δ = 0`)
     * @return void
     * @llmdoc Mantém o estado em voo estritamente em `T + 2` SGPRs (evitando spill de SGPR em `T = 10`); se `T >= 9`
     *   cruzar um 3º super-bloco (`(w32_0 & 7) + q >= 16`), busca `hi2` sob demanda em `K$` após o término das FMAs.
     */
    __device__ __forceinline__ void decodificar_todos(const uint8_t* banco,
                                                      uint32_t w32_base_uniforme,
                                                      uint32_t lane,
                                                      uint32_t (&saida)[T]) const noexcept {
        const uint32_t w32_0 = __builtin_amdgcn_readfirstlane(w32_base_uniforme);
        const uint32_t sb0 = w32_0 >> 3;
        uint32_t mascara_q_exc = 0u;
#pragma unroll
        for (int q = 0; q < T; ++q) {
            const uint32_t w32 = w32_0 + uint32_t(q);
            const uint32_t d_sb = (w32 >> 3) - sb0;
            uint32_t hi = (d_sb == 0u) ? hi0 : hi1;
            if constexpr (T >= 9) {
                if (__builtin_expect(d_sb >= 2u, 0)) {
                    const auto cab_u32 = __builtin_bit_cast(PtrConstU32DeltaE8M0, banco + 16u);
                    hi = cab_u32[((sb0 + 2u) << 1) | 1u];
                }
            }
            const uint32_t w_sb = w32 & 7u;
            const uint32_t base = (w_sb < 4u) ? (hi & 0xFFu) : ((hi >> 8) & 0xFFu);
            saida[q] = base + ((b0[q] >> lane) & 1u);
            if (((hi >> (16u + (w_sb << 1))) & 3u) != 0u) {
                mascara_q_exc |= (1u << uint32_t(q));
            }
        }
        if (__builtin_expect(mascara_q_exc != 0u, 0)) {
            uint32_t lane_fria = lane;
            asm volatile("" : "+v"(lane_fria));
            const VisaoDeltaE8M0 v = abrir_visao_delta_e8m0_fixo<NUM_SB>(banco);
            const auto cab_u32 = __builtin_bit_cast(PtrConstU32DeltaE8M0, v.cabecalhos);
            const uint32_t metade = lane_fria >> 4;
            const uint32_t p16 = lane_fria & 15u;
#pragma unroll
            for (int q = 0; q < T; ++q) {
                if ((mascara_q_exc >> uint32_t(q)) & 1u) {
                    const uint32_t w32 = w32_0 + uint32_t(q);
                    const uint32_t sb = w32 >> 3;
                    const uint32_t d_sb = sb - sb0;
                    uint32_t hi = (d_sb == 0u) ? hi0 : hi1;
                    if constexpr (T >= 9) {
                        if (d_sb >= 2u) hi = cab_u32[(sb << 1) | 1u];
                    }
                    const uint32_t mask16 = hi >> 16;
                    const uint32_t g16 = ((w32 & 7u) << 1) | metade;
                    if ((mask16 >> g16) & 1u) {
                        const uint32_t off_exc = cab_u32[sb << 1];
                        const PtrConstU8DeltaE8M0 fexc = v.fluxo_exc + off_exc;
                        const uint32_t ord_g = popcount32_delta_e8m0(mask16 & ((1u << g16) - 1u));
                        const uint32_t desc = __builtin_bit_cast(PtrConstU32DeltaE8M0, fexc)[ord_g];
                        const uint32_t em16 = desc & 0xFFFFu;
                        if ((em16 >> p16) & 1u) {
                            const uint32_t ord_e = popcount32_delta_e8m0(em16 & ((1u << p16) - 1u));
                            saida[q] = uint32_t(fexc[(desc >> 16) + ord_e]);
                        }
                    }
                }
            }
        }
    }
};

/**
 * Dispara assincronamente em SMEM (`s_load_b32` + `s_load_b256`) a pré-carga de `T` blocos consecutivos de 32 escalas.
 *
 * @tparam NUM_SB total constante de super-blocos do banco MoE
 * @tparam T quantidade de blocos de 32 escalas (`1..10`, sem restrição de paridade em `w32_base_uniforme`)
 * @param banco ponteiro escalar (SGPR) do banco Delta-E8M0
 * @param w32_base_uniforme índice inicial uniforme na wave (`(exp_off_s + lad_ini * T * 32) >> 5`)
 * @return PrefetchOnda32DeltaE8M0<NUM_SB, T> estado escalar enxuto (`T + 2` SGPRs) em voo até `decodificar_todos`
 * @llmdoc Carrega apenas as palavras altas `hi0`/`hi1` no caminho comum (>91%), poupando SGPRs durante o laço FMA e
 *   zerando spill de SGPR/VGPR em todas as variantes `V = 1..4` (`T = 10` no Flash-Next e `T = 8` no Qwen4).
 */
template <uint32_t NUM_SB, int T>
__device__ __forceinline__ PrefetchOnda32DeltaE8M0<NUM_SB, T> preparar_onda32_lote_delta_e8m0(
    const uint8_t* banco, uint32_t w32_base_uniforme) noexcept {
    const VisaoDeltaE8M0 v = abrir_visao_delta_e8m0_fixo<NUM_SB>(banco);
    const auto cab_u32 = __builtin_bit_cast(PtrConstU32DeltaE8M0, v.cabecalhos);
    const uint32_t w32_0 = __builtin_amdgcn_readfirstlane(w32_base_uniforme);
    const uint32_t sb0 = w32_0 >> 3;
    PrefetchOnda32DeltaE8M0<NUM_SB, T> pf{};
    pf.hi0 = cab_u32[(sb0 << 1) | 1u];
    pf.hi1 = cab_u32[((sb0 + 1u) << 1) | 1u];
#pragma unroll
    for (int q = 0; q < T; ++q) {
        pf.b0[q] = v.planos_b0[w32_0 + uint32_t(q)];
    }
    return pf;
}

/**
 * Carrega via SMEM e decodifica de uma só vez `T` blocos consecutivos alinhados a `wave32` para `saida[0..T-1]`.
 *
 * @tparam NUM_SB total constante de super-blocos do banco MoE
 * @tparam T quantidade de blocos de 32 escalas (`1..10`)
 * @param banco ponteiro escalar (SGPR) do banco Delta-E8M0
 * @param w32_base_uniforme índice inicial uniforme na wave
 * @param lane índice da lane na wave (`0..31`)
 * @param saida arranjo `[T]` preenchido com os códigos E8M0 exatos (`δ = 0`)
 * @return void
 * @llmdoc Usado nos prólogos VALU de `moe_m16.h` e nos corpos pequenos de `f4_moe_grande`.
 */
template <uint32_t NUM_SB, int T>
__device__ __forceinline__ void ler_escalas_onda32_lote_delta_e8m0(const uint8_t* banco,
                                                                   uint32_t w32_base_uniforme,
                                                                   uint32_t lane,
                                                                   uint32_t (&saida)[T]) noexcept {
    const auto pf = preparar_onda32_lote_delta_e8m0<NUM_SB, T>(banco, w32_base_uniforme);
    pf.decodificar_todos(banco, w32_base_uniforme, lane, saida);
}

/**
 * 1ª passada GPU do compressor Delta-E8M0: 1 wave32 por super-bloco de 256 escalas, escolhendo `base0`, `base1`,
 * `mask16` e o tamanho alinhado a 4 B de `fluxo_exc`.
 *
 * @param bruto banco E8M0 residente `[0 .. n_bruto)`
 * @param n_bruto total de escalas do banco
 * @param num_sb total de super-blocos (`ceil(n_bruto / 256)`)
 * @param hi_out saída `[num_sb]` com `base0 | (base1 << 8) | (mask16 << 16)`
 * @param bytes_exc_out saída `[num_sb]` com os bytes alinhados a 4 B exigidos por cada super-bloco
 * @return void
 * @llmdoc 8 waves por CTA (256 threads), usando histograma em LDS `[8][256]` (`uint32_t`, 8 KiB por CTA) e 0 B/lane spill.
 */
static __global__ void __launch_bounds__(256) analisar_superblocos_delta_e8m0_kernel(const uint8_t* __restrict__ bruto,
                                                                              uint32_t n_bruto,
                                                                              uint32_t num_sb,
                                                                              uint32_t* __restrict__ hi_out,
                                                                              uint32_t* __restrict__ bytes_exc_out) {
    __shared__ uint32_t hist_lds[8][256];
    const uint32_t onda = uint32_t(threadIdx.x >> 5);
    const uint32_t lane = uint32_t(threadIdx.x & 31u);
    const uint32_t sb = uint32_t(blockIdx.x) * 8u + onda;
    if (sb >= num_sb) return;

    const uint32_t off0 = sb * 256u;
    auto ler_bruto_seguro = [&](uint32_t pos) -> uint8_t {
        return bruto[(pos < n_bruto) ? pos : (n_bruto - 1u)];
    };

    auto achar_melhor_base = [&](uint32_t metade_ini) -> uint8_t {
        for (uint32_t b = lane; b < 256u; b += 32u) hist_lds[onda][b] = 0u;
        __builtin_amdgcn_wave_barrier();
#pragma unroll
        for (uint32_t i = 0; i < 4u; ++i) {
            const uint8_t v = ler_bruto_seguro(off0 + (metade_ini + i) * 32u + lane);
            atomicAdd(&hist_lds[onda][v], 1u);
        }
        __builtin_amdgcn_wave_barrier();
        uint32_t melhor_par = 0u;
        for (uint32_t b = lane; b < 255u; b += 32u) {
            const uint32_t soma = hist_lds[onda][b] + hist_lds[onda][b + 1u];
            // Empacota (soma << 8) | (255 - b) para desempate determinístico pelo menor b.
            const uint32_t chave = (soma << 8) | (255u - b);
            if (chave > melhor_par) melhor_par = chave;
        }
#pragma unroll
        for (int d = 16; d >= 1; d >>= 1) {
            const uint32_t outro = uint32_t(__shfl_xor(int(melhor_par), d, 32));
            if (outro > melhor_par) melhor_par = outro;
        }
        return uint8_t(255u - (melhor_par & 0xFFu));
    };

    const uint8_t base0 = achar_melhor_base(0u);
    const uint8_t base1 = achar_melhor_base(4u);

    uint32_t meu_ativo = 0u;
    uint32_t meu_ke = 0u;
    if (lane < 16u) {
        const uint8_t base = (lane < 8u) ? base0 : base1;
        const uint32_t ini_g = off0 + lane * 16u;
        for (uint32_t p = 0; p < 16u; ++p) {
            const uint32_t pos = ini_g + p;
            const uint8_t v = bruto[(pos < n_bruto) ? pos : (n_bruto - 1u)];
            if (v != base && v != uint8_t(base + 1u)) {
                meu_ativo = 1u;
                ++meu_ke;
            }
        }
    }
    uint32_t mask16 = 0u;
    uint32_t ke_total = 0u;
#pragma unroll
    for (uint32_t g = 0; g < 16u; ++g) {
        const uint32_t at_g = uint32_t(__shfl(int(meu_ativo), int(g), 32));
        const uint32_t ke_g = uint32_t(__shfl(int(meu_ke), int(g), 32));
        mask16 |= (at_g << g);
        ke_total += ke_g;
    }
    if (lane == 0u) {
        const uint32_t kc = uint32_t(__popc(mask16));
        hi_out[sb] = uint32_t(base0) | (uint32_t(base1) << 8) | (mask16 << 16);
        bytes_exc_out[sb] = (kc == 0u) ? 0u : (((kc * 4u + ke_total) + 3u) & ~3u);
    }
}

/**
 * 2ª passada GPU do compressor Delta-E8M0: grava `CabecalhoBancoDeltaE8M0`, `cabecalhos`, `planos_b0` e `fluxo_exc`.
 *
 * @param bruto banco E8M0 residente `[0 .. n_bruto)`
 * @param n_bruto total de escalas do banco
 * @param num_sb total de super-blocos
 * @param bytes_fluxo_exc tamanho total da seção `fluxo_exc`
 * @param hi_in entrada `[num_sb]` da 1ª passada
 * @param off_exc_in entrada `[num_sb]` com soma de prefixos dos offsets em `fluxo_exc`
 * @param dst_banco buffer device alinhado a 16 B do banco Delta-E8M0
 * @return void
 * @llmdoc 8 waves por CTA (1 wave32 por super-bloco), zero colisões entre super-blocos e 0 B/lane de spill.
 */
static __global__ void __launch_bounds__(256) empacotar_superblocos_delta_e8m0_kernel(const uint8_t* __restrict__ bruto,
                                                                               uint32_t n_bruto,
                                                                               uint32_t num_sb,
                                                                               uint32_t bytes_fluxo_exc,
                                                                               const uint32_t* __restrict__ hi_in,
                                                                               const uint32_t* __restrict__ off_exc_in,
                                                                               uint8_t* __restrict__ dst_banco) {
    const uint32_t onda = uint32_t(threadIdx.x >> 5);
    const uint32_t lane = uint32_t(threadIdx.x & 31u);
    const uint32_t sb = uint32_t(blockIdx.x) * 8u + onda;

    if (sb == 0u && lane == 0u) {
        auto* hdr = reinterpret_cast<CabecalhoBancoDeltaE8M0*>(dst_banco);
        hdr->magica = MAGICA_DELTA_E8M0;
        hdr->bytes_brutos = n_bruto;
        hdr->num_superblocos = num_sb;
        hdr->bytes_fluxo_exc = bytes_fluxo_exc;
    }
    if (sb >= num_sb) return;

    auto* cabecalhos = reinterpret_cast<uint64_t*>(dst_banco + 16u);
    auto* planos_b0 = reinterpret_cast<uint32_t*>(dst_banco + 16u + size_t(num_sb) * 8u);
    uint8_t* fluxo_exc = dst_banco + 16u + size_t(num_sb) * 40u;

    const uint32_t hi = hi_in[sb];
    const uint32_t off_exc = off_exc_in[sb];
    const uint8_t base0 = uint8_t(hi & 0xFFu);
    const uint8_t base1 = uint8_t((hi >> 8) & 0xFFu);
    const uint32_t mask16 = hi >> 16;

    if (lane == 0u) {
        cabecalhos[sb] = uint64_t(off_exc) | (uint64_t(hi) << 32);
    }

    const uint32_t off0 = sb * 256u;
#pragma unroll
    for (uint32_t w = 0; w < 8u; ++w) {
        const uint8_t base = (w < 4u) ? base0 : base1;
        const uint32_t pos = off0 + w * 32u + lane;
        const uint8_t v = bruto[(pos < n_bruto) ? pos : (n_bruto - 1u)];
        const uint32_t bit = (v == uint8_t(base + 1u)) ? 1u : 0u;
        const uint32_t palavra = uint32_t(__ballot(bit != 0u));
        if (lane == 0u) {
            planos_b0[sb * 8u + w] = palavra;
        }
    }

    if (mask16 != 0u && lane == 0u) {
        const uint32_t kc = uint32_t(__popc(mask16));
        auto* descs = reinterpret_cast<uint32_t*>(fluxo_exc + off_exc);
        uint32_t desl_raw = kc * 4u;
        uint32_t ord_g = 0u;
        for (uint32_t g = 0; g < 16u; ++g) {
            if (!((mask16 >> g) & 1u)) continue;
            const uint8_t base = (g < 8u) ? base0 : base1;
            uint16_t em = 0u;
            const uint32_t desl_ini = desl_raw;
            for (uint32_t p = 0; p < 16u; ++p) {
                const uint32_t pos = off0 + g * 16u + p;
                const uint8_t v = bruto[(pos < n_bruto) ? pos : (n_bruto - 1u)];
                if (v != base && v != uint8_t(base + 1u)) {
                    em = uint16_t(em | (1u << p));
                    fluxo_exc[off_exc + desl_raw] = v;
                    ++desl_raw;
                }
            }
            descs[ord_g] = uint32_t(em) | (desl_ini << 16);
            ++ord_g;
        }
        while ((desl_raw & 3u) != 0u) {
            fluxo_exc[off_exc + desl_raw] = 0u;
            ++desl_raw;
        }
    }
}

/**
 * Verificador exaustivo GPU de roundtrip `Delta-E8M0 == E8M0 bruto` em 100% das escalas do banco (`δ = 0`).
 *
 * @param bruto banco E8M0 original `[0 .. n_bruto)`
 * @param banco_comp banco comprimido Delta-E8M0
 * @param n_bruto quantidade total de escalas a verificar
 * @param erros_dev acumulador atômico de divergências encontradas
 * @return void
 * @llmdoc Confere 100% das posições `0 .. n_bruto - 1` simultaneamente pelos dois caminhos de leitura do dispositivo:
 *   `ler_escala_delta_e8m0` (arbitrário por lane, usado nos ramos WMMA) e `ler_escala_onda32_visao_delta_e8m0`
 *   (escalar uniforme por `wave32`, usado nos ramos VALU).
 */
static __global__ void __launch_bounds__(256) verificar_roundtrip_delta_e8m0_kernel(const uint8_t* __restrict__ bruto,
                                                                             const uint8_t* __restrict__ banco_comp,
                                                                             uint32_t n_bruto,
                                                                             uint32_t* __restrict__ erros_dev) {
    const uint32_t idx = uint32_t(blockIdx.x) * 256u + uint32_t(threadIdx.x);
    const VisaoDeltaE8M0 vis = abrir_visao_delta_e8m0(banco_comp);
    const uint32_t w32 = idx >> 5;
    const uint32_t lane = uint32_t(threadIdx.x & 31u);
    uint32_t lido_onda = 0u;
    if (((w32 + 1u) << 5) <= n_bruto) {
        lido_onda = ler_escala_onda32_visao_delta_e8m0(vis, w32, lane);
    }
    if (idx >= n_bruto) return;
    const uint32_t esp = uint32_t(bruto[idx]);
    const uint32_t lido_arb = ler_escala_delta_e8m0(vis, idx);
    const bool ok_onda = (((w32 + 1u) << 5) <= n_bruto) ? (lido_onda == esp) : true;
    if (lido_arb != esp || !ok_onda) {
        atomicAdd(erros_dev, 1u);
    }
}

/**
 * Verificador exaustivo GPU com `NUM_SB` fixo em compilação: exercita os 4 leitores reais usados pelos kernels de
 * produção (`ler_escala_fixo_delta_e8m0`, `emitir/finalizar_escala_fixo_delta_e8m0`, `ler_escala_onda32_delta_e8m0` e
 * `PrefetchOnda32DeltaE8M0<NUM_SB, 10>` cruzando fronteiras de 2 e 3 super-blocos em `w32` par e ímpar).
 *
 * @tparam NUM_SB total constante de super-blocos do banco MoE do modelo alvo
 * @param bruto banco E8M0 original `[0 .. n_bruto)`
 * @param banco_comp banco comprimido Delta-E8M0
 * @param n_bruto quantidade total de escalas a verificar
 * @param erros_dev acumulador atômico de divergências encontradas
 * @return void
 * @llmdoc Fecha 100% da cobertura dos leitores de produção de `moe_m16.h`, `porta_expansao.h` e `reducao.h`.
 */
template <uint32_t NUM_SB>
__global__ void __launch_bounds__(256) verificar_roundtrip_fixo_delta_e8m0_kernel(const uint8_t* __restrict__ bruto,
                                                                                  const uint8_t* __restrict__ banco_comp,
                                                                                  uint32_t n_bruto,
                                                                                  uint32_t* __restrict__ erros_dev) {
    const uint32_t idx = uint32_t(blockIdx.x) * 256u + uint32_t(threadIdx.x);
    const uint32_t w32 = idx >> 5;
    const uint32_t lane = uint32_t(threadIdx.x & 31u);
    uint32_t lido_onda_fixa = 0u;
    bool ok_lote10 = true;
    if (((w32 + 1u) << 5) <= n_bruto) {
        lido_onda_fixa = ler_escala_onda32_delta_e8m0<NUM_SB>(banco_comp, w32, lane);
    }
    if (((w32 + 10u) << 5) <= n_bruto) {
        uint32_t lote10[10];
        const auto pf = preparar_onda32_lote_delta_e8m0<NUM_SB, 10>(banco_comp, w32);
        pf.decodificar_todos(banco_comp, w32, lane, lote10);
#pragma unroll
        for (int q = 0; q < 10; ++q) {
            if (lote10[q] != uint32_t(bruto[((w32 + uint32_t(q)) << 5) + lane])) {
                ok_lote10 = false;
            }
        }
    }
    if (idx >= n_bruto) return;
    const uint32_t esp = uint32_t(bruto[idx]);
    const uint32_t lido_fixo = ler_escala_fixo_delta_e8m0<NUM_SB>(banco_comp, idx);
    uint32_t hi_em = 0u;
    uint32_t b0_em = 0u;
    emitir_escala_fixo_delta_e8m0<NUM_SB>(banco_comp, idx, hi_em, b0_em);
    const uint32_t lido_fases = finalizar_escala_fixo_delta_e8m0<NUM_SB>(banco_comp, idx, hi_em, b0_em);
    const bool ok_onda = (((w32 + 1u) << 5) <= n_bruto) ? (lido_onda_fixa == esp) : true;
    if (lido_fixo != esp || lido_fases != esp || !ok_onda || !ok_lote10) {
        atomicAdd(erros_dev, 1u);
    }
}

/**
 * Resultado de compressão GPU de um único banco MoE `E8M0` alocado em `hipMalloc` alinhado a 256 B.
 */
struct BancoComprimidoDeltaE8M0 {
    uint8_t* ptr_dev = nullptr;       ///< buffer device alocado por `hipMalloc`
    uint32_t bytes_comp = 0u;         ///< tamanho exato em bytes do formato Delta-E8M0
    size_t bytes_alinhados256 = 0u;   ///< tamanho alocado (múltiplo de 256 B)
};

/**
 * Comprime na GPU um único banco MoE `E8M0` (`bytes_brutos` escalas, `NUM_SB` super-blocos) e verifica roundtrip `δ = 0`
 * tanto pelos leitores genéricos quanto pelos 4 leitores de produção com `NUM_SB` fixo em compilação.
 *
 * @tparam NUM_SB total constante de super-blocos esperado para os bancos MoE do modelo alvo
 * @param bruto_ptr ponteiro device do banco `E8M0` bruto original
 * @param bytes_brutos tamanho em bytes do banco bruto
 * @param nome_banco nome diagnóstico do banco
 * @return BancoComprimidoDeltaE8M0 buffer device recém-alocado e validado (`erros_roundtrip == 0`)
 * @throws std::runtime_error divergência de `NUM_SB`, falha HIP ou erro de roundtrip
 * @llmdoc Função autocontida e exception-safe compartilhada pelo `residente_pesos.exe` e pela carga própria do
 *   `mk395_host`, permitindo liberar imediatamente o banco `E8M0` bruto original (`-2,879 GiB` reais de VRAM).
 */
template <uint32_t NUM_SB>
inline BancoComprimidoDeltaE8M0 comprimir_um_banco_moe_delta_e8m0_hip(const uint8_t* bruto_ptr,
                                                                      uint32_t bytes_brutos,
                                                                      const std::string& nome_banco) {
    auto checar_hip = [&](hipError_t err, const char* etapa) {
        if (err != hipSuccess) {
            throw std::runtime_error("Delta-E8M0 (" + nome_banco + " / " + etapa + "): " + hipGetErrorString(err));
        }
    };
    if (!bruto_ptr || bytes_brutos == 0u) {
        throw std::runtime_error("Delta-E8M0: raw bank null or empty: " + nome_banco);
    }
    const uint32_t num_sb = contar_superblocos_delta_e8m0(bytes_brutos);
    if (num_sb != NUM_SB) {
        throw std::runtime_error("Delta-E8M0: num_sb=" + std::to_string(num_sb) + " differs from NUM_SB=" +
                                 std::to_string(NUM_SB) + " in " + nome_banco);
    }

    uint32_t* hi_dev = nullptr;
    uint32_t* bexc_dev = nullptr;
    uint32_t* off_dev = nullptr;
    uint32_t* err_dev = nullptr;
    uint8_t* dst_dev = nullptr;
    auto limpar_temp = [&]() noexcept {
        if (err_dev) { (void)hipFree(err_dev); err_dev = nullptr; }
        if (off_dev) { (void)hipFree(off_dev); off_dev = nullptr; }
        if (bexc_dev) { (void)hipFree(bexc_dev); bexc_dev = nullptr; }
        if (hi_dev) { (void)hipFree(hi_dev); hi_dev = nullptr; }
    };

    try {
        checar_hip(hipMalloc(reinterpret_cast<void**>(&hi_dev), size_t(num_sb) * sizeof(uint32_t)), "alloc hi");
        checar_hip(hipMalloc(reinterpret_cast<void**>(&bexc_dev), size_t(num_sb) * sizeof(uint32_t)), "alloc bexc");
        checar_hip(hipMalloc(reinterpret_cast<void**>(&off_dev), size_t(num_sb) * sizeof(uint32_t)), "alloc off");
        checar_hip(hipMalloc(reinterpret_cast<void**>(&err_dev), sizeof(uint32_t)), "alloc err");
        checar_hip(hipMemsetAsync(err_dev, 0, sizeof(uint32_t), nullptr), "zero err");

        const uint32_t blocos = (num_sb + 7u) / 8u;
        hipLaunchKernelGGL(analisar_superblocos_delta_e8m0_kernel, dim3(blocos), dim3(256u), 0, nullptr,
                           bruto_ptr, bytes_brutos, num_sb, hi_dev, bexc_dev);
        checar_hip(hipGetLastError(), "analisar");

        std::vector<uint32_t> bexc_host(num_sb);
        checar_hip(hipMemcpy(bexc_host.data(), bexc_dev, size_t(num_sb) * sizeof(uint32_t), hipMemcpyDeviceToHost),
                   "D2H bexc");
        std::vector<uint32_t> off_host(num_sb);
        uint64_t acum = 0u;
        for (uint32_t s = 0; s < num_sb; ++s) {
            off_host[s] = uint32_t(acum);
            acum += bexc_host[s];
        }
        if (acum > UINT32_MAX) {
            throw std::runtime_error("Delta-E8M0: fluxo_exc exceeded 4 GiB in " + nome_banco);
        }
        const uint32_t bytes_fluxo_exc = uint32_t(acum);
        const size_t bytes_c = calcular_bytes_banco_delta_e8m0(num_sb, bytes_fluxo_exc);
        if (bytes_c > UINT32_MAX) {
            throw std::runtime_error("Delta-E8M0: compressed bank exceeded 4 GiB in " + nome_banco);
        }
        const size_t bytes_alinhados = ((bytes_c + 255u) / 256u) * 256u;
        checar_hip(hipMalloc(reinterpret_cast<void**>(&dst_dev), bytes_alinhados), "alloc dst");
        checar_hip(hipMemsetAsync(dst_dev, 0, bytes_alinhados, nullptr), "zero dst");
        checar_hip(hipMemcpyAsync(off_dev, off_host.data(), size_t(num_sb) * sizeof(uint32_t), hipMemcpyHostToDevice,
                                  nullptr),
                   "H2D off");

        hipLaunchKernelGGL(empacotar_superblocos_delta_e8m0_kernel, dim3(blocos), dim3(256u), 0, nullptr,
                           bruto_ptr, bytes_brutos, num_sb, bytes_fluxo_exc, hi_dev, off_dev, dst_dev);
        checar_hip(hipGetLastError(), "empacotar");

        hipLaunchKernelGGL(verificar_roundtrip_delta_e8m0_kernel, dim3(num_sb), dim3(256u), 0, nullptr,
                           bruto_ptr, dst_dev, bytes_brutos, err_dev);
        checar_hip(hipGetLastError(), "roundtrip view");

        hipLaunchKernelGGL((verificar_roundtrip_fixo_delta_e8m0_kernel<NUM_SB>), dim3(num_sb), dim3(256u), 0, nullptr,
                           bruto_ptr, dst_dev, bytes_brutos, err_dev);
        checar_hip(hipGetLastError(), "roundtrip fixed");

        uint32_t erros = 0u;
        checar_hip(hipMemcpy(&erros, err_dev, sizeof(uint32_t), hipMemcpyDeviceToHost), "D2H err");
        if (erros != 0u) {
            throw std::runtime_error("Delta-E8M0: roundtrip failure (" + std::to_string(erros) +
                                     " mismatches) in " + nome_banco);
        }
        limpar_temp();
        return BancoComprimidoDeltaE8M0{dst_dev, uint32_t(bytes_c), bytes_alinhados};
    } catch (...) {
        limpar_temp();
        if (dst_dev) (void)hipFree(dst_dev);
        throw;
    }
}

}  // namespace mxfp4_delta_e8m0
