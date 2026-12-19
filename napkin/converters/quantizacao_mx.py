"""Quantização e desquantização MXFP4 e FP8 (receita Quark 0.13) em NumPy puro, sem PyTorch.

Responsabilidades:
- Converter BF16 (bits `uint16`) para FP32 e arredondar FP32 para BF16 (`uint16`) por par mais próximo (IEEE RNE);
- Calcular a escala E8M0 (`even` do Quark) e quantizar matrizes BF16/FP32 em MXFP4 (OCP E2M1 + E8M0, grupo de 32,
  empate para o par, zero sempre `+0`, par no nibble baixo), bit a bit igual ao Quark 0.13/0.15;
- Calcular a escala BF16 única da tabela PLE (`amax ÷ 448` arredondado a BF16) e construir uma tabela de consulta
  (LUT) de 64 KiB (`uint16 -> uint8`) que converte qualquer BF16 finito em FP8 OCP E4M3FN via quociente BF16
  arredondado ao par e saturado em ±448, bit a bit igual ao Quark 0.13;
- Desquantizar MXFP4 e E8M0 em NumPy puro para conferência e testes sem dependência de PyTorch.

@package napkin.quantizacao_mx
@llmdoc Substitui a dependência de PyTorch do conversor F4 mantendo paridade bit a bit (0 bytes divergentes nos
        65.536 valores BF16 de FP8 e nos blocos MXFP4 do Quark). Tudo roda em CPU sobre `numpy`. Mensagens de erro
        para a pessoa em inglês; identificadores e documentação em português.
"""

from __future__ import annotations

import numpy as np

GRUPO_MX = 32
"""Elementos por escala no MXFP4 do OCP MX."""

TABELA_E2M1 = np.array(
    (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0),
    dtype=np.float32,
)
"""Os 16 valores do E2M1 do OCP MX indexados pelo código de 4 bits (bit 3 = sinal, bits 2-1 = expoente, bit 0 = mantissa)."""

E2M1_PONTOS_MEDIOS = np.array((0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0), dtype=np.float32)
"""Pontos médios entre módulos consecutivos do E2M1 (0; 0,5; 1; 1,5; 2; 3; 4; 6)."""

E8M0_NAN = 0xFF
"""Código E8M0 reservado para NaN pelo OCP MX."""

FP8_E4M3_MAXIMO = np.float32(448.0)
"""Maior valor finito do OCP E4M3FN; divisor da escala por tensor do Quark e limite da saturação."""


def bf16_para_f32(bits_u16: np.ndarray) -> np.ndarray:
    """Converte bits BF16 (`uint16`) para `float32` exato sem perda.

    @param bits_u16 Array `np.uint16` com os padrões de bits BF16 (little-endian).
    @return np.ndarray Array `np.float32` com a mesma forma.
    @throws TypeError Se o array não for `np.uint16`.
    @llmdoc Desloca os 16 bits para a metade alta do FP32 (`<< 16`) e reinterpreta como `float32`.
    """
    if not isinstance(bits_u16, np.ndarray) or bits_u16.dtype != np.uint16:
        raise TypeError(f"bf16_para_f32 requires uint16 ndarray, got {type(bits_u16).__name__}/{getattr(bits_u16, 'dtype', None)}")
    return (bits_u16.astype(np.uint32) << np.uint32(16)).view(np.float32)


def bf16_tem_nao_finito(bits_u16: np.ndarray) -> bool:
    """Informa se algum valor BF16 (`uint16`) é Inf ou NaN.

    @param bits_u16 Array `np.uint16` com bits BF16.
    @return bool True se houver qualquer expoente 0xFF (bits 14..7 todos 1).
    @llmdoc Checagem direta em `uint16` sem alocar `float32`.
    """
    return bool(np.any((bits_u16 & np.uint16(0x7F80)) == np.uint16(0x7F80)))


def f32_para_bf16_u16(valores_f32: np.ndarray) -> np.ndarray:
    """Arredonda `float32` para bits BF16 (`uint16`) usando IEEE round-to-nearest-even (RNE).

    @param valores_f32 Array `np.float32` (qualquer forma).
    @return np.ndarray Array `np.uint16` com os bits BF16 arredondados ao par mais próximo.
    @throws TypeError Se o array não for `np.float32`.
    @llmdoc Preserva zeros com sinal, infinitos e NaN (promovido a qNaN); idêntico ao `.to(torch.bfloat16)`.
    """
    if not isinstance(valores_f32, np.ndarray) or valores_f32.dtype != np.float32:
        raise TypeError(f"f32_para_bf16_u16 requires float32 ndarray, got {getattr(valores_f32, 'dtype', None)}")
    u32 = np.ascontiguousarray(valores_f32).view(np.uint32)
    eh_nan = (u32 & np.uint32(0x7FFFFFFF)) > np.uint32(0x7F800000)
    # Soma 0x7FFF + LSB da mantissa BF16 para arredondar ao par mais próximo em um único add uint32.
    # Em ±Inf (0x7F800000 / 0xFF800000), o LSB é 0 e +0x7FFF mantém o expoente 0xFF sem transbordo.
    soma = u32 + np.uint32(0x7FFF) + ((u32 >> np.uint32(16)) & np.uint32(1))
    bf16 = (soma >> np.uint32(16)).astype(np.uint16)
    if np.any(eh_nan):
        bf16 = np.where(eh_nan, ((u32 >> np.uint32(16)) | np.uint32(0x0040)).astype(np.uint16), bf16)
    return bf16


def desquantizar_e8m0(codigos: np.ndarray) -> np.ndarray:
    """Converte códigos E8M0 (`uint8`) em escalas `float32` exatas `2^(e - 127)`.

    @param codigos Array `np.uint8` com expoentes E8M0.
    @return np.ndarray Array `np.float32` com a mesma forma.
    @throws TypeError Se o dtype não for `np.uint8`.
    @throws ValueError Se houver código `0xFF` (NaN no OCP MX).
    @llmdoc `e = 0` vira o subnormal `2^-127` (`1 << 22`); `1 <= e <= 254` vira o normal com expoente `e`.
    """
    if not isinstance(codigos, np.ndarray) or codigos.dtype != np.uint8:
        raise TypeError(f"E8M0 scale requires uint8 ndarray, got {getattr(codigos, 'dtype', None)}")
    if np.any(codigos == np.uint8(E8M0_NAN)):
        raise ValueError("E8M0 0xFF (NaN) code encountered in scale tensor")
    expoente = codigos.astype(np.uint32)
    bits = np.where(expoente == np.uint32(0), np.uint32(1 << 22), expoente << np.uint32(23))
    return bits.view(np.float32)


def desempacotar_e2m1(empacotado: np.ndarray) -> np.ndarray:
    """Separa os dois códigos E2M1 de cada byte, com o índice par no nibble baixo.

    @param empacotado Array `np.uint8` de forma `[..., n/2]`.
    @return np.ndarray Array `np.uint8` de forma `[..., n]` com códigos `0..15`.
    @throws TypeError Se o dtype não for `np.uint8`.
    @llmdoc Mesma ordem natural de nibbles do Quark 0.13/0.15 e do motor `gfx1151`.
    """
    if not isinstance(empacotado, np.ndarray) or empacotado.dtype != np.uint8:
        raise TypeError(f"Packed MXFP4 requires uint8 ndarray, got {getattr(empacotado, 'dtype', None)}")
    baixo = empacotado & np.uint8(0x0F)
    alto = empacotado >> np.uint8(4)
    saida = np.empty((*empacotado.shape[:-1], empacotado.shape[-1] * 2), dtype=np.uint8)
    saida[..., 0::2] = baixo
    saida[..., 1::2] = alto
    return saida


def desquantizar_mxfp4(peso: np.ndarray, escala: np.ndarray) -> np.ndarray:
    """Desquantiza peso MXFP4 do Quark (`uint8`) para `float32` exato.

    @param peso Array `np.uint8 [saida, entrada/2]`.
    @param escala Array `np.uint8 [saida, entrada/32]`.
    @return np.ndarray Array `np.float32 [saida, entrada]`.
    @throws ValueError Se as formas forem incompatíveis ou se o produto estourar `float32`.
    @llmdoc Usada para conferência em CPU sem PyTorch.
    """
    if peso.ndim != 2 or escala.ndim != 2:
        raise ValueError("MXFP4 dequantization requires 2D weight and scale tensors")
    saida, metade = peso.shape
    entrada = 2 * metade
    if entrada % GRUPO_MX or escala.shape != (saida, entrada // GRUPO_MX):
        raise ValueError(f"MXFP4 scale shape {escala.shape} incompatible with weight {peso.shape}")
    valores = TABELA_E2M1[desempacotar_e2m1(peso)].reshape(saida, entrada // GRUPO_MX, GRUPO_MX)
    resultado = (valores * desquantizar_e8m0(escala)[..., None]).reshape(saida, entrada)
    if not np.isfinite(resultado).all():
        raise ValueError("MXFP4 dequantization overflowed float32")
    return resultado


def expoente_e8m0_par(amax: np.ndarray) -> np.ndarray:
    """Escala E8M0 do MXFP4 no modo `even` do Quark a partir do `amax` de cada grupo de 32.

    @param amax Array `np.float32` finito e não negativo.
    @return np.ndarray Array `np.uint8` com códigos E8M0 (`expoente + 127`).
    @throws TypeError Se o dtype não for `np.float32`.
    @throws ValueError Se algum valor for negativo ou não finito.
    @llmdoc Reproduz exatamente o `even_round` do Quark: soma `2^21` aos bits do FP32, extrai o expoente,
            subtrai `127 + 2` (emax do E2M1) e prende em `[-127, 127]`.
    """
    if not isinstance(amax, np.ndarray) or amax.dtype != np.float32:
        raise TypeError(f"MXFP4 amax requires float32 ndarray, got {getattr(amax, 'dtype', None)}")
    if not np.isfinite(amax).all() or np.any(amax < np.float32(0.0)):
        raise ValueError("MXFP4 amax must be finite and non-negative")
    bits = np.ascontiguousarray(amax).view(np.int32).astype(np.int64)
    campo = ((bits + (1 << 21)) & 0x7F800000) >> 23
    expoente = np.where(campo == 0, -127, campo - 129)
    expoente = np.clip(expoente, -127, 127)
    return (expoente + 127).astype(np.uint8)


def quantizar_mxfp4_f32(valores: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Quantiza uma matriz 2D `float32` em MXFP4 com a receita exata do Quark (`even` + `half_even`).

    @param valores Array `np.float32 [saida, entrada]`, com `entrada` múltipla de 32 e finito.
    @return tuple[np.ndarray, np.ndarray] `(peso uint8 [saida, entrada/2], escala uint8 [saida, entrada/32])`.
    @throws TypeError Se o dtype não for `np.float32`.
    @throws ValueError Se a forma for inválida ou houver valor não finito.
    @llmdoc Empate nos pontos médios arredonda para o código de mantissa par; zero sai sempre como `+0` (código 0,
            nunca `-0`/código 8), idêntico ao export do Quark 0.13/0.15.
    """
    if not isinstance(valores, np.ndarray) or valores.dtype != np.float32:
        raise TypeError(f"quantizar_mxfp4_f32 requires float32 ndarray, got {getattr(valores, 'dtype', None)}")
    if valores.ndim != 2 or valores.shape[1] % GRUPO_MX != 0:
        raise ValueError(f"MXFP4 requires 2D weight with input width multiple of {GRUPO_MX}, got {valores.shape}")
    if not np.isfinite(valores).all():
        raise ValueError("Non-finite weight cannot be quantized to MXFP4")
    saida, entrada = valores.shape
    grupos = valores.reshape(saida, entrada // GRUPO_MX, GRUPO_MX)
    amax = np.abs(grupos).max(axis=-1)
    codigos_escala = expoente_e8m0_par(amax)
    quociente = grupos / desquantizar_e8m0(codigos_escala)[..., None]
    modulo = np.abs(quociente)
    indice = np.searchsorted(E2M1_PONTOS_MEDIOS, modulo, side="left")
    indice_limitado = np.minimum(indice, len(E2M1_PONTOS_MEDIOS) - 1)
    empate = (indice < len(E2M1_PONTOS_MEDIOS)) & (modulo == E2M1_PONTOS_MEDIOS[indice_limitado])
    indice = np.where(empate & ((indice & 1) == 1), indice + 1, indice)
    sinal = (np.signbit(quociente) & (indice != 0)).astype(np.uint8)
    codigos = (indice.astype(np.uint8) | (sinal << np.uint8(3))).reshape(saida, entrada)
    empacotado = (codigos[:, 0::2] | (codigos[:, 1::2] << np.uint8(4))).astype(np.uint8)
    return empacotado, codigos_escala


def quantizar_mxfp4_bf16(bits_u16: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Quantiza uma matriz 2D BF16 (`uint16`) em MXFP4 com a receita do Quark.

    @param bits_u16 Array `np.uint16 [saida, entrada]` com bits BF16 e `entrada` múltipla de 32.
    @return tuple[np.ndarray, np.ndarray] `(peso uint8 [saida, entrada/2], escala uint8 [saida, entrada/32])`.
    @throws TypeError Se o dtype não for `np.uint16`.
    @throws ValueError Se a forma for inválida ou houver Inf/NaN.
    @llmdoc Converte BF16 para FP32 sem perda e delega a `quantizar_mxfp4_f32`.
    """
    if not isinstance(bits_u16, np.ndarray) or bits_u16.dtype != np.uint16:
        raise TypeError(f"quantizar_mxfp4_bf16 requires uint16 ndarray, got {getattr(bits_u16, 'dtype', None)}")
    if bf16_tem_nao_finito(bits_u16):
        raise ValueError("Non-finite BF16 weight cannot be quantized to MXFP4")
    return quantizar_mxfp4_f32(bf16_para_f32(bits_u16))


def escala_fp8_por_tensor_u16(amax: float) -> int:
    """Calcula a escala BF16 (`uint16`) única da quantização FP8 E4M3 por tensor do Quark.

    @param amax Maior módulo finito e positivo encontrado na tabela BF16 (exato em BF16).
    @return int Padrão de 16 bits (`uint16`) do BF16 `round_even(fp32(amax) / 448.0)`.
    @throws ValueError Se `amax` não for finito, positivo ou exatamente representável em BF16.
    @llmdoc Idêntico a `escala_fp8_por_tensor` da F4 (`(valor / 448.0).to(torch.bfloat16)`).
    """
    valor = np.array([amax], dtype=np.float32)
    if not np.isfinite(valor[0]) or valor[0] <= np.float32(0.0):
        raise ValueError(f"FP8 amax must be finite and positive, got {amax!r}")
    if bf16_para_f32(f32_para_bf16_u16(valor))[0] != valor[0]:
        raise ValueError(f"FP8 amax must be exact in BF16, got {amax!r}")
    escala = valor / FP8_E4M3_MAXIMO
    return int(f32_para_bf16_u16(escala)[0])


def _f32_finito_para_fp8_e4m3fn_u8(valores_f32: np.ndarray) -> np.ndarray:
    """Converte `float32` finitos (já saturados em ±448) para códigos OCP FP8 E4M3FN (`uint8`, IEEE RNE).

    @param valores_f32 Array `np.float32` finito em `[-448.0, 448.0]`.
    @return np.ndarray Array `np.uint8` com os códigos OCP E4M3FN (`0x00..0x7E` e `0x80..0xFE`).
    @llmdoc Preserva o bit de sinal inclusive em `±0.0`. Para expoentes normais (`exp_f32 >= 121`, `|x| >= 2^-6`)
            arredonda a mantissa de 23 para 3 bits por RNE; para subnormais (`|x| < 2^-6`) multiplica por `2^9 = 512`
            em `float64` (exato para todo FP32) e usa `np.rint` (RNE), promovendo `8` ao menor normal `0x08`.
    """
    u32 = np.ascontiguousarray(valores_f32, dtype=np.float32).view(np.uint32)
    sinal = ((u32 >> np.uint32(24)) & np.uint32(0x80)).astype(np.uint8)
    abs_u32 = u32 & np.uint32(0x7FFFFFFF)
    exp_f32 = (abs_u32 >> np.uint32(23)).astype(np.int32)
    mant = abs_u32 & np.uint32(0x7FFFFF)

    # Caminho normal: |x| >= 2^-6 (exp_f32 >= 121).
    r_bit = (mant >> np.uint32(19)) & np.uint32(1)
    sticky = (mant & np.uint32(0x7FFFF)) != np.uint32(0)
    lsb = (mant >> np.uint32(20)) & np.uint32(1)
    inc = ((r_bit != np.uint32(0)) & (sticky | (lsb != np.uint32(0)))).astype(np.int32)
    m3 = (mant >> np.uint32(20)).astype(np.int32) + inc
    carry = (m3 == 8).astype(np.int32)
    m3 = np.where(carry != 0, 0, m3)
    exp_fp8 = (exp_f32 - 120) + carry
    codigo_normal = np.minimum((exp_fp8 << 3) | m3, 0x7E).astype(np.uint8)

    # Caminho subnormal: |x| < 2^-6 (exp_f32 < 121). Unidade subnormal = 2^-9 => escala exata × 512 em float64.
    abs_f64 = np.abs(valores_f32.astype(np.float64))
    passos_sub = np.rint(abs_f64 * 512.0).astype(np.int32)
    # passos_sub em 0..7 -> 0x00..0x07; passos_sub == 8 -> 0x08 (menor normal 2^-6).
    codigo_sub = np.clip(passos_sub, 0, 8).astype(np.uint8)

    magnitude = np.where(exp_f32 >= 121, codigo_normal, codigo_sub)
    return (sinal | magnitude).astype(np.uint8)


def construir_lut_fp8_bf16(escala_u16: int) -> np.ndarray:
    """Constrói a LUT de 64 KiB (`uint16 -> uint8`) de `BF16 -> FP8 E4M3FN` para uma escala BF16 fixa.

    @param escala_u16 Padrão `uint16` da escala BF16 positiva e finita (de `escala_fp8_por_tensor_u16`).
    @return np.ndarray Array `np.uint8` de forma `(65536,)` mapeando todo BF16 finito ao byte FP8 E4M3FN.
    @throws ValueError Se `escala_u16` não representar um BF16 finito e estritamente positivo.
    @llmdoc Reproduz bit a bit os dois arredondamentos do Quark 0.13:
            1) quociente `bf16(bf16_to_f32(x) / bf16_to_f32(escala))` (RNE em BF16);
            2) saturação em `[-448, +448]` e conversão RNE para OCP E4M3FN.
            Entradas não finitas recebem 0x7F na tabela, mas `quantizar_fp8_por_tensor_bf16` sempre rejeita
            qualquer entrada não finita antes do lookup.
    """
    if not isinstance(escala_u16, int) or isinstance(escala_u16, bool) or not 0 <= escala_u16 <= 0xFFFF:
        raise ValueError(f"FP8 BF16 scale must be uint16 int, got {escala_u16!r}")
    escala_arr = np.array([escala_u16], dtype=np.uint16)
    if bf16_tem_nao_finito(escala_arr):
        raise ValueError(f"FP8 BF16 scale must be finite, got 0x{escala_u16:04x}")
    fator = bf16_para_f32(escala_arr)[0]
    if not np.isfinite(fator) or fator <= np.float32(0.0):
        raise ValueError(f"FP8 BF16 scale must be positive and finite, got {float(fator)!r}")

    todos_u16 = np.arange(65536, dtype=np.uint16)
    finito = (todos_u16 & np.uint16(0x7F80)) != np.uint16(0x7F80)
    # Substitui entradas não finitas por 0.0 durante a divisão para evitar warning de floating-point.
    seguros_u16 = np.where(finito, todos_u16, np.uint16(0))
    with np.errstate(over="ignore"):
        quociente_f32 = bf16_para_f32(seguros_u16) / fator
    # Primeiro arredondamento (como `peso / escala` em torch.bfloat16).
    quociente_bf16_f32 = bf16_para_f32(f32_para_bf16_u16(quociente_f32))
    # Saturação em ±448 e segundo arredondamento para E4M3FN.
    saturado = np.clip(quociente_bf16_f32, -FP8_E4M3_MAXIMO, FP8_E4M3_MAXIMO)
    lut = _f32_finito_para_fp8_e4m3fn_u8(saturado)
    lut = np.where(finito, lut, np.uint8(0x7F)).astype(np.uint8)
    return lut


def quantizar_fp8_por_tensor_bf16(bits_u16: np.ndarray, lut: np.ndarray) -> np.ndarray:
    """Quantiza um bloco BF16 (`uint16`) para FP8 E4M3FN (`uint8`) via LUT de 64 KiB.

    @param bits_u16 Array `np.uint16` com os bits BF16 do bloco.
    @param lut Tabela `(65536,) uint8` produzida por `construir_lut_fp8_bf16`.
    @return np.ndarray Array `np.uint8` de mesma forma com os códigos OCP FP8 E4M3FN.
    @throws TypeError Se os dtypes ou formato da LUT estiverem fora do contrato.
    @throws ValueError Se houver qualquer elemento não finito no bloco BF16.
    @llmdoc Lookup direto em L2 (`lut[bits_u16]`): zero PyTorch, múltiplos GB/s em CPU e paridade bit a bit.
    """
    if not isinstance(bits_u16, np.ndarray) or bits_u16.dtype != np.uint16:
        raise TypeError(f"quantizar_fp8_por_tensor_bf16 requires uint16 ndarray, got {getattr(bits_u16, 'dtype', None)}")
    if not isinstance(lut, np.ndarray) or lut.dtype != np.uint8 or lut.shape != (65536,):
        raise TypeError("FP8 LUT must be a (65536,) uint8 ndarray")
    if bf16_tem_nao_finito(bits_u16):
        raise ValueError("Non-finite BF16 weight cannot be quantized to FP8")
    return lut[bits_u16]
