"""Tabela única de alvo GPU (gfx942 MI300X, gfx950 MI350X, gfx1151 Radeon 8060S) e backend ATOM por alvo.

Owner da suposição de hardware: compilador, ambiente, provas e runtime consultam
esta tabela em vez de fixar `gfx942`, 304 CUs, 64 KiB de LDS ou FP8 FNUZ. O alvo
efetivo é sempre resolvido: parâmetro explícito > variável `MK_ALVO_GPU` >
topologia KFD (sysfs, sem abrir /dev/kfd nem criar contexto HIP) > rocminfo do
runtime quando não há KFD (WSL do 395, GPU por /dev/dxg; sob a trava única de GPU). `ausentes` marca o que o alvo
não tem (no gfx1151: MFMA, AGPR, FP8 em hardware, sc0/sc1/nt, xcc_id, buffer_wbl2) e `exigir_recurso` recusa. Para uma
consulta com Torch já admitido, `conferir_torch` compara `gcnArchName` e
`multi_processor_count` com o alvo resolvido. Somente stdlib; não importa Torch.

Os números por alvo são de catálogo (ISA/whitepaper AMD) e da topologia KFD
observada; não substituem a sonda de residência do runtime nem provas de ISA.
`recursos` lista instruções/capacidades novas do alvo que o código pode usar
quando a frente dona provar; a presença na tabela não é aprovação numérica.

D-MI300-29: cada alvo tem o próprio fonte (`NATIVE_POR_ALVO`) e os cores de produção dele (`CORES_POR_ALVO`, com o
-D que escolhe o core); o header de constantes é um por alvo.

CLI: `python -m runtime.alvo_gpu [--alvo gfx950] [--json] [--alvo gfx950 --header native/gfx950/alvo_gpu.h]`.

@package napkin.programas.gerador.runtime
@llmdoc Sem alvo padrão: alvo fora da tabela, hardware que diverge da entrada ou falta de topologia (KFD e rocminfo) é
    erro explícito. O gfx1151 não tem backend ATOM (BACKEND_POR_ALVO) e o pedido de backend para ele falha.
"""
import argparse
import copy
from dataclasses import dataclass, field, asdict, replace
import functools
import json
import os
from pathlib import Path
import re
import subprocess
import sys

# Raiz dos builds do backend ATOM (alvos MI300/MI350), fora do NAPKIN: só os alvos com ATOM a usam; no gfx1151 o
# caminho nunca é aberto. Sem a variável, fica um marcador que falha em qualquer uso.
ENV_RAIZ_ATOM = 'MK_RAIZ_ATOM'
HOST = Path(os.environ.get(ENV_RAIZ_ATOM, '<MK_RAIZ_ATOM não definida>'))
ENV_ALVO = 'MK_ALVO_GPU'
ENV_BACKEND = 'MK_BACKEND_ATOM'
TOPOLOGIA_KFD = Path('/sys/class/kfd/kfd/topology/nodes')
# WSL: sem KFD; topologia pelo rocminfo (MK_ROCMINFO ou o do PATH), sob a trava única de GPU.
ENV_ROCMINFO = 'MK_ROCMINFO'
ROCMINFO_RUNTIME = Path('rocminfo')
TRAVA_GPU_WSL = '/tmp/mk395-gpu.lock'


@dataclass(frozen=True)
class AlvoGpu:
    gfx: str
    produto: str
    familia: str
    versao_kfd: int              # gfx_target_version da topologia KFD
    cus: int                     # CUs ativos do produto (sysfs substitui quando detectado)
    xcds: int
    cus_por_xcd: int
    simds_por_cu: int
    waves_por_simd: int
    wave: int
    lds_por_cu_bytes: int
    lds_max_workgroup_bytes: int
    vgprs_por_simd: int          # registradores por lane no arquivo unificado do SIMD (VGPR+AGPR)
    vgpr_arch_max: int           # VGPR arquiteturais por wave
    agpr_max: int                # AGPR (acumuladores) por wave
    granulo_vgpr: int
    sgpr_max: int
    fp8_formato: str             # FNUZ (gfx942) × OCP (gfx950)
    fp8_torch: str               # nome do dtype Torch nativo do aiter neste alvo
    fp8_max: float
    fp8_ocp: bool
    ctas_por_cu_padrao: int      # grid operacional padrão = CUs × este fator (fixo_2_por_mp)
    l2_por_xcd_bytes: int
    mall_bytes: int
    # Contrato do fonte do alvo (D-MI300-29): lista máxima do programa estático (modo CADEIA de produção), a
    # LISTA_CADEIA_MAXIMA de native/<alvo>/calibracao.h (pelo MK_ALVO_LISTA_CADEIA_MAXIMA do header); o serving recusa
    # o grafo maior no preparo. gfx942: o limite do formato do índice nos `pais` (L25); gfx950: o do INTEG19.
    lista_cadeia_maxima: int
    recursos: tuple = field(default_factory=tuple)
    wallclock_khz: int = 100000   # s_memrealtime; confirmar WallClockRate na admissão física
    ctas_por_cu_alt: int = 4
    # Capacidades que o alvo NÃO tem (o caminho CDNA não pode ser escolhido nele): exigir_recurso recusa pelo nome.
    ausentes: tuple = field(default_factory=tuple)
    # CUs por "multiprocessador" do runtime HIP (multiProcessorCount): 1 no CDNA; 2 no RDNA em modo WGP (o runtime do
    # gfx1151 relata 20 = WGPs, medido no F0 do PORTE-395).
    cus_por_multiprocessador: int = 1
    # CTAs por CU do grid persistente do programa estático (modo CADEIA): 0 = ctas_por_cu_padrao (CDNA: o grid do
    # programa é o operacional, 608/512). gfx1151: a sonda de residência da F4 (PORTE-395) deu 80 CTAs de 128 (4 por
    # WGP), o dobro do grid base de 1 CTA por CU que o fonte usa nas faixas P4.
    ctas_por_cu_programa: int = 0

    @property
    def grid_programa(self):
        """Grid persistente do programa estático (o que o gerador recorta e o plano por CTA usa).

        @return: int (CUs x ctas_por_cu_programa, ou grid_padrao quando o campo é 0)
        @llmdoc Nos alvos CDNA é igual ao grid_padrao (o programa de produção não muda); no gfx1151 é 80, da sonda.
        """
        return self.cus*(self.ctas_por_cu_programa or self.ctas_por_cu_padrao)

    @property
    def multiprocessadores(self):
        """multiProcessorCount que o runtime HIP/Torch relata para o alvo (CUs ÷ cus_por_multiprocessador)."""
        return self.cus // self.cus_por_multiprocessador

    def exigir_recurso(self, recurso):
        """Recusa o recurso ausente do alvo ou fora dos recursos dele (sem fallback para outro caminho).

        @param recurso: nome do recurso (ex. 'sc0_sc1_nt', 'mfma', 'wmma_bf16_16x16x16')
        @return: True
        @throws ValueError: recurso marcado como ausente ou não listado nos recursos do alvo
        @llmdoc As famílias marcadas em `ausentes` casam por prefixo ('mfma' recusa todo 'mfma_*'), para nenhum corpo
            CDNA (MFMA, FP8, sc0/sc1/nt, xcc_id, buffer_wbl2) ser escolhido num alvo RDNA por engano.
        """
        if any(recurso == a or recurso.startswith(a + '_') for a in self.ausentes):
            raise ValueError('Recurso %s ausente no %s (%s)' % (recurso, self.gfx, self.familia))
        if recurso not in self.recursos:
            raise ValueError('Recurso %s fora dos recursos do %s: %s' % (recurso, self.gfx, ', '.join(self.recursos)))
        return True

    @property
    def grid_alt(self):
        """Grid do core alternativo: CUs × ctas_por_cu_alt."""
        return self.cus*self.ctas_por_cu_alt

    @property
    def ksplit_aiter_lote_max(self):
        """get_ksplit Original Qwen: topk10 × ceil(inter640/tileN128) < CUs."""
        return (self.cus - 1) // (10 * ((640 + 127) // 128))

    @property
    def segmentos_anel(self):
        """Potência de dois que cobre cada CTA do maior grid de catálogo."""
        return max(1024, 1 << (self.grid_alt - 1).bit_length())

    @property
    def grid_padrao(self):
        """Grid operacional padrão: CUs × ctas_por_cu_padrao."""
        return self.cus*self.ctas_por_cu_padrao

    def ctas_por_cu_lds(self, lds_bytes):
        """Teto de CTAs/CU pela LDS (sem VGPR/waves); conta, não residência sondada."""
        if type(lds_bytes) is not int or lds_bytes < 0:
            raise ValueError('LDS em bytes inteiros não negativos')
        return self.waves_por_simd*self.simds_por_cu if lds_bytes == 0 else self.lds_por_cu_bytes//lds_bytes

    def ondas_por_simd_vgpr(self, vgprs):
        """Waves/SIMD permitidas por VGPR+AGPR alocados (granulo do alvo)."""
        if type(vgprs) is not int or not 0 < vgprs <= self.vgprs_por_simd:
            raise ValueError('VGPR fora do arquivo do SIMD')
        alocado = -(-vgprs//self.granulo_vgpr)*self.granulo_vgpr
        return min(self.waves_por_simd, self.vgprs_por_simd//alocado)

    def resumo(self):
        """Dict serializável da entrada (com os campos derivados)."""
        d = asdict(self)
        d['recursos'] = list(self.recursos)
        d['grid_padrao'] = self.grid_padrao
        d['grid_programa'] = self.grid_programa
        d['multiprocessadores'] = self.multiprocessadores
        d['grid_alt'] = self.grid_alt
        d['segmentos_anel'] = self.segmentos_anel
        d['ksplit_aiter_lote_max'] = self.ksplit_aiter_lote_max
        return d


ALVOS = {
    'gfx942': AlvoGpu(
        gfx='gfx942', produto='MI300X', familia='CDNA3', versao_kfd=90402,
        cus=304, xcds=8, cus_por_xcd=38, simds_por_cu=4, waves_por_simd=8, wave=64,
        lds_por_cu_bytes=64*1024, lds_max_workgroup_bytes=64*1024,
        vgprs_por_simd=512, vgpr_arch_max=256, agpr_max=256, granulo_vgpr=8, sgpr_max=102,
        fp8_formato='E4M3FNUZ', fp8_torch='float8_e4m3fnuz', fp8_max=240.0, fp8_ocp=False,
        ctas_por_cu_padrao=2, l2_por_xcd_bytes=4*1024**2, mall_bytes=256*1024**2, lista_cadeia_maxima=1 << 30,
        recursos=('mfma_f8_fnuz_16x16x32', 'mfma_bf16_16x16x16', 'cvt_pk_fp8_fnuz', 'sc0_sc1_nt')),
    'gfx950': AlvoGpu(
        gfx='gfx950', produto='MI350X', familia='CDNA4', versao_kfd=90500,
        cus=256, xcds=8, cus_por_xcd=32, simds_por_cu=4, waves_por_simd=8, wave=64,
        lds_por_cu_bytes=160*1024, lds_max_workgroup_bytes=160*1024,
        vgprs_por_simd=512, vgpr_arch_max=256, agpr_max=256, granulo_vgpr=8, sgpr_max=102,
        fp8_formato='E4M3FN_OCP', fp8_torch='float8_e4m3fn', fp8_max=448.0, fp8_ocp=True,
        ctas_por_cu_padrao=2, l2_por_xcd_bytes=4*1024**2, mall_bytes=256*1024**2, lista_cadeia_maxima=1 << 18,
        recursos=('mfma_f8f6f4_16x16x128', 'mfma_f8f6f4_32x32x64', 'mfma_escalada_mx',
                  'mfma_bf16_16x16x32', 'mfma_bf16_32x32x16', 'cvt_pk_fp8_ocp', 'cvt_scalef32',
                  'cvt_pk_bf16_f32', 'ds_read_b64_tr', 'global_load_lds_dwordx3_x4',
                  'permlane16_32_swap', 'bitop3', 'lds_160k', 'sc0_sc1_nt')),
    # Ryzen AI MAX+ 395 (Radeon 8060S, RDNA 3.5), plano PORTE-395 F2. Do rocminfo do WSL (04/11/2026): 40 CUs, 2 SIMDs
    # por CU (4 por WGP, 20 WGPs), wave32, 32 waves por CU, L2 2 MiB, L3 (Infinity Cache) 32 MiB. Do catálogo LLVM/ISA
    # RDNA3 (não medido): 1536 VGPRs por lane no SIMD em wave32 (FeatureGFX11FullVGPRs do gfx1151), grânulo 24,
    # 106 SGPRs, LDS de 64 KiB por workgroup. Sem MFMA nem AGPR (só WMMA 16x16x16), sem XCD, sem FP8 em hardware
    # (FP8 do modelo é desquantizado em VALU: campos fp8_* None, quem pedir o dtype nativo falha). Grid padrão de 1 CTA
    # por CU (40, plano F4) até a sonda de residência; sem lista de cadeia própria ainda, herda o limite do gfx942.
    # Medido no F0: o runtime relata multiProcessorCount=20 (WGPs) e não há s_memrealtime/s_memtime (o relógio de
    # 100 MHz é __builtin_readsteadycounter -> s_sendmsg_rtn_b64 MSG_RTN_GET_REALTIME; wall_clock64 do HIP já usa ele).
    'gfx1151': AlvoGpu(
        gfx='gfx1151', produto='Radeon 8060S (Ryzen AI MAX+ 395)', familia='RDNA3.5', versao_kfd=110501,
        cus=40, xcds=1, cus_por_xcd=40, simds_por_cu=2, waves_por_simd=16, wave=32,
        lds_por_cu_bytes=64*1024, lds_max_workgroup_bytes=64*1024,
        vgprs_por_simd=1536, vgpr_arch_max=256, agpr_max=0, granulo_vgpr=24, sgpr_max=106,
        fp8_formato=None, fp8_torch=None, fp8_max=None, fp8_ocp=False,
        ctas_por_cu_padrao=1, l2_por_xcd_bytes=2*1024**2, mall_bytes=32*1024**2, lista_cadeia_maxima=1 << 30,
        recursos=('wave32', 'wmma_f16_16x16x16', 'wmma_bf16_16x16x16', 'wmma_iu8_16x16x16', 'wmma_iu4_16x16x16',
                  'glc_slc_dlc', 'buffer_gl0_inv', 'buffer_gl1_inv', 'dpp8', 'permlane16', 'lds_64k_workgroup'),
        ausentes=('mfma', 'agpr', 'fp8_hw', 'cvt_pk_fp8', 'sc0_sc1_nt', 'xcc_id', 'buffer_wbl2', 'buffer_inv_sc1',
                  'wave64', 'dpp_wave64', 'dpp_row_bcast', 'xcd', 's_memrealtime', 'hwreg_hw_id', 'pk_f32'),
        cus_por_multiprocessador=2, ctas_por_cu_programa=2),
}
ALVO_LEGADO = 'gfx942'  # estado MI300X congelado na tag mi300x-final; só referência de compatibilidade

# D-MI300-29: um fonte por alvo, só com o caminho de produção dele (gerado por scripts/separacao/gerar_native.py).
# Cores de produção de cada alvo e o -D que escolhe o core na árvore do alvo (o único -D de produção que sobrou):
# gfx942 core (2 CTAs/CU) e core_b2alt (4 CTAs/CU, módulo alternativo do target M8/M16); gfx950 core de todas as
# formas e os kernels por classe de forma (perfil_producao_mi300.CORE_POR_FORMA).
NATIVE_POR_ALVO = {'gfx942': 'native/gfx942', 'gfx950': 'native/gfx950', 'gfx1151': 'native/gfx1151'}
CORES_POR_ALVO = {'gfx942': {'core': (), 'core_b2alt': ('-DMK_CORE_B2ALT=1',)},
                  'gfx950': {'core': (), 'classe8': ('-DMK_CLASSE_FORMA=8',), 'classe16': ('-DMK_CLASSE_FORMA=16',)},
                  'gfx1151': {'core': ()}}


REGISTRO_CORES = Path(__file__).resolve().with_name('cores_producao.json')


@functools.lru_cache(maxsize=None)
def _registro_cores(caminho):
    """Registro de cores lido uma vez por caminho (cache)."""
    return json.loads(Path(caminho).read_text(encoding='utf8'))


def registro_core(nome, core, *, registro=None):
    """Registro de produção do core (cópia): as chaves que o compilacao.json do core grava (flags, capabilities,
    domínios, ABI), de runtime/cores_producao.json.

    @param nome: alvo
    @param core: nome do core em CORES_POR_ALVO[nome]
    @param registro: caminho do registro (padrão: o deste checkout)
    @return: dict
    @throws ValueError: alvo/core fora da tabela ou ausentes do registro
    @llmdoc O registro é a configuração de produção de que native/<alvo> foi gerado (scripts/separacao); não é opção.
    """
    defines_do_core(nome, core)
    r = _registro_cores(str(Path(registro or REGISTRO_CORES).resolve()))
    if r.get('schema') != 'cores-producao-v1' or core not in r['alvos'].get(nome, {}):
        raise ValueError('Registro de cores sem o core %s/%s' % (nome, core))
    return copy.deepcopy(r['alvos'][nome][core])


def native_do_alvo(nome):
    """Pasta do fonte do alvo, relativa à raiz do checkout.

    @param nome: 'gfx942' | 'gfx950' | 'gfx1151'
    @return: str ('native/gfx942' | 'native/gfx950' | 'native/gfx1151')
    @throws ValueError: alvo fora da tabela
    """
    alvo(nome)
    return NATIVE_POR_ALVO[nome]


def defines_do_core(nome, core):
    """-D que escolhe o core de produção na árvore do alvo.

    @param nome: alvo
    @param core: nome do core em CORES_POR_ALVO[nome]
    @return: tuple de str
    @throws ValueError: core fora da tabela do alvo
    """
    alvo(nome)
    if core not in CORES_POR_ALVO[nome]:
        raise ValueError('Core %r fora dos cores de produção do %s: %s' % (core, nome, ', '.join(CORES_POR_ALVO[nome])))
    return CORES_POR_ALVO[nome][core]


@dataclass(frozen=True)
class BackendAtom:
    nome: str
    alvo: str
    raiz: Path                   # .../build/backend (ATOM, aiter, venv privado)
    pins: dict                   # HEAD exato dos checkouts (git rev-parse)
    upstream: dict               # base upstream dos branches locais (informativo)
    transformers: str
    artefatos_instalacao: tuple  # arquivos relativos à raiz fechados pelo guard
    aiter_configs: dict          # env AITER_CONFIG_* → tabela tunada, relativa à raiz ou absoluta ({} = tabelas do
                                 # próprio aiter)
    aiter_jit_dir: str | None    # AITER_JIT_DIR relativo à raiz; None = módulos JIT dentro do checkout aiter
    env_execucao: dict           # env específico do backend aplicado pelo helper FP8Linear (além do comum)
    legado: bool
    checkout: str | None = None  # nome do backend dono do checkout (pins de fonte); None = o próprio nome

    @property
    def chave_pins(self):
        """Chave das tabelas `por_backend`: o checkout físico. Dois backends sobre a mesma raiz (o rocm101 do
        gfx950 e o do gfx942) leem os mesmos arquivos, então os SHA-256 de fonte pinados valem para os dois."""
        return self.checkout or self.nome

    @property
    def atom(self):
        """Checkout ATOM do backend."""
        return self.raiz/'ATOM'

    @property
    def aiter(self):
        """Checkout aiter do backend."""
        return self.raiz/'aiter'

    @property
    def site_privado(self):
        """site-packages do venv privado do backend."""
        return self.raiz/'venv/lib/python3.12/site-packages'

    def resumo(self):
        """Checkout ATOM do backend."""
        d = asdict(self)
        d['raiz'] = str(self.raiz)
        d['artefatos_instalacao'] = list(self.artefatos_instalacao)
        return d

    def env_aiter(self):
        """Env do aiter deste backend (JIT e tabelas tunadas), com caminhos absolutos; só os que existem."""
        env = {} if self.aiter_jit_dir is None else {'AITER_JIT_DIR': str(self.raiz/self.aiter_jit_dir)}
        for nome, rel in self.aiter_configs.items():
            if not (self.raiz/rel).is_file():
                raise FileNotFoundError('Tabela aiter do backend %s ausente: %s' % (self.nome, rel))
            env[nome] = str(self.raiz/rel)
        return env


BACKENDS = {
    'fp8-mi300-r4': BackendAtom(
        nome='fp8-mi300-r4', alvo='gfx942', raiz=HOST/'build/frente-backend-fp8-mi300-r4/build/backend',
        pins={'ATOM': '922b3519628a002ae9dbdd4d30683e17d372ff00',
              'aiter': 'c99c361b55e4345e453e6a9f4898f5538ccf1f99',
              'aiter/3rdparty/composable_kernel': '1f66d862231703a0f354e5771e58573139bb6efb'},
        upstream={}, transformers='5.16.1',
        artefatos_instalacao=('atom-install-r1.json', 'aiter-install-r1.json',
                              'deps-atom-pip-r1.json', 'deps-aiter-pip-r1.json'),
        aiter_configs={}, aiter_jit_dir='aiter-jit',
        env_execucao={'ATOM_USE_TRITON_GEMM': '1', 'ATOM_FP8_BLOCKSCALE_WEIGHT_PRESHUFFLE': '0',
                      'ATOM_FP8_BLOCKSCALE_USE_E8M0_SCALE': '0'},
        legado=True),
    'rocm101': BackendAtom(
        nome='rocm101', alvo='gfx950', raiz=HOST/'build/frente-backend-rocm101/build/backend',
        pins={'ATOM': 'df4829e74b2a9d6ea98e4fc14e655a3acb749f61',
              'aiter': 'b0817d26f7ad514e910b86883d1ac118decff284',
              'aiter/3rdparty/composable_kernel': '96afae1d54fc79c26857de7e1683b0dde1ff3c6f'},
        upstream={'ATOM': '6e9b3e1c5b50b9e6a3b2f8bcf651a9b0229d3ac0',
                  'aiter': '86f0a5a92f0a7474b7036e0a3279a7fcb41d2ed9'},
        transformers='5.16.1',
        artefatos_instalacao=('atom-install.json', 'aiter-install.json', 'pip-freeze-backend.txt'),
        # Tabelas campeãs (PR aiter#5870); trocar pelas finais do tuning gfx950 quando publicadas.
        aiter_configs={'AITER_CONFIG_FMOE': 'aiter-configs-campeao/tuned_fmoe.csv',
                       'AITER_CONFIG_GEMM_BF16': 'aiter-configs-campeao/bf16_tuned_gemm.csv'},
        # Env campeão de serve_atom_rocm101.sh (PR5820 HC/conv, decode GDN FlyDSL, IPC legado, sem dmabuf no
        # mooncake, environ observável dos workers). ReplaySSM fica com o owner do serving (--replayssm 0).
        aiter_jit_dir=None,
        # MEM-FIXA (D-MI350-10): memória do host vista pela GPU que o kernel não migra. Sem isso, a compactação
        # (kcompactd) e munmap/madvise de faixas mapeadas suspendem todas as filas do processo (kgd2kfd_quiesce_mm,
        # 7–650 ms). HSA_USERPTR_FOR_PAGED_MEM=0: as alocações de host do ROCr/HIP (hipHostMalloc, pinned do Torch,
        # staging, sinais, kernarg) viram BO GTT do kernel em vez de userptr de memória anônima. GPU_PINNED_MIN_XFER_SIZE
        # alto: o hipMemcpy de memória paginável passa pelo staging (GTT) em vez de registrar a faixa do usuário por
        # SVM, registro que fica mapeado na GPU depois do unlock. Vale para os dois braços (BASE e MK) e o child R63.
        env_execucao={'ATOM_PR5820_HC': '1', 'ATOM_PR5820_CONV': '1', 'ATOM_GDN_DECODE_BACKEND': 'flydsl',
                      'HSA_ENABLE_IPC_MODE_LEGACY': '1', 'MOONCAKE_DISABLE_HIP_DMABUF': '1', 'SPT_NOENV': '1',
                      'HSA_USERPTR_FOR_PAGED_MEM': '0', 'GPU_PINNED_MIN_XFER_SIZE': '4194304'},
        legado=False),
}
# ROCm 10.1 na MI300X (D-MI300-1/D4, 23/10/2026): o mesmo checkout campeão rocm101 (ATOM df4829e7, aiter b0817d26)
# servindo o gfx942. O env é o da BASE no gfx942 (serve_atom_rocm101.sh com ALVO=gfx942): o mesmo do gfx950 sem a
# MEM-FIXA (MEM_FIXA=0 no gfx942, não medida lá), para os dois braços subirem com o mesmo environ. ReplaySSM fica com
# o owner do serving: o MK gfx942 exige o decode ReplaySSM (forward_composto_mi300.GDN._modo), então os dois braços
# usam --replayssm 1 / ATOM_ENABLE_REPLAYSSM=1.
# Tabelas do aiter (D-MI300-7): as v2 da BASE tunada T1 da R2 (execucoes/MI300-R2/R2-BASE, D-MI300-22), as mesmas do
# r2-base/scripts/subir_base.sh tunado
# (campeãs + 99 linhas BF16 gfx942/cu304; FMOE = cópia byte a byte da campeã), nos dois braços e no child do A/B.
# O SHA de cada tabela fica no pacote gfx942 (pacote_producao_mi350.stack_bench), que recusa qualquer outra.
# O fp8-mi300-r4 continua admitido por MK_BACKEND_ATOM (histórico P20), mas o build dele não existe neste host.
_MEM_FIXA = ('HSA_USERPTR_FOR_PAGED_MEM', 'GPU_PINNED_MIN_XFER_SIZE')
# Pasta das tabelas tunadas do aiter no gfx942 (MK_TABELAS_AITER_GFX942), fora do NAPKIN; sem a variável, um marcador
# que falha em qualquer uso.
TABELAS_T1_GFX942 = Path(os.environ.get('MK_TABELAS_AITER_GFX942', '<MK_TABELAS_AITER_GFX942 não definida>'))
BACKENDS['rocm101-gfx942'] = replace(
    BACKENDS['rocm101'], nome='rocm101-gfx942', alvo='gfx942', checkout='rocm101',
    aiter_configs={'AITER_CONFIG_FMOE': str(TABELAS_T1_GFX942/'tuned_fmoe.csv'),
                   'AITER_CONFIG_GEMM_BF16': str(TABELAS_T1_GFX942/'bf16_tuned_gemm.csv')},
    env_execucao={k: v for k, v in BACKENDS['rocm101'].env_execucao.items() if k not in _MEM_FIXA})
BACKEND_POR_ALVO = {'gfx942': 'rocm101-gfx942', 'gfx950': 'rocm101'}


def _ler_propriedades(path):
    """Campos inteiros `nome valor` de um arquivo properties da topologia KFD."""
    campos = {}
    for linha in Path(path).read_text(encoding='ascii').splitlines():
        partes = linha.split()
        if len(partes) == 2 and partes[1].isdigit():
            campos[partes[0]] = int(partes[1])
    return campos


def nome_gfx(versao):
    """gfx_target_version KFD (ex. 90500) → nome LLVM (gfx950); stepping em hexadecimal."""
    if type(versao) is not int or versao <= 0:
        raise ValueError('gfx_target_version inválida')
    return 'gfx%d%d%x' % (versao//10000, (versao//100) % 100, versao % 100)


def detectar_kfd(topologia=TOPOLOGIA_KFD):
    """Lê a topologia KFD (sysfs); não abre /dev/kfd. Recusa GPUs heterogêneas."""
    gpus = []
    for props in sorted(Path(topologia).glob('*/properties')):
        c = _ler_propriedades(props)
        versao = c.get('gfx_target_version', 0)
        if not versao:
            continue  # nó CPU
        if not c.get('simd_per_cu') or c.get('simd_count', 0) % c['simd_per_cu']:
            raise ValueError('Topologia KFD sem contagem de CUs coerente: '+str(props))
        gpus.append(dict(gfx=nome_gfx(versao), versao_kfd=versao, cus=c['simd_count']//c['simd_per_cu'],
                         xcds=c.get('num_xcc'),
                         lds_por_cu_bytes=c['lds_size_in_kb']*1024 if c.get('lds_size_in_kb') else None,
                         waves_por_simd=c.get('max_waves_per_simd'), wave=c.get('wave_front_size'),
                         simds_por_cu=c['simd_per_cu']))
    if not gpus:
        raise RuntimeError('Nenhuma GPU na topologia KFD')
    if any(g != gpus[0] for g in gpus):
        raise ValueError('GPUs heterogêneas não admitidas')
    return dict(gpus[0], gpus=len(gpus), fonte='sysfs KFD topology; dispositivo não aberto')


def alvo(nome):
    """Entrada da tabela pelo nome LLVM; recusa alvo não admitido (sem fallback)."""
    if nome not in ALVOS:
        raise ValueError('Alvo GPU não admitido: %r (admitidos: %s)' % (nome, ', '.join(sorted(ALVOS))))
    return ALVOS[nome]


def _conferir_kfd(base, kfd):
    """O hardware observado tem de caber na entrada da tabela (CUs podem ser parciais)."""
    divergentes = [k for k in ('versao_kfd', 'xcds', 'lds_por_cu_bytes', 'waves_por_simd', 'wave', 'simds_por_cu')
                   if kfd.get(k) is not None and kfd[k] != getattr(base, k)]
    if divergentes:
        raise ValueError('Topologia KFD diverge da tabela %s em %s' % (base.gfx, ', '.join(divergentes)))
    if not 0 < kfd['cus'] <= base.cus or kfd['cus'] % base.xcds:
        raise ValueError('CUs KFD %d incompatíveis com %s (%d em %d XCDs)' % (kfd['cus'], base.gfx, base.cus, base.xcds))
    return replace(base, cus=kfd['cus'], cus_por_xcd=kfd['cus']//base.xcds)


def analisar_rocminfo(texto):
    """Agente GPU da saída do rocminfo: nome gfx, CUs, SIMDs por CU, wave e waves por SIMD. Recusa GPUs heterogêneas.

    @param texto: saída textual do rocminfo
    @return: dict no formato de detectar_kfd (campos que o rocminfo não dá ficam None)
    @throws RuntimeError: nenhum agente GPU na saída
    @throws ValueError: agente GPU sem os campos de contagem ou GPUs heterogêneas
    @llmdoc Caminho do WSL (GPU por /dev/dxg, sem /sys/class/kfd): o rocminfo do runtime é a única topologia
        disponível; os campos são os mesmos que _conferir_kfd compara com a tabela.
    """
    gpus = []
    for bloco in re.split(r'\n\*{5,}\s*\nAgent \d+\s*\n\*{5,}', texto)[1:]:
        campos = {}
        for linha in bloco.splitlines():
            m = re.match(r'^ {2}(\S[^:]*?):\s+(\S.*?)\s*$', linha)  # só o nível do agente (não o dos ISAs/pools)
            if m and m.group(1) not in campos:
                campos[m.group(1)] = m.group(2)
        if campos.get('Device Type') != 'GPU':
            continue
        try:
            simds = int(campos['SIMDs per CU'])
            g = dict(gfx=campos['Name'], versao_kfd=None, cus=int(campos['Compute Unit']), xcds=None,
                     lds_por_cu_bytes=None, waves_por_simd=int(campos['Max Waves Per CU'].split('(')[0]) // simds,
                     wave=int(campos['Wavefront Size'].split('(')[0]), simds_por_cu=simds)
        except (KeyError, ValueError, ZeroDivisionError) as erro:
            raise ValueError('Agente GPU do rocminfo sem contagens coerentes: %r' % erro) from None
        gpus.append(g)
    if not gpus:
        raise RuntimeError('Nenhum agente GPU na saída do rocminfo')
    if any(g != gpus[0] for g in gpus):
        raise ValueError('GPUs heterogêneas não admitidas')
    return dict(gpus[0], gpus=len(gpus), fonte='rocminfo do runtime (sem KFD sysfs)')


def detectar_rocminfo(env=None):
    """Roda o rocminfo do runtime (MK_ROCMINFO ou o do venv de execução) sob a trava única de GPU e lê o agente GPU.

    @param env: ambiente (padrão os.environ)
    @return: dict de analisar_rocminfo
    @throws RuntimeError: rocminfo ausente, trava não obtida no prazo ou falha do rocminfo
    @llmdoc O rocminfo abre o dispositivo (/dev/dxg no WSL): por isso passa pela trava `flock /tmp/mk395-gpu.lock`
        (a GPU é a da tela e das outras sessões). Sem default silencioso: qualquer falha é erro.
    """
    env = os.environ if env is None else env
    executavel = Path(env.get(ENV_ROCMINFO) or ROCMINFO_RUNTIME)
    if not executavel.is_file():
        raise RuntimeError('rocminfo ausente em %s (defina %s ou %s)' % (executavel, ENV_ROCMINFO, ENV_ALVO))
    amb = dict(env)
    amb['LD_LIBRARY_PATH'] = ':'.join(x for x in (str(executavel.parent.parent/'lib'), env.get('LD_LIBRARY_PATH'))
                                      if x)
    try:
        r = subprocess.run(['flock', '-w', '120', TRAVA_GPU_WSL, str(executavel)], capture_output=True, text=True,
                           env=amb, timeout=180)
    except subprocess.TimeoutExpired:
        raise RuntimeError('rocminfo sem resposta em 180 s') from None
    if r.returncode:
        raise RuntimeError('rocminfo falhou rc=%d (trava %s ou runtime): %s'
                           % (r.returncode, TRAVA_GPU_WSL, (r.stderr or r.stdout)[-500:]))
    return analisar_rocminfo(r.stdout)


def resolver_alvo(nome=None, *, env=None, topologia=TOPOLOGIA_KFD, rocminfo=None):
    """Parâmetro > MK_ALVO_GPU > KFD (sysfs) > rocminfo (sem KFD, WSL). CUs/XCD vêm do hardware observado.

    @param nome: alvo explícito
    @param env: ambiente (padrão os.environ)
    @param topologia: pasta da topologia KFD
    @param rocminfo: texto do rocminfo já obtido (teste); None = rodar detectar_rocminfo quando não há KFD
    @return: AlvoGpu
    @throws ValueError|RuntimeError: alvo fora da tabela, hardware divergente da tabela ou nenhuma fonte de topologia
    @llmdoc Sem a topologia KFD (WSL: GPU por /dev/dxg), o rocminfo do runtime decide; não há alvo padrão.
    """
    env = os.environ if env is None else env
    escolhido = nome or env.get(ENV_ALVO) or None
    if escolhido is not None:
        return alvo(escolhido)
    if Path(topologia).is_dir():
        kfd = detectar_kfd(topologia)
    else:
        kfd = analisar_rocminfo(rocminfo) if rocminfo is not None else detectar_rocminfo(env)
    return _conferir_kfd(alvo(kfd['gfx']), kfd)


def conferir_torch(torch, alvo_gpu, *, dispositivo=0):
    """Contexto Torch já admitido pelo owner do SDK: arquitetura e CUs iguais ao alvo resolvido."""
    props = torch.cuda.get_device_properties(dispositivo)
    arch = props.gcnArchName.split(':')[0]
    if arch != alvo_gpu.gfx or props.multi_processor_count != alvo_gpu.multiprocessadores:
        raise ValueError('Torch observa %s/%d multiprocessadores; alvo resolvido %s/%d (%d CUs)'
                         % (arch, props.multi_processor_count, alvo_gpu.gfx, alvo_gpu.multiprocessadores,
                            alvo_gpu.cus))
    return dict(alvo=arch, multiprocessadores=props.multi_processor_count, dispositivo=dispositivo)


def backend(nome=None, *, alvo_gpu=None, env=None):
    """Backend ATOM: nome explícito > MK_BACKEND_ATOM > tabela por alvo. Alvo e backend têm de casar."""
    env = os.environ if env is None else env
    escolhido = nome or env.get(ENV_BACKEND) or None
    if escolhido is None:
        if alvo_gpu is None:
            alvo_gpu = resolver_alvo(env=env)
        if alvo_gpu.gfx not in BACKEND_POR_ALVO:
            raise ValueError('Alvo %s sem backend ATOM (o ATOM/aiter não é deste alvo; host próprio na F6 do '
                             'PORTE-395)' % alvo_gpu.gfx)
        escolhido = BACKEND_POR_ALVO[alvo_gpu.gfx]
    if escolhido not in BACKENDS:
        raise ValueError('Backend ATOM não admitido: %r' % escolhido)
    b = BACKENDS[escolhido]
    if alvo_gpu is not None and b.alvo != alvo_gpu.gfx:
        raise ValueError('Backend %s é do %s, alvo resolvido %s' % (b.nome, b.alvo, alvo_gpu.gfx))
    return b


def tem_backend_atom(env=None):
    """O processo tem backend ATOM: MK_BACKEND_ATOM definido ou alvo resolvido em BACKEND_POR_ALVO.

    @param env: ambiente (padrão os.environ)
    @return: bool
    @throws ValueError|RuntimeError: alvo não resolvido (as mesmas falhas de resolver_alvo)
    @llmdoc PORTE-395: o gfx1151 não tem ATOM (host próprio da F6); os módulos que importam o checkout do ATOM só
        o carregam quando isto é True e recusam o uso, com erro explícito, quando é False.
    """
    env = os.environ if env is None else env
    return bool(env.get(ENV_BACKEND)) or resolver_alvo(env=env).gfx in BACKEND_POR_ALVO


def por_backend(tabela, *, backend_atom=None, env=None):
    """Valor pinado do backend ATOM ativo (ex. SHA-256 das fontes upstream que um owner encaixa).

    `tabela` = {checkout do backend: valor}. Cada checkout tem os próprios pins conferidos contra os seus arquivos
    reais; checkout ausente da tabela é recusado (sem herdar o pin de outro checkout). Backends sobre o mesmo
    checkout (`chave_pins`) compartilham a entrada.
    """
    b = backend(env=env) if backend_atom is None else backend_atom
    if not isinstance(tabela, dict) or set(tabela) - set(BACKENDS):
        raise ValueError('Tabela por backend com chave fora de BACKENDS')
    if b.chave_pins not in tabela:
        raise ValueError('Owner sem pins para o backend ATOM %s (admitidos: %s)' % (b.nome, ', '.join(sorted(tabela))))
    return tabela[b.chave_pins]


def backend_por_raiz(raiz, *, alvo_gpu=None, env=None):
    """Backend pela raiz física (consumidores que recebem o path de um manifesto).

    Raiz com mais de um backend (rocm101 do gfx950 e do gfx942): decide o alvo (parâmetro > MK_ALVO_GPU > KFD).
    """
    r = Path(raiz).resolve()
    candidatos = [b for b in BACKENDS.values() if b.raiz.resolve() == r]
    if not candidatos:
        raise ValueError('Raiz de backend fora da tabela: '+str(raiz))
    if len(candidatos) == 1:
        return candidatos[0]
    gfx = (alvo_gpu or resolver_alvo(env=env)).gfx
    escolhidos = [b for b in candidatos if b.alvo == gfx]
    if len(escolhidos) != 1:
        raise ValueError('Raiz %s sem backend único para o alvo %s' % (raiz, gfx))
    return escolhidos[0]


def header_cpp(nome):
    """Header native/<alvo>/alvo_gpu.h: constantes do alvo, derivadas desta tabela (D-MI300-29).

    @param nome: 'gfx942' | 'gfx950' | 'gfx1151'
    @return: str do header
    @throws ValueError: alvo fora da tabela
    @llmdoc Cada alvo tem o próprio fonte (native/gfx942, native/gfx950) e só compila para ele: o header não tem
        famílias nem #if de alvo, só as constantes que o fonte usa, iguais no device e no host.
    """
    a = alvo(nome)
    linhas = ['// Gerado por runtime/alvo_gpu.py (python -m runtime.alvo_gpu --alvo %s --header %s/alvo_gpu.h); '
              'não editar à mão.' % (nome, NATIVE_POR_ALVO[nome]),
              '// Constantes do %s (%s, %s) da tabela única de alvo; o fonte deste diretório só compila para ele.'
              % (nome, a.produto, a.familia),
              '#pragma once',
              '#define MK_ALVO_GRID_BASE %d' % a.grid_padrao,
              '#define MK_ALVO_GRID_ALT %d' % a.grid_alt,
              '#define MK_ALVO_SEGMENTOS_ANEL %d' % a.segmentos_anel,
              '#define MK_ALVO_WALLCLOCK_KHZ %d' % a.wallclock_khz,
              '#define MK_ALVO_CUS_PRODUTO %d' % a.cus,
              '#define MK_ALVO_LISTA_CADEIA_MAXIMA %du' % a.lista_cadeia_maxima, '']
    return '\n'.join(linhas)


def main(argv=None):
    """CLI: resumo do alvo e do backend resolvidos; com --alvo e --header grava o header de constantes do alvo."""
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument('--alvo', default=None,
                   help='Forçar alvo (gfx942|gfx950|gfx1151); omitido = MK_ALVO_GPU, KFD ou rocminfo (sem KFD)')
    p.add_argument('--json', action='store_true')
    p.add_argument('--header', type=Path, help='Escrever o header de constantes do --alvo neste caminho')
    a = p.parse_args(argv)
    if a.header:
        if not a.alvo:
            p.error('--header exige --alvo (um header por alvo)')
        a.header.write_text(header_cpp(a.alvo), encoding='utf8')
    resolvido = resolver_alvo(a.alvo)
    # Alvo sem backend ATOM (gfx1151): o resumo mostra None em vez de inventar um backend.
    b = backend(alvo_gpu=resolvido).resumo() if resolvido.gfx in BACKEND_POR_ALVO else None
    forcado = a.alvo or os.environ.get(ENV_ALVO)
    saida = dict(alvo=resolvido.resumo(), backend=b,
                 kfd=None if forcado or not TOPOLOGIA_KFD.is_dir() else detectar_kfd())
    print(json.dumps(saida, ensure_ascii=False, indent=2 if a.json else None))


if __name__ == '__main__':
    sys.exit(main())
