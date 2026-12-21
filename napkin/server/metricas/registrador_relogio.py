"""
Registrador de relógio, potência, temperatura e uso da GPU do 395 (gfx1151, Windows nativo) para a fase lenta do decode.

Amostra em laço (padrão 20 ms), só com a biblioteca padrão do Python (ctypes), três fontes independentes:
- ADLX (amdadlx64.dll, System32): IADLXPerformanceMonitoringServices::GetCurrentGPUMetrics — relógio da GPU, relógio
  da VRAM (no APU, o da memória compartilhada), uso, temperaturas, potência da GPU e total, tensão e o carimbo do
  próprio ADLX (ms), que mostra de quanto em quanto tempo o driver renova o valor;
- ADL legado (atiadlxx.dll, System32): ADL2_New_QueryPMLogData_Get — os 256 sensores PMLog crus (GFXCLK, MEMCLK,
  FCLK, SOCCLK, atividade GFX/MEM, potências, estado de estrangulamento etc.), gravados por índice para que nenhum
  rótulo errado esconda uma mudança;
- PDH (pdh.dll): contador "\\Energy Meter(*)\\Power" (o mesmo da classe WMI Win32_PerfFormattedData_PowerMeterCounter_
  EnergyMeter já lida em 06/11), a cada N amostras.

Cada linha do CSV leva `qpc_ns` (QueryPerformanceCounter convertido em ns, o mesmo relógio dos campos *_HOST_ns do
stderr-HOST.bin) e `unix_ns` (para casar com eventos.jsonl), mais o custo da própria amostra em µs.

Responsabilidades:
- inicializar as fontes pedidas; fonte que falha é registrada no cabeçalho (`# fonte ... erro=...`) e fica de fora,
  sem valor inventado; se nenhuma fonte de relógio (ADLX ou ADL) subir, sai com código 2;
- gravar o cabeçalho (`#` metadados + linha de colunas) e só então criar o arquivo de prontidão;
- amostrar até existir o arquivo de parada ou estourar a duração máxima; liberar todo objeto ADLX a cada amostra e
  terminar ADLX/ADL no fim.

Uso (Windows, sem instalar nada):
  python.exe -I -B registrador_relogio.py --saida C:\\...\\relogio.csv --parar C:\\...\\relogio.parar
      [--pronto C:\\...\\relogio.pronto] [--intervalo-ms 20] [--duracao-max-s 2400] [--pdh-cada 5]
      [--fontes adlx,adl,pdh]
  Em Linux só serve para importar as tabelas (prova das posições de vtable em conferir_registrador.py).

@package megakernel.frentes.fase_lenta_decode_r2
@llmdoc Leitura de sensores apenas: não altera relógio, potência, perfil nem qualquer configuração do driver
  (SetSamplingInterval do ADLX vale só para o histórico desta instância e não é chamado). As posições de vtable
  vêm dos cabeçalhos C públicos do SDK ADLX (cópia em sdk/) e são conferidas por conferir_registrador.py.
"""
import argparse
import ctypes
import os
import sys
import time

# Posições na vtable C de cada interface ADLX (cabeçalhos em sdk/; conferidas por conferir_registrador.py).
VTBL_ADLX = {
    'IADLXSystemVtbl': {'GetGPUs': 1, 'GetPerformanceMonitoringServices': 9, 'TotalSystemRAM': 10},
    'IADLXGPUListVtbl': {'Release': 1, 'Size': 3, 'At_GPUList': 11},
    'IADLXGPUVtbl': {'Release': 1, 'Name': 7, 'UniqueId': 18},
    'IADLXPerformanceMonitoringServicesVtbl': {'Release': 1, 'GetSamplingIntervalRange': 3,
                                               'GetCurrentGPUMetrics': 18},
    'IADLXGPUMetricsVtbl': {'Release': 1, 'TimeStamp': 3, 'GPUUsage': 4, 'GPUClockSpeed': 5,
                            'GPUVRAMClockSpeed': 6, 'GPUTemperature': 7, 'GPUHotspotTemperature': 8,
                            'GPUPower': 9, 'GPUTotalBoardPower': 10, 'GPUVoltage': 13},
}

# Métricas ADLX gravadas: (coluna, método, tipo ctypes).
METRICAS_ADLX = [
    ('adlx_ts_ms', 'TimeStamp', ctypes.c_int64),
    ('adlx_uso_pct', 'GPUUsage', ctypes.c_double),
    ('adlx_gpu_mhz', 'GPUClockSpeed', ctypes.c_int),
    ('adlx_vram_mhz', 'GPUVRAMClockSpeed', ctypes.c_int),
    ('adlx_temp_c', 'GPUTemperature', ctypes.c_double),
    ('adlx_hotspot_c', 'GPUHotspotTemperature', ctypes.c_double),
    ('adlx_potencia_w', 'GPUPower', ctypes.c_double),
    ('adlx_potencia_total_w', 'GPUTotalBoardPower', ctypes.c_double),
    ('adlx_tensao_mv', 'GPUVoltage', ctypes.c_int),
]

# Nomes dos sensores PMLog do ADL (adl_defines.h, ADL_PMLOG_SENSORS) usados como rótulo de coluna; os demais
# índices suportados entram como adl_s<índice>.
SENSORES_ADL = {
    1: 'gfxclk_mhz', 2: 'memclk_mhz', 3: 'socclk_mhz', 8: 'temp_borda_c', 17: 'soc_potencia', 19: 'atividade_gfx_pct',
    20: 'atividade_mem_pct', 21: 'gfx_tensao_mv', 23: 'asic_potencia_w', 27: 'temp_hotspot_c', 28: 'temp_gfx_c',
    29: 'temp_soc_c', 30: 'gfx_potencia', 33: 'cpu_potencia', 34: 'cpuclk_mhz', 35: 'estrangulamento',
    44: 'fclk_mhz', 46: 'apu_potencia', 47: 'limite_total', 48: 'limite_apu', 55: 'estrangulamento_potencia_pct',
    56: 'estrangulamento_tdc_pct', 73: 'placa_potencia',
}
ADL_MAX_SENSORES = 256
ADLX_OK = (0, 1, 2)  # ADLX_OK, ADLX_ALREADY_ENABLED, ADLX_ALREADY_INITIALIZED (ADLX_SUCCEEDED)


class ADLSensor(ctypes.Structure):
    """
    ADLSingleSensorData do adl_structures.h.

    @llmdoc Par (suportado, valor) de um sensor PMLog.
    """
    _fields_ = [('suportado', ctypes.c_int), ('valor', ctypes.c_int)]


class ADLSaidaPMLog(ctypes.Structure):
    """
    ADLPMLogDataOutput do adl_structures.h.

    @llmdoc `tamanho` é preenchido pelo chamador com sizeof antes da consulta.
    """
    _fields_ = [('tamanho', ctypes.c_int), ('sensores', ADLSensor * ADL_MAX_SENSORES)]


class ADLXFaixaInt(ctypes.Structure):
    """
    ADLX_IntRange do ADLXStructures.h.

    @llmdoc Faixa do intervalo de amostragem do histórico do ADLX (só lida, para o cabeçalho).
    """
    _fields_ = [('minimo', ctypes.c_int), ('maximo', ctypes.c_int), ('passo', ctypes.c_int)]


def metodo(objeto, interface, nome, restype, *argtypes):
    """
    Monta a chamada de um método da vtable C de um objeto ADLX.

    @param objeto ponteiro (int) para a struct da interface, cujo primeiro campo é o ponteiro da vtable
    @param interface nome da vtable em VTBL_ADLX
    @param nome nome do método
    @param restype tipo ctypes de retorno
    @param argtypes tipos ctypes dos argumentos depois de pThis
    @return função Python que recebe os argumentos depois de pThis
    @llmdoc Em x64 o ADLX_STD_CALL e o cdecl são a mesma convenção; CFUNCTYPE serve aos dois.
    """
    indice = VTBL_ADLX[interface][nome]
    vtbl = ctypes.cast(objeto, ctypes.POINTER(ctypes.c_void_p))[0]
    ponteiro = ctypes.cast(vtbl, ctypes.POINTER(ctypes.c_void_p))[indice]
    prototipo = ctypes.CFUNCTYPE(restype, ctypes.c_void_p, *argtypes)
    funcao = prototipo(ponteiro)
    return lambda *args: funcao(objeto, *args)


class FonteADLX:
    """
    Métricas correntes da GPU pelo ADLX.

    @llmdoc Escolhe a GPU AMD de índice 0 (a única do 395); grava o nome dela no cabeçalho.
    """

    def __init__(self):
        """
        Inicializa o ADLX, pega a primeira GPU e o serviço de monitoramento.

        @throws OSError DLL ausente; RuntimeError chamada ADLX sem sucesso
        @llmdoc Tenta ADLXInitialize com a versão do próprio DLL e, se recusar, ADLXInitializeWithIncompatibleDriver.
        """
        self.dll = ctypes.CDLL('amdadlx64.dll')
        versao = ctypes.c_uint64(0)
        self._exigir(self.dll.ADLXQueryFullVersion(ctypes.byref(versao)), 'ADLXQueryFullVersion')
        self.versao = versao.value
        self.sistema = ctypes.c_void_p()
        self.dll.ADLXInitialize.argtypes = [ctypes.c_uint64, ctypes.POINTER(ctypes.c_void_p)]
        resultado = self.dll.ADLXInitialize(self.versao, ctypes.byref(self.sistema))
        self.modo = 'ADLXInitialize'
        if resultado not in ADLX_OK:
            self.dll.ADLXInitializeWithIncompatibleDriver.argtypes = [ctypes.c_uint64, ctypes.POINTER(ctypes.c_void_p)]
            self._exigir(self.dll.ADLXInitializeWithIncompatibleDriver(self.versao, ctypes.byref(self.sistema)),
                         f'ADLXInitialize={resultado} e ADLXInitializeWithIncompatibleDriver')
            self.modo = 'ADLXInitializeWithIncompatibleDriver'
        lista = ctypes.c_void_p()
        self._exigir(metodo(self.sistema.value, 'IADLXSystemVtbl', 'GetGPUs', ctypes.c_int,
                            ctypes.POINTER(ctypes.c_void_p))(ctypes.byref(lista)), 'GetGPUs')
        tamanho = metodo(lista.value, 'IADLXGPUListVtbl', 'Size', ctypes.c_uint)()
        if tamanho < 1:
            raise RuntimeError('ADLX without a GPU')
        self.gpu = ctypes.c_void_p()
        self._exigir(metodo(lista.value, 'IADLXGPUListVtbl', 'At_GPUList', ctypes.c_int, ctypes.c_uint,
                            ctypes.POINTER(ctypes.c_void_p))(0, ctypes.byref(self.gpu)), 'At_GPUList')
        metodo(lista.value, 'IADLXGPUListVtbl', 'Release', ctypes.c_long)()
        nome = ctypes.c_char_p()
        metodo(self.gpu.value, 'IADLXGPUVtbl', 'Name', ctypes.c_int, ctypes.POINTER(ctypes.c_char_p))(ctypes.byref(nome))
        self.nome_gpu = (nome.value or b'?').decode('utf-8', 'replace')
        self.monitor = ctypes.c_void_p()
        self._exigir(metodo(self.sistema.value, 'IADLXSystemVtbl', 'GetPerformanceMonitoringServices', ctypes.c_int,
                            ctypes.POINTER(ctypes.c_void_p))(ctypes.byref(self.monitor)),
                     'GetPerformanceMonitoringServices')
        faixa = ADLXFaixaInt()
        metodo(self.monitor.value, 'IADLXPerformanceMonitoringServicesVtbl', 'GetSamplingIntervalRange', ctypes.c_int,
               ctypes.POINTER(ADLXFaixaInt))(ctypes.byref(faixa))
        self.faixa = (faixa.minimo, faixa.maximo, faixa.passo)
        self.obter_metricas = metodo(self.monitor.value, 'IADLXPerformanceMonitoringServicesVtbl',
                                     'GetCurrentGPUMetrics', ctypes.c_int, ctypes.c_void_p,
                                     ctypes.POINTER(ctypes.c_void_p))

    @staticmethod
    def _exigir(resultado, chamada):
        """
        Falha explícita quando a chamada ADLX não teve sucesso.

        @param resultado código ADLX_RESULT
        @param chamada nome para a mensagem
        @return None
        @throws RuntimeError código fora de ADLX_SUCCEEDED
        @llmdoc Auxiliar.
        """
        if resultado not in ADLX_OK:
            raise RuntimeError(f'{chamada} devolveu {resultado}')

    def colunas(self):
        """
        Colunas desta fonte no CSV.

        @return lista de nomes
        @llmdoc Mesma ordem de amostrar().
        """
        return [c for c, _, _ in METRICAS_ADLX] + ['adlx_rc']

    def amostrar(self):
        """
        Lê as métricas correntes e libera o objeto.

        @return lista de str (vazio quando a métrica não é suportada)
        @llmdoc Métrica com código diferente de ADLX_OK fica vazia (sem zero inventado); adlx_rc guarda o código da
          GetCurrentGPUMetrics.
        """
        objeto = ctypes.c_void_p()
        rc = self.obter_metricas(self.gpu.value, ctypes.byref(objeto))
        if rc not in ADLX_OK or not objeto.value:
            return [''] * len(METRICAS_ADLX) + [str(rc)]
        valores = []
        for _, nome, tipo in METRICAS_ADLX:
            valor = tipo(0)
            rc_m = metodo(objeto.value, 'IADLXGPUMetricsVtbl', nome, ctypes.c_int, ctypes.POINTER(tipo))(ctypes.byref(valor))
            valores.append(repr(valor.value) if rc_m in ADLX_OK else '')
        metodo(objeto.value, 'IADLXGPUMetricsVtbl', 'Release', ctypes.c_long)()
        return valores + [str(rc)]

    def encerrar(self):
        """
        Libera o serviço, a GPU e termina o ADLX.

        @return None
        @llmdoc Chamado uma vez no fim.
        """
        metodo(self.monitor.value, 'IADLXPerformanceMonitoringServicesVtbl', 'Release', ctypes.c_long)()
        metodo(self.gpu.value, 'IADLXGPUVtbl', 'Release', ctypes.c_long)()
        self.dll.ADLXTerminate()


class FonteADL:
    """
    Sensores PMLog crus pelo ADL legado.

    @llmdoc Varre os adaptadores ativos e fica com o primeiro cuja consulta PMLog dá GFXCLK suportado.
    """

    def __init__(self):
        """
        Cria o contexto ADL2 e acha o adaptador com PMLog.

        @throws OSError DLL ausente; RuntimeError nenhuma consulta PMLog com sucesso
        @llmdoc A memória pedida pelo ADL vem do malloc do msvcrt (o ADL não devolve; poucas chamadas na subida).
        """
        self.dll = ctypes.CDLL('atiadlxx.dll')
        malloc = ctypes.CDLL('msvcrt').malloc
        malloc.restype = ctypes.c_void_p
        malloc.argtypes = [ctypes.c_size_t]
        self._alocador = ctypes.WINFUNCTYPE(ctypes.c_void_p, ctypes.c_int)(lambda tamanho: malloc(tamanho))
        self.contexto = ctypes.c_void_p()
        rc = self.dll.ADL2_Main_Control_Create(self._alocador, 1, ctypes.byref(self.contexto))
        if rc != 0:
            raise RuntimeError(f'ADL2_Main_Control_Create devolveu {rc}')
        quantos = ctypes.c_int(0)
        self.dll.ADL2_Adapter_NumberOfAdapters_Get(self.contexto, ctypes.byref(quantos))
        self.saida = ADLSaidaPMLog()
        self.adaptador = None
        tentativas = []
        for indice in range(quantos.value):
            ativo = ctypes.c_int(0)
            self.dll.ADL2_Adapter_Active_Get(self.contexto, indice, ctypes.byref(ativo))
            self.saida.tamanho = ctypes.sizeof(self.saida)
            rc = self.dll.ADL2_New_QueryPMLogData_Get(self.contexto, indice, ctypes.byref(self.saida))
            tentativas.append(f'{indice}:ativo={ativo.value}:rc={rc}')
            if rc == 0 and self.saida.sensores[1].suportado:
                self.adaptador = indice
                break
        self.tentativas = ' '.join(tentativas)
        if self.adaptador is None:
            raise RuntimeError(f'no adapter with PMLog ({quantos.value} adapters; {self.tentativas})')
        self.indices = [i for i in range(ADL_MAX_SENSORES) if self.saida.sensores[i].suportado]
        self.consultar = self.dll.ADL2_New_QueryPMLogData_Get

    def colunas(self):
        """
        Colunas desta fonte no CSV (só os sensores suportados na subida).

        @return lista de nomes
        @llmdoc Rótulo do adl_defines.h quando conhecido, senão adl_s<índice>; o índice vai junto no nome.
        """
        return [f'adl_{i}_{SENSORES_ADL.get(i, "s")}' for i in self.indices] + ['adl_rc']

    def amostrar(self):
        """
        Lê os sensores PMLog.

        @return lista de str
        @llmdoc Sensor que deixa de ser suportado numa amostra fica vazio.
        """
        self.saida.tamanho = ctypes.sizeof(self.saida)
        rc = self.consultar(self.contexto, self.adaptador, ctypes.byref(self.saida))
        if rc != 0:
            return [''] * len(self.indices) + [str(rc)]
        s = self.saida.sensores
        return [str(s[i].valor) if s[i].suportado else '' for i in self.indices] + ['0']

    def encerrar(self):
        """
        Destrói o contexto ADL2.

        @return None
        @llmdoc Chamado uma vez no fim.
        """
        self.dll.ADL2_Main_Control_Destroy(self.contexto)


class FontePDH:
    """
    Potência por domínio do contador "Energy Meter" pelo PDH.

    @llmdoc Instâncias expandidas uma vez na subida (\\Energy Meter(*)\\Power); valor formatado em double.
    """

    CAMINHO = '\\Energy Meter(*)\\Power'

    def __init__(self):
        """
        Abre a consulta PDH e adiciona um contador por instância do Energy Meter.

        @throws RuntimeError PDH sem a família de contadores
        @llmdoc Usa PdhAddEnglishCounterW para não depender do idioma do Windows.
        """
        self.pdh = ctypes.WinDLL('pdh.dll')
        self.consulta = ctypes.c_void_p()
        rc = self.pdh.PdhOpenQueryW(None, None, ctypes.byref(self.consulta))
        if rc != 0:
            raise RuntimeError(f'PdhOpenQueryW 0x{rc & 0xffffffff:08x}')
        tamanho = ctypes.c_uint32(0)
        self.pdh.PdhExpandWildCardPathW(None, self.CAMINHO, None, ctypes.byref(tamanho), 0)
        if tamanho.value == 0:
            raise RuntimeError('Energy Meter without instances in PDH')
        area = ctypes.create_unicode_buffer(tamanho.value)
        rc = self.pdh.PdhExpandWildCardPathW(None, self.CAMINHO, area, ctypes.byref(tamanho), 0)
        if rc != 0:
            raise RuntimeError(f'PdhExpandWildCardPathW 0x{rc & 0xffffffff:08x}')
        caminhos = [c for c in ctypes.wstring_at(ctypes.addressof(area), tamanho.value).split('\x00') if c]
        self.contadores = []
        self.nomes = []
        for caminho in caminhos:
            contador = ctypes.c_void_p()
            if self.pdh.PdhAddEnglishCounterW(self.consulta, caminho, None, ctypes.byref(contador)) == 0:
                self.contadores.append(contador)
                instancia = caminho[caminho.find('(') + 1:caminho.rfind(')')]
                self.nomes.append('pdh_' + ''.join(ch if ch.isalnum() else '_' for ch in instancia) + '_mW')
        if not self.contadores:
            raise RuntimeError('no Energy Meter counter accepted')
        self.pdh.PdhCollectQueryData(self.consulta)

    def colunas(self):
        """
        Colunas desta fonte no CSV.

        @return lista de nomes
        @llmdoc Uma por instância do Energy Meter.
        """
        return self.nomes

    def amostrar(self):
        """
        Coleta e formata os contadores.

        @return lista de str
        @llmdoc PDH_FMT_DOUBLE (0x200); contador com status diferente de 0 fica vazio.
        """
        class Valor(ctypes.Structure):
            _fields_ = [('status', ctypes.c_uint32), ('_pad', ctypes.c_uint32), ('valor', ctypes.c_double)]
        self.pdh.PdhCollectQueryData(self.consulta)
        valores = []
        for contador in self.contadores:
            v = Valor()
            rc = self.pdh.PdhGetFormattedCounterValue(contador, 0x200, None, ctypes.byref(v))
            valores.append(repr(v.valor) if rc == 0 and v.status == 0 else '')
        return valores

    def encerrar(self):
        """
        Fecha a consulta PDH.

        @return None
        @llmdoc Chamado uma vez no fim.
        """
        self.pdh.PdhCloseQuery(self.consulta)


def principal():
    """
    Sobe as fontes, grava o cabeçalho, amostra até a parada e encerra.

    @return código de saída (0 ok; 2 sem fonte de relógio)
    @llmdoc Espera ancorada no QPC (próximo instante = início + k × intervalo) para não acumular atraso; amostra
      atrasada mais de um intervalo pula os instantes perdidos e conta em `atrasos`.
    """
    argumentos = argparse.ArgumentParser()
    argumentos.add_argument('--saida', required=True)
    argumentos.add_argument('--parar', required=True)
    argumentos.add_argument('--pronto', default='')
    argumentos.add_argument('--intervalo-ms', type=float, default=20.0)
    argumentos.add_argument('--duracao-max-s', type=float, default=2400.0)
    argumentos.add_argument('--pdh-cada', type=int, default=5)
    argumentos.add_argument('--fontes', default='adlx,adl,pdh')
    a = argumentos.parse_args()
    if os.path.exists(a.saida):
        print(f'{a.saida} already exists: not overwriting', file=sys.stderr)
        return 1
    kernel32 = ctypes.WinDLL('kernel32')
    frequencia = ctypes.c_int64(0)
    kernel32.QueryPerformanceFrequency(ctypes.byref(frequencia))
    contador = ctypes.c_int64(0)

    def qpc_ns():
        kernel32.QueryPerformanceCounter(ctypes.byref(contador))
        return contador.value * 1_000_000_000 // frequencia.value

    winmm = ctypes.WinDLL('winmm')
    winmm.timeBeginPeriod(1)
    pedidas = [f.strip() for f in a.fontes.split(',') if f.strip()]
    classes = {'adlx': FonteADLX, 'adl': FonteADL, 'pdh': FontePDH}
    fontes, metadados = [], []
    for nome in pedidas:
        try:
            fonte = classes[nome]()
            fontes.append((nome, fonte))
            extra = ''
            if nome == 'adlx':
                extra = f' gpu="{fonte.nome_gpu}" versao=0x{fonte.versao:016x} modo={fonte.modo} faixa_hist_ms={fonte.faixa}'
            elif nome == 'adl':
                extra = f' adaptador={fonte.adaptador} sensores={fonte.indices} tentativas="{fonte.tentativas}"'
            metadados.append(f'# source {nome} ok{extra}')
        except Exception as erro:  # registrar a falha da fonte e seguir com as demais
            metadados.append(f'# source {nome} error={type(erro).__name__}: {erro}')
    if not any(n in ('adlx', 'adl') for n, _ in fontes):
        with open(a.saida, 'w', encoding='utf-8') as arquivo:
            arquivo.write('\n'.join(metadados) + '\n# no clock source\n')
        print('\n'.join(metadados), file=sys.stderr)
        return 2
    colunas = ['qpc_ns', 'unix_ns', 'custo_us', 'atrasos']
    for nome, fonte in fontes:
        colunas += fonte.colunas()
    arquivo = open(a.saida, 'w', encoding='utf-8', newline='\n')
    arquivo.write(f'# registrador_relogio intervalo_ms={a.intervalo_ms} pdh_cada={a.pdh_cada} '
                  f'qpc_hz={frequencia.value} pid={os.getpid()}\n')
    arquivo.write('\n'.join(metadados) + '\n')
    arquivo.write(','.join(colunas) + '\n')
    arquivo.flush()
    if a.pronto:
        open(a.pronto, 'w').close()
    intervalo_ns = int(a.intervalo_ms * 1e6)
    inicio = qpc_ns()
    limite = inicio + int(a.duracao_max_s * 1e9)
    vazio_pdh = {}
    proximo, atrasos, k, ultimo_flush = inicio, 0, 0, inicio
    try:
        while True:
            antes = qpc_ns()
            unix = time.time_ns()
            linha = []
            for nome, fonte in fontes:
                if nome == 'pdh' and k % a.pdh_cada != 0:
                    linha += vazio_pdh.setdefault(nome, [''] * len(fonte.colunas()))
                else:
                    linha += fonte.amostrar()
            depois = qpc_ns()
            arquivo.write(f'{antes},{unix},{(depois - antes) // 1000},{atrasos},' + ','.join(linha) + '\n')
            k += 1
            if depois - ultimo_flush > 1_000_000_000:
                arquivo.flush()
                ultimo_flush = depois
                if os.path.exists(a.parar):
                    break
            if depois > limite:
                arquivo.write('# maximum duration reached\n')
                break
            proximo += intervalo_ns
            if proximo < depois:
                perdidos = (depois - proximo) // intervalo_ns + 1
                atrasos += perdidos
                proximo += perdidos * intervalo_ns
            espera = (proximo - qpc_ns()) / 1e9
            if espera > 0:
                time.sleep(espera)
    finally:
        arquivo.write(f'# fim amostras={k} atrasos={atrasos}\n')
        arquivo.close()
        for _, fonte in fontes:
            try:
                fonte.encerrar()
            except Exception as erro:  # encerramento não deve esconder o CSV já gravado
                print(f'encerrar: {erro}', file=sys.stderr)
        winmm.timeEndPeriod(1)
    return 0


if __name__ == '__main__':
    sys.exit(principal())
