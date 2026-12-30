"""Leitura dos pesos e da tabela Engram no Linux, compilada e rodada na CPU.

Responsabilidades:
- compilar com o g++ o `ShardSemCache` (carregador_pesos.h) e o paginas_posix.h, sem ROCm nem GPU;
- provar que a leitura com O_DIRECT, e a volta ao cache quando ela é recusada, devolvem os bytes do arquivo;
- provar que o pedido de páginas as traz para a memória, também com o `process_madvise` recusado.

@package tests.test_leitura_linux
@llmdoc O cabeçalho do HIP é trocado por um falso, numa pasta temporária, só com o que carregador_pesos.h chama.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[1]

HIP_FALSO = r"""
#pragma once
#include <cstddef>
#include <cstdlib>
#include <cstring>
enum hipError_t { hipSuccess=0, hipErrorFalso=1 };
enum hipMemcpyKind { hipMemcpyHostToDevice=1 };
inline hipError_t hipSetDevice(int) { return hipSuccess; }
inline hipError_t hipHostMalloc(void** p,size_t n,unsigned=0) { *p=std::malloc(n);return *p?hipSuccess:hipErrorFalso; }
inline hipError_t hipHostFree(void* p) { std::free(p);return hipSuccess; }
inline hipError_t hipMemcpy(void* d,const void* o,size_t n,hipMemcpyKind) { std::memcpy(d,o,n);return hipSuccess; }
inline const char* hipGetErrorString(hipError_t) { return "falso"; }
"""

PROGRAMA = r"""
#include "host_win/carregador_pesos.h"
#include "native/gfx1151/engram/paginas_posix.h"
#include <cstdio>
#include <vector>
using namespace megakernel;
#define EXIGIR(c) do { if(!(c)) { std::fprintf(stderr,"linha %d: %s (errno %d)\n",__LINE__,#c,errno); return 1; } } while(0)

static size_t residentes(void* base,size_t bytes) {
    std::vector<unsigned char> v((bytes+4095)/4096);
    if(mincore(base,bytes,v.data())) return size_t(-1);
    size_t n=0;for(auto x:v) n+=x&1;return n;
}

int main(int argc,char** argv) {
    EXIGIR(argc==2);
    const int fd=open(argv[1],O_RDONLY);EXIGIR(fd>=0);
    struct stat st{};EXIGIR(!fstat(fd,&st));
    const uint64_t tam=uint64_t(st.st_size),alinhado=(tam+4095)/4096*4096;
    std::vector<uint8_t> certo(tam);
    for(uint64_t f=0;f<tam;) { const auto r=pread(fd,certo.data()+f,tam-f,off_t(f));EXIGIR(r>0);f+=uint64_t(r); }

    host_win::BufferAlinhado b;uint64_t pedidos=0;
    {   // arquivo inteiro, com o fim fora do alinhamento, e um trecho do meio
        host_win::ShardSemCache s(argv[1]);
        uint8_t* d=b.garantir(alinhado);
        EXIGIR(s.ler(0,alinhado,d,pedidos,1u<<20)==tam && !std::memcmp(d,certo.data(),tam));
        EXIGIR(s.ler(8192,65536,d,pedidos)==65536 && !std::memcmp(d,certo.data()+8192,65536));
        std::printf("cache=%d\n",int(s.usou_cache()));
    }
    {   // deslocamento fora do alinhamento: o O_DIRECT recusa, e a leitura segue pelo cache
        host_win::ShardSemCache s(argv[1]);
        uint8_t* d=b.garantir(alinhado);
        EXIGIR(s.ler(100,8192,d,pedidos)==8192 && !std::memcmp(d,certo.data()+100,8192));
        EXIGIR(s.ler(0,alinhado,d,pedidos)==tam && !std::memcmp(d,certo.data(),tam));
    }

    const int antes=getpriority(PRIO_PROCESS,0);
    int na_thread=0;bool baixou=false;
    std::thread([&] { baixou=engram::baixar_prioridade_leitora();na_thread=getpriority(PRIO_PROCESS,id_t(syscall(SYS_gettid))); }).join();
    EXIGIR(baixou && na_thread==std::min(19,antes+engram::NICE_LEITORAS) && getpriority(PRIO_PROCESS,0)==antes);

    void* m=mmap(nullptr,tam,PROT_READ,MAP_SHARED,fd,0);EXIGIR(m!=MAP_FAILED);
    EXIGIR(engram::avisar_acesso_aleatorio(m,tam));
    for(int volta=0;volta<2;++volta) {
        if(volta) engram::lote_de_paginas_aceito()=false;
        EXIGIR(!posix_fadvise(fd,0,0,POSIX_FADV_DONTNEED));
        const size_t frias=residentes(m,tam);
        std::vector<struct iovec> faixas;  // 1.500 faixas: mais que um lote de 1.024
        for(size_t i=0;i<1500;++i) faixas.push_back({static_cast<uint8_t*>(m)+i*2*4096,4096});
        engram::pedir_paginas(faixas);
        size_t prontas=0;
        for(int t=0;t<500 && prontas<1500;++t) {
            prontas=0;for(const auto& f:faixas) prontas+=residentes(f.iov_base,f.iov_len);
            if(prontas<1500) usleep(10000);
        }
        EXIGIR(prontas==1500);
        std::printf("volta=%d frias=%zu total=%zu lote=%d\n",volta,frias,residentes(m,tam),int(engram::lote_de_paginas_aceito()));
    }
    EXIGIR(!std::memcmp(m,certo.data(),tam));
    return 0;
}
"""


@unittest.skipUnless(sys.platform.startswith("linux") and shutil.which("g++"), "precisa de Linux com g++")
class TestesLeituraLinux(unittest.TestCase):
    """Compila uma vez e roda sobre um arquivo sintético."""

    def test_leitura_e_pedido_de_paginas(self):
        """Mesmos bytes com O_DIRECT, pelo cache e pela vista mapeada; prioridade só da thread leitora."""
        with tempfile.TemporaryDirectory(dir=RAIZ / "tests") as pasta_texto:
            pasta = Path(pasta_texto)
            (pasta / "hip").mkdir()
            (pasta / "hip" / "hip_runtime_api.h").write_text(HIP_FALSO, encoding="utf-8")
            (pasta / "prova.cpp").write_text(PROGRAMA, encoding="utf-8")
            compilacao = subprocess.run(
                ["g++", "-std=c++20", "-O1", "-Wall", "-pthread", f"-I{pasta}", f"-I{RAIZ / 'kernels'}",
                 str(pasta / "prova.cpp"), "-o", str(pasta / "prova")], capture_output=True, text=True, check=False)
            self.assertEqual(compilacao.returncode, 0, compilacao.stderr[-4000:])
            dados = pasta / "shard.bin"
            bloco = bytes((i * 131 + (i >> 8) * 17) & 0xFF for i in range(1 << 16))
            with open(dados, "wb") as arquivo:
                for i in range(256):
                    arquivo.write(i.to_bytes(4, "little") + bloco[4:])
                arquivo.write(b"fim fora do alinhamento")
                arquivo.flush()
                os.fsync(arquivo.fileno())
            prova = subprocess.run([str(pasta / "prova"), str(dados)], capture_output=True, text=True, check=False)
            self.assertEqual(prova.returncode, 0, prova.stdout + prova.stderr)
            print(prova.stdout)


if __name__ == "__main__":
    unittest.main()
