/**
 * VISAO-PREFILL: torre de visão do serve em lote, sobre o ExecutorTorreVisao da frente V1 (torre_visao_hip.h).
 *
 * Responsabilidades:
 * - carregar o banco da torre do shard próprio na troca (montar_plano_torre_visao e carregar_torre_visao), criar o
 *   executor, comum a todas as vagas, e reservar na abertura da troca, antes do nível quente do Engram, toda a memória
 *   da maior chamada (imagem_linhas_max tokens de imagem): os pixels BF16 e F32 e os buffers de trabalho do executor;
 * - conferir no host, sem alocar, se as imagens declaradas de uma requisição cabem nessa reserva;
 * - na publicação de uma requisição com a fonte `pixels`, subir os pixels BF16 do servidor, expandi-los no dispositivo
 *   para o `pixel_values` F32 que o executor recebe, rodar a torre no fluxo nulo e esperar o dispositivo, com os
 *   vetores escritos no banco da vaga;
 * - registrar no stdout a reserva e no stderr o tempo e a memória da torre por publicação.
 *
 * @package megakernel.host_win
 * @llmdoc O banco da torre é do motor e é relido a cada troca (cerca de 1,1 s), sem
 *   mexer no residente_pesos.exe nem nos bancos de texto. A expansão BF16 → F32 é exata (o valor BF16 nos 16 bits
 *   altos), e o executor arredonda o F32 de volta a BF16 ao par mais próximo antes do patch embed, então a torre recebe
 *   os mesmos bits que o servidor mandou. A reserva cobre duas grades: uma imagem só de 4·imagem_linhas_max patches,
 *   (1, 2, 2·imagem_linhas_max), com o maior lado possível (tabelas de RoPE) e o maior número de patches; e o teto do
 *   preenchimento da atenção de qualquer combinação de imagens do servidor (grade_preenchimento_maximo, com o argumento
 *   de preenchimento_atencao_maximo em multimodal_requisicao.h). Grades fora disso (só
 *   pelo protocolo, imagens menores que as do servidor) que não cabem são recusadas na linha `imagem` (cabe), nunca no
 *   meio do serviço. As publicações vêm uma por vez (as linhas do lote são atendidas em série), então o executor e os
 *   buffers são comuns às vagas sem trava. Sem área F32 no host: os pixels sobem em BF16 e são expandidos no
 *   dispositivo; o F32 do dispositivo continua porque é o contrato de entrada do executor da V1.
 */
#pragma once
#include <hip/hip_runtime.h>
#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <stdexcept>
#include <string>
#include <vector>
#include "modo_serve.h"
#include "multimodal_requisicao.h"
#include "torre_visao_hip.h"

namespace megakernel::host_win {

/**
 * Expande pixels BF16 em F32 (o valor BF16 nos 16 bits altos), em laço de passo da grade.
 * @param entrada BF16 [n]
 * @param saida F32 [n]
 * @param n valores
 * @return void
 * @llmdoc Conversão exata; sem arredondamento.
 */
static __global__ void expandir_pixels_BF16_F32(const uint16_t* entrada,float* saida,uint64_t n) {
    for(uint64_t i=uint64_t(blockIdx.x)*blockDim.x+threadIdx.x;i<n;i+=uint64_t(gridDim.x)*blockDim.x)
        saida[i]=__uint_as_float(uint32_t(entrada[i])<<16);
}

/** Memória de dispositivo de um dono só, liberada no destrutor (também quando o construtor do dono lança). */
class MemoriaDispositivoTorre {
    void* ponteiro_=nullptr;
public:
    /**
     * Aloca.
     * @param bytes tamanho (0 = nada alocado)
     * @param oque nome do buffer, para a mensagem de erro
     * @throws std::runtime_error falha do hipMalloc
     */
    MemoriaDispositivoTorre(uint64_t bytes,const char* oque) {
        if(bytes) exigir_HIP_torre(hipMalloc(&ponteiro_,bytes),oque);
    }
    MemoriaDispositivoTorre(const MemoriaDispositivoTorre&)=delete;
    MemoriaDispositivoTorre& operator=(const MemoriaDispositivoTorre&)=delete;
    /** @llmdoc Sem lançar: uma falha do hipFree aqui não tem a quem avisar. */
    ~MemoriaDispositivoTorre() { if(ponteiro_) (void)hipFree(ponteiro_); }
    /** @return void* endereço de dispositivo */
    void* ponteiro() const noexcept { return ponteiro_; }
};

/** Banco da torre com dono: liberado no destrutor, inclusive quando o construtor de quem o contém lança depois. */
class BancoTorreVisao {
public:
    PesosTorreVisaoGPU pesos;
    /**
     * Carrega o banco do shard.
     * @param shard caminho do torre_visao.safetensors
     * @throws std::runtime_error shard fora do plano da torre ou falha de alocação e cópia
     */
    explicit BancoTorreVisao(const std::filesystem::path& shard) : pesos(carregar_torre_visao(montar_plano_torre_visao(shard))) {}
    BancoTorreVisao(const BancoTorreVisao&)=delete;
    BancoTorreVisao& operator=(const BancoTorreVisao&)=delete;
    /** @llmdoc Sem lançar: uma falha do hipFree aqui não tem a quem avisar. */
    ~BancoTorreVisao() { if(pesos.banco) (void)hipFree(pesos.banco); }
};

/** Torre de visão de uma troca do serve em lote: banco, executor e pixels BF16 e F32 reservados. */
class TorreVisaoServeHIP final : public TorreVisaoServe {
    BancoTorreVisao banco_;
    uint64_t valoresMax_;
    MemoriaDispositivoTorre pixelsBF16_;
    MemoriaDispositivoTorre pixelsF32_;
    ExecutorTorreVisao executor_;

    /**
     * Valores de pixel da maior chamada.
     * @param linhasMax imagem_linhas_max
     * @return uint64_t 4·linhasMax·1536
     * @throws std::runtime_error linhasMax nulo
     */
    static uint64_t valores_maximos(uint32_t linhasMax) {
        if(!linhasMax) throw std::runtime_error("vision tower without imagem_linhas_max");
        return uint64_t(linhasMax)*torre_visao::PATCHES_POR_TOKEN*torre_visao::ENTRADA_PATCH;
    }

    /**
     * Grade que leva o buffer da atenção ao teto de preenchimento das imagens do servidor.
     * @param linhasMax imagem_linhas_max
     * @return std::vector<std::array<uint32_t,3>> preenchimento_atencao_maximo(4·linhasMax)/128 imagens (1, 2, 2), cada
     *   uma com 4 patches preenchidos até 128 linhas
     * @llmdoc Só dimensiona a reserva: o teto vem do argumento fechado de preenchimento_atencao_maximo
     *   (multimodal_requisicao.h), e esta grade o atinge com poucos patches (os buffers por patch já vêm da imagem
     *   (1, 2, 2·linhasMax)). Reservá-la garante que nenhuma combinação de imagens do servidor que caiba em
     *   imagem_linhas_max é recusada pela atenção.
     */
    static std::vector<std::array<uint32_t,3>> grade_preenchimento_maximo(uint32_t linhasMax) {
        const uint64_t linhas=preenchimento_atencao_maximo(uint64_t(linhasMax)*torre_visao::PATCHES_POR_TOKEN);
        return std::vector<std::array<uint32_t,3>>(size_t(linhas/uint64_t(torre_visao::TOKENS_ALINHAMENTO)),
                                                   std::array<uint32_t,3>{1u,2u,2u});
    }

public:
    /**
     * Carrega a torre e reserva a memória da maior chamada.
     * @param shard caminho do torre_visao.safetensors (opção torre_visao)
     * @param linhasMax imagem_linhas_max (tokens de imagem por requisição)
     * @throws std::runtime_error shard fora do plano, grade de reserva acima do teto da torre ou falha de alocação:
     *   a troca falha na abertura, com a mensagem do HIP, e o que já foi alocado é liberado
     * @llmdoc Linha `serve torre_visao banco=<b> reserva_pixels=<b> reserva_trabalho=<b> linhas_imagem=<n>
     *   livre_GPU=<b> parede_ms=<ms>` no stdout, como as demais reservas da troca antes do nível quente.
     */
    TorreVisaoServeHIP(const std::filesystem::path& shard,uint32_t linhasMax)
        : banco_(shard),valoresMax_(valores_maximos(linhasMax)),
          pixelsBF16_(valoresMax_*2,"hipMalloc of the tower BF16 pixels"),
          pixelsF32_(valoresMax_*4,"hipMalloc of the tower F32 pixels"),executor_(banco_.pesos) {
        const auto inicio=std::chrono::steady_clock::now();
        executor_.reservar({{1u,uint32_t(torre_visao::JUNCAO),uint32_t(torre_visao::JUNCAO)*linhasMax}});
        if(const auto pior=grade_preenchimento_maximo(linhasMax); !pior.empty()) executor_.reservar(pior);
        exigir_HIP_torre(hipDeviceSynchronize(),"synchronize tower upload and reservation");
        size_t livre=0,total=0;
        exigir_HIP_torre(hipMemGetInfo(&livre,&total),"free memory after the tower reservation");
        std::printf("serve torre_visao bank=%llu reserve_pixels=%llu reserve_work=%llu rows_image=%u "
                    "free_GPU=%zu wall_ms=%.1f\n",(unsigned long long)banco_.pesos.bytes,
                    (unsigned long long)(valoresMax_*6),(unsigned long long)executor_.bytes_trabalho(),linhasMax,livre,
                    std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-inicio).count());
        std::fflush(stdout);
    }
    TorreVisaoServeHIP(const TorreVisaoServeHIP&)=delete;
    TorreVisaoServeHIP& operator=(const TorreVisaoServeHIP&)=delete;

    /**
     * Motivo de recusa das imagens de uma requisição, conferido no host sem alocar.
     * @param grades image_grid_thw (1, h, w) de cada imagem até aqui, em patches
     * @return std::string vazio quando a chamada cabe na reserva; senão o motivo
     * @throws Não lança: grade inválida vira o motivo
     * @llmdoc Mesma conta do executor (ExecutorTorreVisao::cabe) e o teto dos pixels reservados.
     */
    std::string motivo_recusa(const std::vector<std::array<uint32_t,3>>& grades) const {
        // gerar toma uma imagem por vez: cada uma cabe sozinha na reserva, a soma fica com o banco da vaga
        for(const auto& g:grades) {
            if(uint64_t(g[0])*g[1]*g[2]*torre_visao::ENTRADA_PATCH>valoresMax_) return "image pixels above the tower reservation";
            try {
                if(!executor_.cabe({g})) return "images above the tower reserved memory (attention padding)";
            } catch(const std::exception& erro) {
                return erro.what();
            }
        }
        return {};
    }

    /**
     * @copydoc TorreVisaoServe::gerar
     * @llmdoc Linha `torre_visao imagens=<n> patches=<p> tokens=<t> parede_ms=<ms> banco_bytes=<b>
     *   trabalho_bytes=<b> pixels_bytes=<b> livre_GPU=<b>` no stderr: a parede da cópia, da expansão e da torre até o
     *   fim do dispositivo, a memória que a torre ocupa (banco, buffers de trabalho e pixels reservados) e a livre do
     *   dispositivo logo depois (hipMemGetInfo). Falha alta se os pixels passarem da reserva (o protocolo já recusa).
     */
    void gerar(const std::vector<uint16_t>& pixels,const std::vector<std::array<uint32_t,3>>& grades,
               uint16_t* saida) override {
        const auto inicio=std::chrono::steady_clock::now();
        const uint64_t valores=pixels.size();
        uint64_t soma=0;
        for(const auto& g:grades) soma+=uint64_t(g[0])*g[1]*g[2];
        if(!valores || valores!=soma*torre_visao::ENTRADA_PATCH)
            throw std::runtime_error("tower pixels outside the patch width or the grids");
        const uint32_t patches=uint32_t(soma);
        auto* bf16=static_cast<uint16_t*>(pixelsBF16_.ponteiro());
        auto* f32=static_cast<float*>(pixelsF32_.ponteiro());
        // uma imagem por vez (a atenção da torre já é por imagem): a reserva é da maior, e cada uma escreve as suas linhas
        uint64_t feito=0;
        for(const auto& g:grades) {
            const uint64_t p=uint64_t(g[0])*g[1]*g[2],v=p*torre_visao::ENTRADA_PATCH;
            if(v>valoresMax_) throw std::runtime_error("tower pixels above the reservation");
            exigir_HIP_torre(hipMemcpy(bf16,pixels.data()+feito*torre_visao::ENTRADA_PATCH,v*2,hipMemcpyHostToDevice),
                             "BF16 pixels copy");
            const uint32_t blocos=uint32_t(std::min<uint64_t>((v+255)/256,8192));
            expandir_pixels_BF16_F32<<<blocos,256,0,nullptr>>>(bf16,f32,v);
            exigir_HIP_torre(hipGetLastError(),"BF16 to F32 pixels expansion");
            executor_.executar(f32,uint32_t(p),{g},saida+feito/torre_visao::PATCHES_POR_TOKEN*torre_visao::SAIDA,nullptr);
            feito+=p;
        }
        exigir_HIP_torre(hipStreamSynchronize(nullptr),"tower completion");
        const double parede=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-inicio).count();
        size_t livre=0,total=0;
        exigir_HIP_torre(hipMemGetInfo(&livre,&total),"free memory after the tower");
        std::fprintf(stderr,"torre_visao images=%zu patches=%u tokens=%u wall_ms=%.3f bank_bytes=%llu "
                     "work_bytes=%llu pixels_bytes=%llu free_GPU=%zu\n",grades.size(),patches,
                     patches/uint32_t(torre_visao::PATCHES_POR_TOKEN),parede,(unsigned long long)banco_.pesos.bytes,
                     (unsigned long long)executor_.bytes_trabalho(),(unsigned long long)(valoresMax_*6),livre);
        std::fflush(stderr);
    }
};

}  // namespace megakernel::host_win
