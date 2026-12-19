// Etapa da torre de visão no host HIP do motor: sobe o banco da torre do shard próprio para a GPU e roda a torre
// inteira sobre o pixel_values de uma ou mais imagens, entregando os vetores de imagem [patches/4][OCULTO] em BF16
// num buffer de dispositivo do chamador.
// Responsabilidades:
//   1. `carregar_torre_visao`: alocar um banco único BF16 do tamanho do plano (torre_visao.h) e copiar nele os 333
//      tensores do shard, byte a byte, nos deslocamentos do plano;
//   2. `ExecutorTorreVisao::executar`: montar as tabelas da chamada, garantir os buffers de trabalho, e enfileirar
//      no fluxo dado: pixels em BF16, posição interpolada, patch embed, os 27 blocos (LayerNorm, QKV, RoPE 2D,
//      atenção bidirecional por imagem, proj, LayerNorm, fc1 com GELU tanh, fc2) e o merger (LayerNorm, junção 2×2,
//      fc1 com GELU exata, fc2);
//   3. avisar um observador opcional antes e depois de cada etapa e entregar-lhe o fluxo residual depois do embed e
//      de cada bloco (cronometragem e prova por etapa na bancada);
//   4. `ExecutorTorreVisao::reservar` e `cabe` (VISAO-PREFILL): alocar de antemão os buffers da maior chamada e
//      conferir no host, sem alocar, se uma chamada cabe neles, pela mesma conta (necessidades_buffers).
// @package megakernel.host_win
// @llmdoc Contrato de entrada e saída: pixel_values F32 [patches][1536] contíguo no dispositivo, exatamente como o
//   processador do transformers o devolve (patches de cada imagem na ordem dos blocos de junção 2×2, valores
//   (canal, quadro, linha, coluna)); image_grid_thw no host, uma linha (1, h, w) por imagem, com h e w pares, h·w até
//   o teto do processador e a soma de h·w igual a patches; saída BF16 [patches/4][OCULTO] contígua no dispositivo,
//   alocada pelo chamador, com as linhas de cada imagem em sequência e na ordem do pixel_values (a linha r é o token
//   r dos placeholders de imagem). O executor é dono dos buffers de trabalho e das tabelas, que crescem até a maior
//   chamada e ficam para as seguintes; o banco da torre (carregar_torre_visao) é do chamador. `executar` espera no
//   começo o evento do próprio executor gravado no fim da chamada anterior (antes de trocar tabelas e buffers) e
//   devolve com o trabalho enfileirado; quem consome a saída sincroniza o fluxo ou encadeia nele; o chamador pode
//   destruir o fluxo de uma chamada depois dela. Paridade com a referência por tolerância, não por bits (divergências
//   declaradas em torre_visao_device.h). Não toca o prefill nem o programa estático: é uma fase separada, e quem a
//   chama antes do prefill é a integração que liga a imagem ao prompt. Prova do executor: a bancada de GPU da frente
//   V1 (bancada_torre_visao.hip, modo `prova`, por etapa contra a referência do transformers); a parte sem HIP tem a
//   prova de CPU prova_torre_visao_cpu.cpp com tests/test_torre_visao_cpu.py.
#pragma once
#include <hip/hip_runtime.h>
#include <array>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <functional>
#include <stdexcept>
#include <string>
#include <vector>
#include "torre_visao.h"
#include "../native/gfx1151/visao/torre_visao_device.h"

namespace megakernel::host_win {

/**
 * Falha alta num erro HIP da torre.
 *
 * @param erro código devolvido
 * @param operacao chamada que falhou
 * @return void
 * @throws std::runtime_error: erro diferente de hipSuccess
 */
inline void exigir_HIP_torre(hipError_t erro,const char* operacao) {
    if(erro!=hipSuccess) throw std::runtime_error(std::string("torre de visão: ")+operacao+": "+hipGetErrorString(erro));
}

/** Banco da torre na GPU e ponteiro de cada tensor, na ordem canônica de nomes_tensores_torre. */
struct PesosTorreVisaoGPU {
    uint8_t* banco=nullptr;
    uint64_t bytes=0;
    std::vector<const uint16_t*> tensores;
};

/**
 * Aloca o banco da torre e copia nele os tensores do shard.
 *
 * @param plano plano montado por montar_plano_torre_visao
 * @return PesosTorreVisaoGPU banco e ponteiros
 * @throws std::runtime_error: falha de alocação, de leitura do shard ou de cópia
 * @llmdoc Lê cada tensor do shard pelo deslocamento do cabeçalho e o copia cru (BF16) com hipMemcpy; o preenchimento
 *   entre tensores fica zerado por um hipMemset do banco inteiro antes das cópias. Qualquer falha depois do hipMalloc
 *   libera o banco antes de relançar a exceção original.
 */
inline PesosTorreVisaoGPU carregar_torre_visao(const PlanoTorreVisao& plano) {
    PesosTorreVisaoGPU r;
    r.bytes=plano.bytes_banco;
    exigir_HIP_torre(hipMalloc(reinterpret_cast<void**>(&r.banco),r.bytes),"hipMalloc do banco");
    try {
        exigir_HIP_torre(hipMemset(r.banco,0,r.bytes),"hipMemset do banco");
        std::ifstream f(plano.shard,std::ios::binary);
        if(!f) throw std::runtime_error("shard da torre ausente: "+plano.shard.string());
        std::vector<char> area;
        for(size_t i=0;i<plano.tensores.size();++i) {
            const auto& x=plano.tensores[i];
            area.resize(size_t(x.bytes));
            f.seekg(std::streamoff(x.inicio));
            f.read(area.data(),std::streamsize(x.bytes));
            if(!f) throw std::runtime_error("shard da torre truncado em "+x.nome);
            exigir_HIP_torre(hipMemcpy(r.banco+plano.deslocamentos[i],area.data(),size_t(x.bytes),hipMemcpyHostToDevice),
                             "hipMemcpy de tensor");
            r.tensores.push_back(reinterpret_cast<const uint16_t*>(r.banco+plano.deslocamentos[i]));
        }
    } catch(...) {
        (void)hipFree(r.banco);
        throw;
    }
    return r;
}

/**
 * Libera o banco da torre.
 *
 * @param pesos banco carregado
 * @return void
 * @throws std::runtime_error: falha do hipFree
 */
inline void liberar_torre_visao(PesosTorreVisaoGPU& pesos) {
    if(pesos.banco) exigir_HIP_torre(hipFree(pesos.banco),"hipFree do banco");
    pesos.banco=nullptr;pesos.bytes=0;pesos.tensores.clear();
}

/** Observador opcional das etapas da torre (cronometragem e prova por etapa). */
struct ObservadorTorre {
    std::function<void(const char* etapa,int bloco)> antes;   ///< antes de enfileirar a etapa (bloco −1 fora dos blocos)
    std::function<void(const char* etapa,int bloco)> depois;  ///< depois de enfileirar a etapa
    std::function<void(const char* etapa,int bloco,const float* residuo,uint32_t patches)> residuo;  ///< fluxo residual F32
};

/** Executor da torre: buffers de trabalho e tabelas da chamada, reaproveitados entre chamadas. */
class ExecutorTorreVisao {
public:
    /**
     * Executor sobre um banco carregado.
     *
     * @param pesos banco da torre (fica com o chamador, que o mantém vivo enquanto o executor existir)
     * @throws std::runtime_error: banco sem os 333 tensores ou falha ao criar o evento do executor
     */
    explicit ExecutorTorreVisao(const PesosTorreVisaoGPU& pesos) : pesos_(pesos) {
        if(pesos_.tensores.size()!=size_t(torre_visao::TENSORES)) throw std::runtime_error("banco da torre incompleto");
        exigir_HIP_torre(hipEventCreateWithFlags(&fim_chamada_,hipEventDisableTiming),"criar o evento do executor");
    }
    ExecutorTorreVisao(const ExecutorTorreVisao&)=delete;
    ExecutorTorreVisao& operator=(const ExecutorTorreVisao&)=delete;
    /**
     * Espera a última chamada e libera os buffers de trabalho e o evento.
     * @llmdoc Destrutor sem lançar: uma falha de HIP aqui não tem a quem avisar. Espera o evento do fim da última
     *   chamada antes dos hipFree, para não liberar buffer que um kernel ainda usa.
     */
    ~ExecutorTorreVisao() {
        (void)hipEventSynchronize(fim_chamada_);
        for(void* p:alocados_) (void)hipFree(p);
        (void)hipEventDestroy(fim_chamada_);
    }

    /**
     * Bytes dos buffers de trabalho alocados até agora (sem o banco).
     *
     * @return uint64_t
     */
    uint64_t bytes_trabalho() const { return bytes_trabalho_; }

    /**
     * Aloca de antemão os buffers de trabalho para uma grade, sem rodar nada.
     *
     * @param grade image_grid_thw (t, h, w) por imagem: a maior chamada que o dono quer garantir
     * @return void
     * @throws std::runtime_error: grade inválida (torre_visao.h) ou falha de alocação
     * @llmdoc VISAO-PREFILL: o serve reserva na abertura da troca, antes do nível quente do Engram, a memória da
     *   maior chamada (TorreVisaoServeHIP); as chamadas que cabem (cabe) não alocam mais nada. Espera a chamada
     *   anterior, como executar, antes de trocar as tabelas.
     */
    void reservar(const std::vector<std::array<uint32_t,3>>& grade) {
        uint64_t patches=0;
        for(const auto& g:grade) patches+=uint64_t(g[0])*g[1]*g[2];
        if(patches>UINT32_MAX) throw std::runtime_error("torre de visão: reserva acima de 32 bits de patches");
        exigir_HIP_torre(hipEventSynchronize(fim_chamada_),"esperar a chamada anterior");
        tabelas_=montar_tabelas_torre(grade,uint32_t(patches));
        garantir_buffers();
    }

    /**
     * Diz se uma chamada com esta grade roda nos buffers já alocados, sem alocar.
     *
     * @param grade image_grid_thw (t, h, w) por imagem
     * @return bool verdadeiro quando todo buffer de trabalho já tem a capacidade que a chamada pede
     * @throws std::runtime_error: grade inválida (torre_visao.h)
     * @llmdoc Mesma conta de garantir_buffers (necessidades_buffers), só no host.
     */
    bool cabe(const std::vector<std::array<uint32_t,3>>& grade) const {
        uint64_t patches=0;
        for(const auto& g:grade) patches+=uint64_t(g[0])*g[1]*g[2];
        if(patches>UINT32_MAX) return false;
        const auto pedidas=necessidades_buffers(montar_tabelas_torre(grade,uint32_t(patches)));
        const auto atuais=capacidades();
        for(size_t i=0;i<BUFFERS;++i)
            if(pedidas[i]>atuais[i]) return false;
        return true;
    }

    /**
     * Enfileira a torre inteira de uma chamada (uma ou mais imagens) no fluxo.
     *
     * @param pixels pixel_values F32 [patches][1536] no dispositivo, como o processador devolve
     * @param patches linhas do pixel_values
     * @param grade image_grid_thw (t, h, w) por imagem, no host
     * @param saida recebe os vetores de imagem BF16 [patches/4][OCULTO] no dispositivo (alocada pelo chamador)
     * @param fluxo fluxo HIP
     * @param observador etapas e resíduo (nulo na produção)
     * @return void
     * @throws std::runtime_error: grade inválida (torre_visao.h), ponteiro nulo ou falha HIP
     * @llmdoc Antes de trocar tabelas e buffers, espera no host o evento do executor gravado no fim da chamada
     *   anterior (hipEventSynchronize), então nenhuma chamada reaproveita buffers que a anterior ainda usa, qualquer
     *   que seja o fluxo dela e mesmo que o chamador já o tenha destruído. Um evento nunca gravado conta como
     *   concluído. O evento é gravado no fluxo desta chamada ao sair, também quando ela sai por exceção depois de
     *   enfileirar parte do trabalho.
     */
    void executar(const float* pixels,uint32_t patches,const std::vector<std::array<uint32_t,3>>& grade,uint16_t* saida,
                  hipStream_t fluxo,const ObservadorTorre* observador=nullptr) {
        if(!pixels || !saida) throw std::runtime_error("torre de visão sem pixel_values ou sem saída");
        exigir_HIP_torre(hipEventSynchronize(fim_chamada_),"esperar a chamada anterior");
        try {
            enfileirar(pixels,patches,grade,saida,fluxo,observador);
        } catch(...) {
            (void)hipEventRecord(fim_chamada_,fluxo);
            throw;
        }
        exigir_HIP_torre(hipEventRecord(fim_chamada_,fluxo),"gravar o fim da chamada");
    }

private:
    /**
     * Enfileira as etapas da torre de uma chamada (corpo de executar, depois da espera da chamada anterior).
     *
     * @param pixels pixel_values F32 [patches][1536] no dispositivo
     * @param patches linhas do pixel_values
     * @param grade image_grid_thw (t, h, w) por imagem, no host
     * @param saida vetores de imagem BF16 [patches/4][OCULTO] no dispositivo
     * @param fluxo fluxo HIP
     * @param observador etapas e resíduo (nulo na produção)
     * @return void
     * @throws std::runtime_error: grade inválida ou falha HIP
     */
    void enfileirar(const float* pixels,uint32_t patches,const std::vector<std::array<uint32_t,3>>& grade,uint16_t* saida,
                    hipStream_t fluxo,const ObservadorTorre* observador) {
        tabelas_=montar_tabelas_torre(grade,patches);
        garantir_buffers();
        subir_tabelas(fluxo);
        const auto etapa=[&](const char* nome,int bloco,auto&& lancar) {
            if(observador && observador->antes) observador->antes(nome,bloco);
            lancar();
            exigir_HIP_torre(hipGetLastError(),nome);
            if(observador && observador->depois) observador->depois(nome,bloco);
        };
        const auto residuo=[&](const char* nome,int bloco) {
            if(observador && observador->residuo) observador->residuo(nome,bloco,residuo_,patches);
        };
        const auto& t=pesos_.tensores;
        const uint64_t elementos=uint64_t(patches)*torre_visao::ENTRADA_PATCH;
        etapa("pixels",-1,[&]{
            const uint32_t grade_blocos=uint32_t(std::min<uint64_t>((elementos+255)/256,8192));
            torre_visao::converter_pixels_BF16<<<grade_blocos,256,0,fluxo>>>(pixels,pixels_BF16_,elementos);
        });
        etapa("posicao",-1,[&]{
            torre_visao::gravar_posicao_interpolada<<<patches,128,0,fluxo>>>(t[uint32_t(TensorGlobalTorre::POSICAO)],indices_,pesos_posicao_,
                                                                   residuo_,patches);
        });
        etapa("patch",-1,[&]{
            gemm<torre_visao::EpilogoTorre::SOMA_F32>(pixels_BF16_,t[uint32_t(TensorGlobalTorre::PATCH_PESO)],
                                             t[uint32_t(TensorGlobalTorre::PATCH_VIES)],residuo_,nullptr,patches,
                                             torre_visao::OCULTO_TORRE,torre_visao::ENTRADA_PATCH,fluxo);
        });
        residuo("embed",-1);
        for(int b=0;b<torre_visao::PROFUNDIDADE;++b) {
            const auto peso=[&](PecaBlocoTorre p){ return t[indice_tensor_bloco(b,p)]; };
            etapa("norma1",b,[&]{ normar(residuo_,peso(PecaBlocoTorre::NORMA1_PESO),peso(PecaBlocoTorre::NORMA1_VIES),normado_,patches,fluxo); });
            etapa("qkv",b,[&]{
                gemm<torre_visao::EpilogoTorre::F32>(normado_,peso(PecaBlocoTorre::QKV_PESO),peso(PecaBlocoTorre::QKV_VIES),qkv_,nullptr,
                                            patches,torre_visao::LINHAS_QKV,torre_visao::OCULTO_TORRE,fluxo);
            });
            etapa("rope",b,[&]{
                for(const auto& im:tabelas_.imagens) {
                    const auto p=parametros_imagem(im);
                    torre_visao::preparar_QKV_torre<<<dim3(im.preenchidos/torre_visao::PREPARO_TOKENS,torre_visao::CABECAS),256,0,fluxo>>>(p);
                }
            });
            etapa("atencao",b,[&]{
                for(const auto& im:tabelas_.imagens) {
                    const auto p=parametros_imagem(im);
                    torre_visao::atencao_bidirecional_torre<<<dim3(im.preenchidos/torre_visao::ATENCAO_CONSULTAS,
                                                                   torre_visao::CABECAS),256,0,fluxo>>>(p);
                }
            });
            etapa("proj",b,[&]{
                gemm<torre_visao::EpilogoTorre::SOMA_F32>(normado_,peso(PecaBlocoTorre::PROJ_PESO),peso(PecaBlocoTorre::PROJ_VIES),residuo_,
                                                 nullptr,patches,torre_visao::OCULTO_TORRE,torre_visao::OCULTO_TORRE,fluxo);
            });
            etapa("norma2",b,[&]{ normar(residuo_,peso(PecaBlocoTorre::NORMA2_PESO),peso(PecaBlocoTorre::NORMA2_VIES),normado_,patches,fluxo); });
            etapa("fc1",b,[&]{
                gemm<torre_visao::EpilogoTorre::BF16_GELU_TANH>(normado_,peso(PecaBlocoTorre::FC1_PESO),peso(PecaBlocoTorre::FC1_VIES),nullptr,
                                                       intermediario_,patches,torre_visao::INTERMEDIARIO,torre_visao::OCULTO_TORRE,fluxo);
            });
            etapa("fc2",b,[&]{
                gemm<torre_visao::EpilogoTorre::SOMA_F32>(intermediario_,peso(PecaBlocoTorre::FC2_PESO),peso(PecaBlocoTorre::FC2_VIES),residuo_,
                                                 nullptr,patches,torre_visao::OCULTO_TORRE,torre_visao::INTERMEDIARIO,fluxo);
            });
            residuo("bloco",b);
        }
        const auto merger=[&](PecaMergerTorre p){ return t[indice_tensor_merger(p)]; };
        const uint32_t tokens=patches/torre_visao::PATCHES_POR_TOKEN;
        etapa("merger_norma",-1,[&]{ normar(residuo_,merger(PecaMergerTorre::NORMA_PESO),merger(PecaMergerTorre::NORMA_VIES),normado_,patches,fluxo); });
        etapa("merger_fc1",-1,[&]{
            gemm<torre_visao::EpilogoTorre::BF16_GELU_EXATA>(normado_,merger(PecaMergerTorre::FC1_PESO),merger(PecaMergerTorre::FC1_VIES),nullptr,
                                                    intermediario_,tokens,torre_visao::LARGURA_JUNTADA,torre_visao::LARGURA_JUNTADA,fluxo);
        });
        etapa("merger_fc2",-1,[&]{
            gemm<torre_visao::EpilogoTorre::BF16>(intermediario_,merger(PecaMergerTorre::FC2_PESO),merger(PecaMergerTorre::FC2_VIES),nullptr,saida,
                                         tokens,torre_visao::SAIDA,torre_visao::LARGURA_JUNTADA,fluxo);
        });
    }

    /**
     * Enfileira uma GEMM da torre.
     *
     * @tparam EPILOGO epílogo
     * @param a ativações BF16 [m][k]
     * @param w pesos BF16 [n][k]
     * @param vies viés BF16 [n]
     * @param saida_f32 saída F32 (epílogos F32)
     * @param saida_bf16 saída BF16 (epílogos BF16)
     * @param m linhas
     * @param n colunas
     * @param k redução
     * @param fluxo fluxo HIP
     * @return void
     */
    template<torre_visao::EpilogoTorre EPILOGO>
    void gemm(const uint16_t* a,const uint16_t* w,const uint16_t* vies,float* saida_f32,uint16_t* saida_bf16,uint32_t m,
              uint32_t n,uint32_t k,hipStream_t fluxo) {
        const torre_visao::ParametrosGEMMTorre p{a,w,vies,saida_f32,saida_bf16,m,n,k};
        torre_visao::gemm_torre<EPILOGO><<<dim3((n+torre_visao::GEMM_NT-1)/torre_visao::GEMM_NT,(m+torre_visao::GEMM_MT-1)/torre_visao::GEMM_MT),256,0,fluxo>>>(p);
    }

    /**
     * Enfileira uma LayerNorm da torre.
     *
     * @param entrada F32 [linhas][1152]
     * @param peso BF16 [1152]
     * @param vies BF16 [1152]
     * @param saida BF16 [linhas][1152]
     * @param linhas linhas
     * @param fluxo fluxo HIP
     * @return void
     */
    void normar(const float* entrada,const uint16_t* peso,const uint16_t* vies,uint16_t* saida,uint32_t linhas,hipStream_t fluxo) {
        torre_visao::normar_camada_torre<<<(linhas+3)/4,128,0,fluxo>>>(entrada,peso,vies,saida,linhas);
    }

    /**
     * Ponteiros de uma imagem para o preparo e a atenção.
     *
     * @param im imagem da chamada
     * @return ParametrosImagemTorre
     */
    torre_visao::ParametrosImagemTorre parametros_imagem(const ImagemTorre& im) const {
        torre_visao::ParametrosImagemTorre p{};
        p.qkv=qkv_+size_t(im.patch_inicio)*torre_visao::LINHAS_QKV;
        p.posicoes=posicoes_+size_t(im.patch_inicio)*2;
        p.cossenos=cossenos_;p.senos=senos_;
        p.q=q_+size_t(im.preenchido_inicio)*torre_visao::DIM_CABECA_WMMA;
        p.k=k_+size_t(im.preenchido_inicio)*torre_visao::DIM_CABECA_WMMA;
        p.vt=vt_+im.preenchido_inicio;
        p.saida=normado_+size_t(im.patch_inicio)*torre_visao::OCULTO_TORRE;
        p.tokens=im.patches;
        p.passo=tabelas_.preenchidos;
        p.escala_log2=float(1.4426950408889634/std::sqrt(double(torre_visao::DIM_CABECA)));
        return p;
    }

    /**
     * Garante um buffer de dispositivo com pelo menos `bytes`, realocando se a chamada pede mais.
     *
     * @param atual ponteiro atual (substituído)
     * @param capacidade capacidade atual (atualizada)
     * @param bytes pedido
     * @return void
     * @throws std::runtime_error: falha de alocação
     */
    template<class T>
    void garantir(T*& atual,uint64_t& capacidade,uint64_t bytes) {
        if(bytes<=capacidade) return;
        if(atual) {
            alocados_.erase(std::find(alocados_.begin(),alocados_.end(),static_cast<void*>(atual)));
            bytes_trabalho_-=capacidade;
            void* antigo=atual;
            atual=nullptr;
            capacidade=0;
            exigir_HIP_torre(hipFree(antigo),"hipFree de buffer de trabalho");
        }
        void* novo=nullptr;
        exigir_HIP_torre(hipMalloc(&novo,bytes),"hipMalloc de buffer de trabalho");
        atual=static_cast<T*>(novo);
        alocados_.push_back(novo);
        capacidade=bytes;
        bytes_trabalho_+=bytes;
    }

    /** Buffers de trabalho, na ordem de necessidades_buffers e capacidades. */
    static constexpr size_t BUFFERS=11;

    /**
     * Bytes de cada buffer de trabalho para as tabelas de uma chamada.
     *
     * @param tabelas tabelas da chamada (montar_tabelas_torre)
     * @return std::array<uint64_t,BUFFERS> pixels BF16, resíduo, normado, QKV, intermediário, Q/K/Vᵀ, índices,
     *   pesos da posição, posições, cossenos e senos
     * @llmdoc Ponto único da conta, usado por garantir_buffers (alocação) e por cabe (conferência sem alocar). O
     *   intermediário serve ao MLP dos blocos [patches][4304] e ao fc1 do merger [patches/4][4608]; o normado serve às
     *   LayerNorm, à saída da atenção e à entrada juntada do merger ([patches][1152] = [patches/4][4608]).
     */
    static std::array<uint64_t,BUFFERS> necessidades_buffers(const TabelasTorre& tabelas) {
        const uint64_t P=tabelas.patches,R=tabelas.preenchidos;
        return {P*torre_visao::ENTRADA_PATCH*2,P*torre_visao::OCULTO_TORRE*4,P*torre_visao::OCULTO_TORRE*2,
                P*torre_visao::LINHAS_QKV*4,
                P*uint64_t(std::max(torre_visao::INTERMEDIARIO,torre_visao::LARGURA_JUNTADA/torre_visao::PATCHES_POR_TOKEN))*2,
                3*uint64_t(torre_visao::CABECAS)*R*torre_visao::DIM_CABECA_WMMA*2,P*torre_visao::TAPS_POSICAO*4,
                P*torre_visao::TAPS_POSICAO*4,P*2*4,uint64_t(tabelas.cossenos.size())*4,uint64_t(tabelas.senos.size())*4};
    }

    /**
     * Capacidade atual de cada buffer de trabalho, na ordem de necessidades_buffers.
     *
     * @return std::array<uint64_t,BUFFERS>
     */
    std::array<uint64_t,BUFFERS> capacidades() const {
        return {cap_pixels_,cap_residuo_,cap_normado_,cap_qkv_,cap_intermediario_,cap_atencao_,cap_indices_,
                cap_pesos_posicao_,cap_posicoes_,cap_cossenos_,cap_senos_};
    }

    /**
     * Garante todos os buffers de trabalho para as tabelas da chamada.
     *
     * @return void
     * @throws std::runtime_error: falha de alocação
     * @llmdoc Os tamanhos vêm de necessidades_buffers; Q, K e Vᵀ dividem uma alocação só.
     */
    void garantir_buffers() {
        const auto n=necessidades_buffers(tabelas_);
        const uint64_t R=tabelas_.preenchidos;
        garantir(pixels_BF16_,cap_pixels_,n[0]);
        garantir(residuo_,cap_residuo_,n[1]);
        garantir(normado_,cap_normado_,n[2]);
        garantir(qkv_,cap_qkv_,n[3]);
        garantir(intermediario_,cap_intermediario_,n[4]);
        garantir(q_,cap_atencao_,n[5]);
        k_=q_+uint64_t(torre_visao::CABECAS)*R*torre_visao::DIM_CABECA_WMMA;
        vt_=k_+uint64_t(torre_visao::CABECAS)*R*torre_visao::DIM_CABECA_WMMA;
        garantir(indices_,cap_indices_,n[6]);
        garantir(pesos_posicao_,cap_pesos_posicao_,n[7]);
        garantir(posicoes_,cap_posicoes_,n[8]);
        garantir(cossenos_,cap_cossenos_,n[9]);
        garantir(senos_,cap_senos_,n[10]);
    }

    /**
     * Sobe as tabelas da chamada (o host as guarda até a chamada seguinte, que espera o evento do fim desta antes de
     * trocá-las).
     *
     * @param fluxo fluxo HIP
     * @return void
     * @throws std::runtime_error: falha de cópia
     */
    void subir_tabelas(hipStream_t fluxo) {
        const auto subir=[&](void* destino,const void* origem,size_t bytes) {
            exigir_HIP_torre(hipMemcpyAsync(destino,origem,bytes,hipMemcpyHostToDevice,fluxo),"subir tabela");
        };
        subir(indices_,tabelas_.indices.data(),tabelas_.indices.size()*4);
        subir(pesos_posicao_,tabelas_.pesos.data(),tabelas_.pesos.size()*4);
        subir(posicoes_,tabelas_.posicoes.data(),tabelas_.posicoes.size()*4);
        subir(cossenos_,tabelas_.cossenos.data(),tabelas_.cossenos.size()*4);
        subir(senos_,tabelas_.senos.data(),tabelas_.senos.size()*4);
    }

    const PesosTorreVisaoGPU& pesos_;
    TabelasTorre tabelas_;
    std::vector<void*> alocados_;
    uint64_t bytes_trabalho_=0;
    hipEvent_t fim_chamada_=nullptr;  ///< evento do executor gravado no fluxo de cada chamada ao sair
    uint16_t* pixels_BF16_=nullptr; uint64_t cap_pixels_=0;
    float* residuo_=nullptr; uint64_t cap_residuo_=0;
    uint16_t* normado_=nullptr; uint64_t cap_normado_=0;
    float* qkv_=nullptr; uint64_t cap_qkv_=0;
    uint16_t* intermediario_=nullptr; uint64_t cap_intermediario_=0;
    uint16_t* q_=nullptr; uint16_t* k_=nullptr; uint16_t* vt_=nullptr; uint64_t cap_atencao_=0;
    int32_t* indices_=nullptr; uint64_t cap_indices_=0;
    float* pesos_posicao_=nullptr; uint64_t cap_pesos_posicao_=0;
    int32_t* posicoes_=nullptr; uint64_t cap_posicoes_=0;
    float* cossenos_=nullptr; uint64_t cap_cossenos_=0;
    float* senos_=nullptr; uint64_t cap_senos_=0;
};

}  // namespace megakernel::host_win
