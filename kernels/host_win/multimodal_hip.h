/**
 * VISAO-PREFILL: lado HIP da entrada multimodal de uma vaga do lote (bancos por slot e vetores de imagem).
 *
 * Responsabilidades:
 * - reservar antes do nível quente, pela sessão, os bancos da vaga: origem do vetor por slot (I32 [contexto]), posições
 *   T, H e W do M-RoPE por slot (I32 [contexto][3]), vetores BF16 [imagem_linhas_max][OCULTO] e os IDs da fonte de
 *   prova (I64 [imagem_linhas_max]);
 * - publicar a requisição: copiar origem e posições calculadas no HOST (RequisicaoMultimodal), materializar os vetores
 *   da fonte e devolver o descritor de device que o prefill grande e o draft-prefill de bloco leem.
 *
 * @package megakernel.host_win
 * @llmdoc Só existe com imagem_linhas_max (servir_lote_justaposto.h); sem a opção nada aqui é reservado e o lote é o
 *   de antes. Fonte `ids` (prova): os vetores são as linhas da tabela de embedding desses IDs com a desquantização do
 *   lookup (prefill_grande::enfileirar_vetores_de_ids), de modo que vetor e ID dão os mesmos bits. Fonte `pixels`: a
 *   torre de visão (TorreVisaoServe, frente V1) escreve os vetores direto no banco da vaga. A publicação roda no fluxo nulo, com o
 *   lote do decode fechado, e termina com a espera desse fluxo: o prefill que vem depois já lê bancos prontos.
 */
#pragma once
#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>
#include <hip/hip_runtime.h>
#include "modo_serve.h"
#include "../native/gfx1151/prefill_grande/entrada_prefill.h"
#include "../native/gfx1151/dimensoes_modelo.h"
#include "../native/gfx1151/visao/dimensoes_torre_visao.h"

namespace megakernel::host_win {

/**
 * Bancos e publicação da entrada multimodal de uma vaga.
 * @llmdoc Uma reserva contígua da sessão (mk_alocar), dividida em quatro regiões alinhadas a 256 B; vive até o fim do
 *   processo, como as demais reservas antes do nível quente. A tabela de embedding vem dos vínculos do draft-prefill
 *   de bloco (a mesma tabela do alvo, mtp_use_dedicated_embeddings = false).
 */
class PublicadorMultimodalHIP final : public PublicadorMultimodalServe {
    uint32_t contexto_=0, linhasMax_=0;
    int32_t* origem_=nullptr;
    int32_t* rope_=nullptr;
    uint16_t* vetores_=nullptr;
    int64_t* ids_=nullptr;
    const int8_t* embedding_=nullptr;
    const float* escalaEmbedding_=nullptr;
    TorreVisaoServe* torre_=nullptr;

    /**
     * Converte erro HIP em exceção.
     * @param erro retorno HIP
     * @param etapa nome da etapa
     * @return void
     * @throws std::runtime_error erro HIP
     * @llmdoc Não sincroniza.
     */
    static void exigir(hipError_t erro,const char* etapa) {
        if(erro!=hipSuccess)
            throw std::runtime_error(std::string("entrada multimodal, ")+etapa+": "+hipGetErrorString(erro));
    }

public:
    /**
     * Reserva os bancos da vaga pela sessão, antes do nível quente.
     * @param sessao sessão do runtime dona da alocação (Host::s)
     * @param contexto tokens por vaga (slots da origem e do M-RoPE)
     * @param linhasMax tokens de imagem por requisição (imagem_linhas_max)
     * @return bancos reservados, ainda sem a tabela de embedding
     * @throws std::runtime_error contexto ou linhas nulos, ou alocação recusada
     * @llmdoc Linha `serve reserva_multimodal_antes_engram=<bytes>` no stdout, como as outras reservas da troca.
     */
    PublicadorMultimodalHIP(void* sessao,uint32_t contexto,uint32_t linhasMax) : contexto_(contexto),linhasMax_(linhasMax) {
        if(!contexto || !linhasMax) throw std::runtime_error("entrada multimodal sem contexto ou sem linhas de imagem");
        const auto alinhar=[](uint64_t bytes) { return (bytes+255)/256*256; };
        const uint64_t bytesOrigem=alinhar(uint64_t(contexto)*4), bytesRope=alinhar(uint64_t(contexto)*12),
                       bytesVetores=alinhar(uint64_t(linhasMax)*dimensoes_modelo::OCULTO*2), bytesIds=alinhar(uint64_t(linhasMax)*8);
        const uint64_t base=mk_alocar(sessao,bytesOrigem+bytesRope+bytesVetores+bytesIds);
        if(!base) throw std::runtime_error(std::string("reserva da entrada multimodal: ")+mk_erro(sessao));
        origem_=reinterpret_cast<int32_t*>(base);
        rope_=reinterpret_cast<int32_t*>(base+bytesOrigem);
        vetores_=reinterpret_cast<uint16_t*>(base+bytesOrigem+bytesRope);
        ids_=reinterpret_cast<int64_t*>(base+bytesOrigem+bytesRope+bytesVetores);
        std::printf("serve reserva_multimodal_antes_engram=%llu contexto=%u linhas_imagem=%u\n",
                    (unsigned long long)(bytesOrigem+bytesRope+bytesVetores+bytesIds),contexto,linhasMax);
        std::fflush(stdout);
    }

    /**
     * Liga a tabela de embedding da fonte de prova `ids`.
     * @param embedding endereço INT8 [VOCABULARIO][OCULTO]
     * @param escala endereço F32 [VOCABULARIO]
     * @return void
     * @throws std::runtime_error endereço nulo
     * @llmdoc Chamado depois do nível quente, com os vínculos do draft-prefill de bloco da vaga.
     */
    void ligar_embedding(uint64_t embedding,uint64_t escala) {
        if(!embedding || !escala) throw std::runtime_error("tabela de embedding da entrada multimodal ausente");
        embedding_=reinterpret_cast<const int8_t*>(embedding);
        escalaEmbedding_=reinterpret_cast<const float*>(escala);
    }

    /**
     * Liga a torre de visão da fonte `pixels`, comum às vagas.
     * @param torre torre carregada (vive até o fim do serve)
     * @return void
     * @throws Não lança.
     * @llmdoc Sem a torre ligada, a publicação com pixels falha alto; o protocolo do lote já recusa a fonte `pixels`
     *   nesse caso (PlanoTextoLote::torre_visao falso), então isso só acontece por erro de integração.
     */
    void ligar_torre(TorreVisaoServe& torre) noexcept { torre_=&torre; }

    /**
     * @copydoc PublicadorMultimodalServe::publicar
     * @llmdoc Confere tudo antes da primeira cópia: prompt até o contexto, linhas de vetor até a reserva e uma fonte
     *   só, com o tamanho certo (um ID no vocabulário por linha, ou 4·1536 valores BF16 de pixel por linha fora do
     *   prefixo, com a soma das grades igual aos patches). Cópias síncronas da origem e das posições; depois a fonte
     *   `ids` materializa os vetores no fluxo nulo e a fonte `pixels` roda a torre, que escreve os vetores direto no
     *   banco da vaga a partir da linha linhas_prefixo. As linhas das imagens `prefixo` (inteiras antes da base G) ficam
     *   sem vetor: o prefill grande e o draft-prefill retomados em G não leem slot antes de G. Requisição só com
     *   imagens `prefixo` (o turno seguinte de uma conversa com imagem) não roda a torre. Termina com o dispositivo
     *   concluído.
     */
    prefill_grande::EntradaMultimodalPrefill publicar(const RequisicaoMultimodal& requisicao,
                                                     const FonteVetoresImagem& fonte) override {
        const uint32_t total=requisicao.total(), linhas=requisicao.linhas_vetores();
        if(requisicao.vazia() || !total || total>contexto_)
            throw std::runtime_error("requisição multimodal vazia ou acima do contexto da vaga");
        if(!linhas || linhas>linhasMax_) throw std::runtime_error("vetores de imagem acima de imagem_linhas_max");
        const PlanoPublicacaoVetores plano=planejar_publicacao_vetores(fonte,linhas,
            uint64_t(torre_visao::ENTRADA_PATCH),uint64_t(torre_visao::PATCHES_POR_TOKEN));
        if(plano.torre && !torre_) throw std::runtime_error("fonte pixels sem a torre de visão ligada");
        if(plano.ids) {
            if(!embedding_) throw std::runtime_error("entrada multimodal sem a tabela de embedding ligada");
            for(const int64_t id:fonte.ids)
                if(id<0 || id>=dimensoes_modelo::VOCABULARIO)
                    throw std::runtime_error("ID da fonte de vetores fora do vocabulário");
        }
        const std::vector<int32_t> origem=requisicao.origens();
        const std::vector<int32_t> rope=requisicao.posicoes_rope();
        exigir(hipMemcpy(origem_,origem.data(),origem.size()*4,hipMemcpyHostToDevice),"cópia da origem por slot");
        exigir(hipMemcpy(rope_,rope.data(),rope.size()*4,hipMemcpyHostToDevice),"cópia do M-RoPE por slot");
        if(plano.torre) {
            torre_->gerar(fonte.pixels,fonte.grades,vetores_+uint64_t(plano.linha_inicial)*dimensoes_modelo::OCULTO);
        } else if(plano.ids) {
            exigir(hipMemcpy(ids_,fonte.ids.data(),fonte.ids.size()*8,hipMemcpyHostToDevice),"cópia dos IDs da fonte");
            prefill_grande::enfileirar_vetores_de_ids(ids_,linhas,embedding_,escalaEmbedding_,vetores_,nullptr);
        }
        exigir(hipStreamSynchronize(nullptr),"conclusão da publicação");
        return {origem_,rope_,vetores_,total,linhas};
    }
};

}  // namespace megakernel::host_win
