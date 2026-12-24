/**
 * VISAO-PREFILL: lado HIP da entrada multimodal de uma vaga do lote (bancos por slot e vetores de imagem).
 *
 * Responsabilidades:
 * - reservar antes do nível quente, pela sessão, os bancos da vaga: origem do vetor por slot (I32 [contexto]), posições
 *   T, H e W do M-RoPE por slot (I32 [contexto][3]) e vetores BF16 [imagem_linhas_max][OCULTO];
 * - publicar a requisição: copiar origem e posições calculadas no HOST (RequisicaoMultimodal), rodar a torre sobre os
 *   pixels e devolver o descritor de device que o prefill grande e o draft-prefill de bloco leem.
 *
 * @package megakernel.host_win
 * @llmdoc Só existe com imagem_linhas_max (servir_lote_justaposto.h). A torre de visão (TorreVisaoServe) escreve os
 *   vetores direto no banco da vaga. A publicação roda no fluxo nulo, com o lote do decode fechado, e termina com a
 *   espera desse fluxo: o prefill que vem depois já lê bancos prontos.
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
 * @llmdoc Uma reserva contígua da sessão (mk_alocar), dividida em três regiões alinhadas a 256 B; vive até o fim do
 *   processo, como as demais reservas antes do nível quente.
 */
class PublicadorMultimodalHIP final : public PublicadorMultimodalServe {
    uint32_t contexto_=0, linhasMax_=0;
    int32_t* origem_=nullptr;
    int32_t* rope_=nullptr;
    uint16_t* vetores_=nullptr;
    TorreVisaoServe& torre_;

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
            throw std::runtime_error(std::string("multimodal input, ")+etapa+": "+hipGetErrorString(erro));
    }

public:
    /**
     * Reserva os bancos da vaga pela sessão, antes do nível quente.
     * @param sessao sessão do runtime dona da alocação (Host::s)
     * @param contexto tokens por vaga (slots da origem e do M-RoPE)
     * @param linhasMax tokens de imagem por requisição (imagem_linhas_max)
     * @param torre torre de visão comum às vagas (vive até o fim do serve)
     * @return bancos reservados
     * @throws std::runtime_error contexto ou linhas nulos, ou alocação recusada
     * @llmdoc Linha `serve reserve_multimodal_before_engram=<bytes>` no stdout, como as outras reservas da troca.
     */
    PublicadorMultimodalHIP(void* sessao,uint32_t contexto,uint32_t linhasMax,TorreVisaoServe& torre)
        : contexto_(contexto),linhasMax_(linhasMax),torre_(torre) {
        if(!contexto || !linhasMax) throw std::runtime_error("multimodal input without a context or without image rows");
        const auto alinhar=[](uint64_t bytes) { return (bytes+255)/256*256; };
        const uint64_t bytesOrigem=alinhar(uint64_t(contexto)*4), bytesRope=alinhar(uint64_t(contexto)*12),
                       bytesVetores=alinhar(uint64_t(linhasMax)*dimensoes_modelo::OCULTO*2);
        const uint64_t base=mk_alocar(sessao,bytesOrigem+bytesRope+bytesVetores);
        if(!base) throw std::runtime_error(std::string("multimodal input reservation: ")+mk_erro(sessao));
        origem_=reinterpret_cast<int32_t*>(base);
        rope_=reinterpret_cast<int32_t*>(base+bytesOrigem);
        vetores_=reinterpret_cast<uint16_t*>(base+bytesOrigem+bytesRope);
        std::printf("serve reserve_multimodal_before_engram=%llu contexto=%u rows_image=%u\n",
                    (unsigned long long)(bytesOrigem+bytesRope+bytesVetores),contexto,linhasMax);
        std::fflush(stdout);
    }

    /**
     * @copydoc PublicadorMultimodalServe::publicar
     * @llmdoc Confere tudo antes da primeira cópia: prompt até o contexto, linhas de vetor até a reserva e pixels com o
     *   tamanho certo (4·1536 valores BF16 por linha fora do prefixo, com a soma das grades igual aos patches). Cópias
     *   síncronas da origem e das posições; depois a torre escreve os vetores direto no banco da vaga a partir da linha
     *   linhas_prefixo. As linhas das imagens `prefixo` (inteiras antes da base G) ficam sem vetor: o prefill grande e o
     *   draft-prefill retomados em G não leem slot antes de G. Requisição só com imagens `prefixo` não roda a torre.
     *   Termina com o dispositivo concluído.
     */
    prefill_grande::EntradaMultimodalPrefill publicar(const RequisicaoMultimodal& requisicao,
                                                     const FonteVetoresImagem& fonte) override {
        const uint32_t total=requisicao.total(), linhas=requisicao.linhas_vetores();
        if(requisicao.vazia() || !total || total>contexto_)
            throw std::runtime_error("multimodal request empty or above the slot context");
        if(!linhas || linhas>linhasMax_) throw std::runtime_error("image vectors above imagem_linhas_max");
        const PlanoPublicacaoVetores plano=planejar_publicacao_vetores(fonte,linhas,
            uint64_t(torre_visao::ENTRADA_PATCH),uint64_t(torre_visao::PATCHES_POR_TOKEN));
        const std::vector<int32_t> origem=requisicao.origens();
        const std::vector<int32_t> rope=requisicao.posicoes_rope();
        exigir(hipMemcpy(origem_,origem.data(),origem.size()*4,hipMemcpyHostToDevice),"per-slot source copy");
        exigir(hipMemcpy(rope_,rope.data(),rope.size()*4,hipMemcpyHostToDevice),"per-slot M-RoPE copy");
        if(plano.torre) torre_.gerar(fonte.pixels,fonte.grades,vetores_+uint64_t(plano.linha_inicial)*dimensoes_modelo::OCULTO);
        exigir(hipStreamSynchronize(nullptr),"publication completion");
        return {origem_,rope_,vetores_,total,linhas};
    }
};

}  // namespace megakernel::host_win
