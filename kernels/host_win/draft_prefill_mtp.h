/**
 * Transporte HIP real das microjanelas do draft-prefill, sem staging de HC na CPU.
 *
 * Responsabilidades:
 * - conferir identidade dos quatro endereços dos caches com o draft M1;
 * - copiar HC verdadeiro do alvo por hipMemcpyDeviceToDevice;
 * - executar o programa estático exato e preservar estados entre microjanelas;
 * - enfileirar as mesmas entradas e o mesmo lançamento no stream nulo do lote, sem cerca por microjanela: um kernel
 *   de entradas por janela com HC na GPU, cópias H2D na janela de fronteira e, nas formas largas, de tokens e
 *   comprimentos.
 *
 * @package megakernel.host_win
 * @llmdoc O resíduo alvo F32[M,10240] permanece propriedade do CicloPrefill F2.
 *   Somente a fronteira entre blocos recebe anterior HOST por cópia H2D. Além do
 *   programa, só o kernel de entradas da sessão (cópia de bits); não há cabeça
 *   draft, leitura do target inteiro na CPU ou recomputação.
 */
#pragma once
#include <hip/hip_runtime_api.h>
#include <string>
#include "planejamento_draft_prefill.h"

namespace megakernel::host_win {
/**
 * Adaptador HIP sobre ExecutorServe real e o prefixo gerado pela F6, síncrono ou em lote.
 * @tparam Executor executor com escrever/executar síncronos e enfileirar_escrita/enfileirar_execucao/
 *   enfileirar_execucao_com_entradas do serve
 * @llmdoc Não aloca, zera ou libera estados. O dono de sessão retém executor,
 *   bancos e resíduos até o término; uma exceção não autoriza reusar a sessão.
 */
template<class Executor>
class AdaptadorDraftPrefillHIP final:public ExecutorDraftPrefillMTP {
    LigacoesDraftPrefillMTP ligacoes_;
    AdaptadorRedraftMTP<Executor> adaptador_;
public:
    /**
     * Liga uma forma exata já alocada e compartilhada com o draft de referência.
     * @tparam Ligacoes coleção de registros Ligacao
     * @param ligacoes manifesto do prefixo de estado
     * @param executor ExecutorServe HIP do prefixo
     * @param enderecos endereços do prefixo por buffer
     * @param ligacoes_m1 manifesto do draft M1 completo preservado
     * @param enderecos_m1 endereços do draft M1 completo por buffer
     * @param linhas M exato (forma_draft_prefill_valida: 1..8 ou forma larga)
     * @param tabela tabela HOST idêntica à usada no draft M1
     * @param vocabulario limite exclusivo do vocabulário original
     * @return adaptador pronto, sem ter lançado nem zerado cache
     * @throws std::runtime_error manifesto, endereço ou forma recusado
     * @llmdoc Pesos podem ser os mesmos bancos do modelo, mas bindings distintos
     *   dentro deste prefixo não podem sobrepor. A tabela é escrita uma vez.
     */
    template<class Ligacoes>
    AdaptadorDraftPrefillHIP(const Ligacoes& ligacoes,Executor& executor,
                            const std::vector<uint64_t>& enderecos,const Ligacoes& ligacoes_m1,
                            const std::vector<uint64_t>& enderecos_m1,uint32_t linhas,
                            const std::vector<int32_t>& tabela,int64_t vocabulario,uint32_t paginasPool=0,
                            bool kvFp8=false)
        :ligacoes_(conferir_ligacoes_draft_prefill(ligacoes,enderecos,ligacoes_m1,enderecos_m1,paginasPool,kvFp8)),
         adaptador_(ligacoes,executor,linhas,tabela,vocabulario) {}

    /**
     * Transporta bits de HC real e executa uma janela até a GPU concluir.
     * @param tokens IDs originais da microjanela
     * @param comprimentos posições anteriores ao deslocamento RoPE +1
     * @param fonte exatamente uma origem HOST ou GPU
     * @return void
     * @throws std::runtime_error fonte/alias inválido, erro HIP ou do executor
     * @llmdoc Recusa HC alvo sobreposto a qualquer binding do prefixo, inclusive
     *   pesos, antes de escrever tokens. Conclui a cópia no stream nulo antes
     *   de executar, mesmo que o replay use outro stream não bloqueante.
     */
    void executar(const std::vector<int32_t>& tokens,const std::vector<int32_t>& comprimentos,
                  const FonteResiduoDraftMTP& fonte) override {
        const auto bytes=conferir_fonte(uint32_t(std::min<size_t>(tokens.size(),UINT32_MAX)),fonte);
        adaptador_.executar_com_transporte(tokens,comprimentos,[&](uint32_t buffer,uint64_t quantidade) {
            if(buffer!=ligacoes_.buffer_residuos || quantidade!=bytes)
                throw std::runtime_error("mismatched draft-prefill HC destination/size");
            const void* origem=fonte.dispositivo ? reinterpret_cast<const void*>(fonte.dispositivo) : fonte.hospedeiro;
            const auto erro=hipMemcpy(reinterpret_cast<void*>(ligacoes_.endereco_residuos),origem,size_t(bytes),
                                      fonte.dispositivo ? hipMemcpyDeviceToDevice : hipMemcpyHostToDevice);
            if(erro!=hipSuccess) throw std::runtime_error("hipMemcpy(HC draft-prefill): "+std::string(hipGetErrorString(erro)));
            const auto termino=hipStreamSynchronize(nullptr);
            if(termino!=hipSuccess) throw std::runtime_error("complete draft-prefill HC copy: "+std::string(hipGetErrorString(termino)));
        });
    }

    /**
     * @copydoc ExecutorDraftPrefillMTP::enfileirar
     * @llmdoc Fonte GPU (todas as janelas menos a da fronteira): HC gravado por um kernel de entradas no stream nulo
     *   do lote, antes do grafo (AdaptadorRedraftMTP::enfileirar_com_copia); tokens e comprimentos nos argumentos
     *   desse kernel até M8 e, nas formas largas, por duas cópias H2D da memória fixada do lote antes dele. Fonte HOST
     *   (fronteira, uma janela M1 por bloco): três cópias H2D da memória fixada do lote por enfileirar_com_transporte.
     *   Nos dois casos a ordem do stream substitui a espera do caminho síncrono e as conferências de alias são as do
     *   executar.
     */
    void enfileirar(const int32_t* tokens,const int32_t* comprimentos,uint32_t quantidade,
                    const FonteResiduoDraftMTP& fonte) override {
        const auto bytes=conferir_fonte(quantidade,fonte);
        if(fonte.dispositivo) {
            if(adaptador_.buffer_residuos()!=ligacoes_.buffer_residuos)
                throw std::runtime_error("mismatched draft-prefill HC destination");
            adaptador_.enfileirar_com_copia(tokens,comprimentos,quantidade,fonte.dispositivo);
            return;
        }
        adaptador_.enfileirar_com_transporte(tokens,comprimentos,quantidade,[&](uint32_t buffer,uint64_t transportados) {
            if(buffer!=ligacoes_.buffer_residuos || transportados!=bytes)
                throw std::runtime_error("mismatched draft-prefill HC destination/size");
            const auto erro=hipMemcpyAsync(reinterpret_cast<void*>(ligacoes_.endereco_residuos),fonte.hospedeiro,
                                           size_t(bytes),hipMemcpyHostToDevice,nullptr);
            if(erro!=hipSuccess) throw std::runtime_error("hipMemcpyAsync(HC draft-prefill): "+std::string(hipGetErrorString(erro)));
        });
    }

private:
    /**
     * Confere a fonte HC de uma microjanela contra a forma e os bindings do prefixo.
     * @param quantidade M da microjanela
     * @param fonte exatamente uma origem HOST ou GPU
     * @return uint64_t bytes F32[M,10240] a transportar
     * @throws std::runtime_error fonte dupla/ausente, M fora de forma_draft_prefill_valida, faixa inválida ou HC
     *   sobreposto ao prefixo
     * @llmdoc Só metadados HOST, antes de qualquer escrita; compartilhada pelos caminhos síncrono e enfileirado.
     */
    uint64_t conferir_fonte(uint32_t quantidade,const FonteResiduoDraftMTP& fonte) const {
        if(bool(fonte.dispositivo)==bool(fonte.hospedeiro))
            throw std::runtime_error("draft-prefill requires exactly one HC source");
        if(!forma_draft_prefill_valida(quantidade))
            throw std::runtime_error("draft-prefill window outside 1..8 and the wide shapes");
        const auto bytes=uint64_t(quantidade)*REDRAFT_LARGURA_HIDDEN*sizeof(float);
        if(fonte.dispositivo) {
            conferir_faixa_draft_prefill(fonte.dispositivo,bytes);
            for(const auto& faixa:ligacoes_.faixas)
                if(sobrepoe_draft_prefill({fonte.dispositivo,bytes},faixa))
                    throw std::runtime_error("target HC overlaps the draft-prefill prefix");
        }
        return bytes;
    }
};
} // namespace megakernel::host_win
