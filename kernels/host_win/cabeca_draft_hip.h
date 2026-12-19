/**
 * Carregamento e execução da cabeça draft explícita de 32768 IDs do porte gfx1151.
 *
 * Responsabilidades:
 * - ler o mapa de IDs com o tamanho que as cópias para a GPU usam (o SHA-256 do mapa só é calculado como registro; o
 *   manifesto da seleção não é lido);
 * - reservar via callback do host os bancos compactos antes do Engram;
 * - compactar as linhas da seleção a partir dos bancos completos, sem reler a cópia, e executar a cabeça com tempo HIP
 *   real.
 *
 * @package megakernel.host_win
 * @llmdoc Não libera bancos: o host mantém sua posse pela sessão. Stream/eventos são
 *   próprios. A construção não lança trabalho de modelo; preparo e execução só rodam
 *   quando o integrador chama os métodos. Sem fallback, requantização ou mudança do alvo.
 */
#pragma once
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <functional>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>
#include "../native/gfx1151/dimensoes_modelo.h"

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <bcrypt.h>
#pragma comment(lib,"bcrypt.lib")
#else
#include <openssl/evp.h>
#endif

#if defined(__HIPCC__) || defined(__HIP__)
#include "../native/gfx1151/draft_mtp/cabeca_podada.h"
#endif

namespace megakernel::host_win {

/**
 * Lê um arquivo pequeno de preparo, recusando tamanho inválido/truncamento.
 * @param caminho arquivo existente
 * @param limite máximo de bytes aceito
 * @return bytes integrais do arquivo
 * @throws std::runtime_error leitura/tamanho inválido
 * @llmdoc O limite é o tamanho do banco que vai receber o mapa: arquivo maior estouraria a cópia.
 */
inline std::vector<uint8_t> ler_arquivo_cabeca(const std::filesystem::path& caminho,uint64_t limite) {
    std::ifstream arquivo(caminho,std::ios::binary|std::ios::ate);
    if(!arquivo) throw std::runtime_error("cabeça draft: arquivo ausente ou ilegível");
    const auto tamanho=arquivo.tellg();
    if(tamanho<=0 || uint64_t(tamanho)>limite)
        throw std::runtime_error("cabeça draft: tamanho de arquivo inválido");
    std::vector<uint8_t> dados(static_cast<size_t>(tamanho));
    arquivo.seekg(0);
    arquivo.read(reinterpret_cast<char*>(dados.data()),std::streamsize(dados.size()));
    if(!arquivo || arquivo.gcount()!=std::streamsize(dados.size()))
        throw std::runtime_error("cabeça draft: leitura truncada");
    return dados;
}

/**
 * Calcula SHA-256 com a biblioteca criptográfica existente da plataforma.
 * @param dados bytes exatos do mapa
 * @return SHA-256 hexadecimal minúsculo
 * @throws std::runtime_error biblioteca recusou calcular o hash
 * @llmdoc Windows usa BCrypt/bcrypt.lib; prova CPU Linux usa OpenSSL EVP existente.
 *   O hash é só registro nas linhas do log: não é comparado com nenhum valor esperado.
 */
inline std::string calcular_SHA256_cabeca(const std::vector<uint8_t>& dados) {
    std::array<uint8_t,32> resumo{};
#ifdef _WIN32
    BCRYPT_ALG_HANDLE algoritmo=nullptr;
    const NTSTATUS abertura=BCryptOpenAlgorithmProvider(&algoritmo,BCRYPT_SHA256_ALGORITHM,nullptr,0);
    if(abertura<0 || !algoritmo) throw std::runtime_error("cabeça draft: BCrypt não abriu SHA256");
    const NTSTATUS resultado=BCryptHash(algoritmo,nullptr,0,
        const_cast<PUCHAR>(reinterpret_cast<const UCHAR*>(dados.data())),ULONG(dados.size()),
        reinterpret_cast<PUCHAR>(resumo.data()),ULONG(resumo.size()));
    const NTSTATUS fechamento=BCryptCloseAlgorithmProvider(algoritmo,0);
    if(resultado<0 || fechamento<0) throw std::runtime_error("cabeça draft: BCrypt recusou SHA256");
#else
    unsigned int quantidade=0;
    if(EVP_Digest(dados.data(),dados.size(),resumo.data(),&quantidade,EVP_sha256(),nullptr)!=1 || quantidade!=32)
        throw std::runtime_error("cabeça draft: OpenSSL recusou SHA256");
#endif
    constexpr char hexadecimal[]="0123456789abcdef";
    std::string texto;
    texto.reserve(64);
    for(const auto valor:resumo) { texto+=hexadecimal[valor>>4];texto+=hexadecimal[valor&15]; }
    return texto;
}

/**
 * Seleção HOST validada antes de qualquer reserva ou lançamento de modelo.
 * @llmdoc IDs originais crescentes; a string SHA corresponde aos bytes I32LE exatos.
 */
struct SelecaoCabecaDraft {
    std::vector<int32_t> ids;
    std::string SHA256;
};

/**
 * Lê o mapa de IDs da cabeça draft.
 * @param caminho_ids mapa I32LE[capacidade]
 * @param capacidade linhas do banco do mapa que o chamador reservou: 32768 na cabeça draft avulsa ou o N da seleção
 *   dos drafts unidos (49152/65536)
 * @return seleção pronta para reserva/cópia
 * @throws std::runtime_error arquivo ausente ou ilegível, mapa de tamanho diferente de capacidade × 4 (estouro nas
 *   cópias), ID além das linhas físicas da cabeça ou mapa fora de ordem
 * @llmdoc O tamanho do mapa tem de ser capacidade × 4 porque as cópias para a GPU leem exatamente esse número de bytes
 *   do vetor (maior estoura o banco, menor estoura o vetor). ID a partir de dimensoes_modelo::VOCABULARIO apontaria
 *   linha fora do banco de pesos da cabeça. A ordem crescente sem repetição é a do desempate pelo menor ID. O manifesto
 *   da seleção não é lido (a opção draft_selecao_manifesto do host só vai ao log). O SHA-256 do mapa é calculado só
 *   como registro (linhas `draft cabeca=… SHA256=…`).
 */
inline SelecaoCabecaDraft carregar_selecao_cabeca_draft(const std::filesystem::path& caminho_ids,
                                                       uint64_t capacidade=32768) {
    const auto dados=ler_arquivo_cabeca(caminho_ids,capacidade*4);
    if(dados.size()!=capacidade*4)
        throw std::runtime_error("cabeça draft: mapa com "+std::to_string(dados.size())+" bytes; as cópias leem "+
                                 std::to_string(capacidade*4)+" (estouro)");
    SelecaoCabecaDraft selecao;
    selecao.SHA256=calcular_SHA256_cabeca(dados);
    selecao.ids.reserve(capacidade);
    for(size_t indice=0;indice<dados.size();indice+=4) {
        const uint32_t identificador=uint32_t(dados[indice]) | (uint32_t(dados[indice+1])<<8) |
            (uint32_t(dados[indice+2])<<16) | (uint32_t(dados[indice+3])<<24);
        if(identificador>=uint32_t(dimensoes_modelo::VOCABULARIO))
            throw std::runtime_error("cabeça draft: ID além das linhas físicas da cabeça");
        if(!selecao.ids.empty() && identificador<=uint32_t(selecao.ids.back()))
            throw std::runtime_error("cabeça draft: ID repetido ou fora de ordem");
        selecao.ids.push_back(int32_t(identificador));
    }
    return selecao;
}

#if defined(__HIPCC__) || defined(__HIP__)
/**
 * Confere o resultado imediato de uma chamada HIP.
 * @param resultado código HIP
 * @param operacao descrição da operação
 * @return void
 * @throws std::runtime_error resultado diferente de hipSuccess
 * @llmdoc Nenhum erro vira token substituto ou tempo inventado.
 */
inline void exigir_HIP_cabeca(hipError_t resultado,const char* operacao) {
    if(resultado!=hipSuccess)
        throw std::runtime_error(std::string("cabeça draft: ")+operacao+": "+hipGetErrorString(resultado));
}

/**
 * Wrapper da cabeça podada que mantém separadas posse do HOST e conclusão HIP.
 * @llmdoc Construir antes do Engram; preparar após carregar os bancos completos.
 *   executar exige produtor da ativação concluído e saída exclusiva. Não há alocação
 *   de device na execução. Falha sem conclusão comprovada preserva recursos/entradas
 *   HOST: não destrói stream/eventos nem libera bancos ainda potencialmente usados.
 */
class CabecaDraftHIP {
    /**
     * Recursos próprios e entradas HOST cuja vida cobre a última operação HIP.
     * @llmdoc Os endereços dos bancos continuam pertencendo ao callback/host.
     */
    struct Estado {
        SelecaoCabecaDraft selecao;
        hipStream_t fluxo=nullptr;
        hipEvent_t inicio=nullptr,fim=nullptr;
        bool pendente=false,preparado=false,falhou=false;
        uint32_t blocos=80;
        uint64_t pesos=0,escalas=0,mapa=0,parciais=0,ticket=0,resultado=0,erro=0;
        uint64_t pesos_originais=0,escalas_originais=0;
        uint32_t erro_HOST=0;
        std::vector<std::pair<uint64_t,uint64_t>> reservas;
        /**
         * Encerra somente recursos próprios já quiescentes.
         * @return void
         * @throws Nenhuma exceção
         * @llmdoc CabecaDraftHIP retém o Estado se houver trabalho pendente; este
         *   destrutor nunca é usado como mecanismo de cancelamento ou término.
         */
        ~Estado() {
            if(fim) hipEventDestroy(fim);
            if(inicio) hipEventDestroy(inicio);
            if(fluxo) hipStreamDestroy(fluxo);
        }
    };
    std::unique_ptr<Estado> estado_;

    /**
     * Confere disponibilidade antes de enfileirar uma operação nova.
     * @return Estado& estado exclusivo
     * @throws std::runtime_error wrapper falhou ou tem trabalho sem conclusão comprovada
     * @llmdoc Não tenta reset, retry ou reutilização de storage após falha.
     */
    Estado& disponivel() {
        if(!estado_ || estado_->falhou || estado_->pendente)
            throw std::runtime_error("cabeça draft: estado indisponível após falha/trabalho pendente");
        return *estado_;
    }

    /**
     * Confere um intervalo de device sem overflow.
     * @param endereco início do intervalo
     * @param quantidade quantidade de bytes
     * @return void
     * @throws std::runtime_error endereço nulo, desalinhado ou intervalo fora de U64
     * @llmdoc O contrato de alocar do host usa alinhamento256, também adequado a F32/I32.
     */
    static void conferir_intervalo(uint64_t endereco,uint64_t quantidade) {
        if(!endereco || endereco%4 || !quantidade || quantidade>std::numeric_limits<uint64_t>::max()-endereco)
            throw std::runtime_error("cabeça draft: intervalo de device inválido");
    }

    /**
     * Confere que uma fonte/saída não coincide com bancos próprios.
     * @param endereco intervalo externo
     * @param quantidade bytes do intervalo
     * @return void
     * @throws std::runtime_error sobreposição com algum banco compacto
     * @llmdoc Não permite compactar sobre o banco completo alvo/referência.
     */
    void conferir_sem_alias(uint64_t endereco,uint64_t quantidade) const {
        conferir_intervalo(endereco,quantidade);
        for(const auto& reserva:estado_->reservas)
            if(endereco<reserva.first+reserva.second && reserva.first<endereco+quantidade)
                throw std::runtime_error("cabeça draft: alias entre origem/saída e reserva compacta");
    }

public:
    /**
     * Lê a seleção e reserva todos os bancos e recursos próprios antes do Engram.
     * @param caminho_ids arquivo I32LE[32768]
     * @param alocar callback que retorna endereço device U64, posse mantida no host
     * @param blocos grade da cabeça, padrão80, intervalo1..65535
     * @return objeto pronto para preparar, ainda sem lançar modelo
     * @throws std::runtime_error seleção/reserva/recurso HIP inválido
     * @llmdoc O callback é chamado somente aqui. Nenhum banco é liberado pelo wrapper,
     *   inclusive numa falha de construção; a sessão HOST conserva a posse das reservas.
     */
    CabecaDraftHIP(const std::filesystem::path& caminho_ids,const std::function<uint64_t(uint64_t)>& alocar,
                  uint32_t blocos=80)
        :estado_(std::make_unique<Estado>()) {
        if(!alocar || !blocos || blocos>65535)
            throw std::runtime_error("cabeça draft: callback/grade inválido");
        auto& estado=*estado_;
        estado.selecao=carregar_selecao_cabeca_draft(caminho_ids);
        draft_podado::validar_selecao(estado.selecao.ids,dimensoes_modelo::VOCABULARIO);
        estado.blocos=blocos;
        exigir_HIP_cabeca(hipStreamCreateWithFlags(&estado.fluxo,hipStreamNonBlocking),"criar stream");
        exigir_HIP_cabeca(hipEventCreate(&estado.inicio),"criar evento inicial");
        exigir_HIP_cabeca(hipEventCreate(&estado.fim),"criar evento final");
        const std::array<uint64_t,7> tamanhos={32768ull*dimensoes_modelo::OCULTO,32768ull*4,32768ull*4,
            uint64_t(blocos)*sizeof(f3s::ResultadoCabeca),sizeof(unsigned int),sizeof(f3s::ResultadoCabeca),4};
        std::array<uint64_t*,7> destinos={&estado.pesos,&estado.escalas,&estado.mapa,&estado.parciais,
            &estado.ticket,&estado.resultado,&estado.erro};
        for(size_t indice=0;indice<tamanhos.size();++indice) {
            const uint64_t endereco=alocar(tamanhos[indice]);
            conferir_intervalo(endereco,tamanhos[indice]);
            conferir_sem_alias(endereco,tamanhos[indice]);
            estado.reservas.emplace_back(endereco,tamanhos[indice]);
            *destinos[indice]=endereco;
        }
    }

    /**
     * Proíbe copiar um wrapper que possui stream/eventos exclusivos.
     * @param outro wrapper existente
     * @return operação indisponível
     * @throws Não aplicável: operação excluída em compilação
     * @llmdoc O host mantém uma instância pela sessão; não há posse duplicada.
     */
    CabecaDraftHIP(const CabecaDraftHIP& outro)=delete;
    /**
     * Proíbe atribuição que substituiria recursos potencialmente vivos.
     * @param outro wrapper existente
     * @return operação indisponível
     * @throws Não aplicável: operação excluída em compilação
     * @llmdoc Não implementa descarte ou cancelamento implícito.
     */
    CabecaDraftHIP& operator=(const CabecaDraftHIP& outro)=delete;

    /**
     * Encerra recursos próprios somente após conclusão conhecida.
     * @return void
     * @throws Nenhuma exceção
     * @llmdoc Em falha com pendência, retém também as entradas HOST no heap e avisa;
     *   não presume que timeout/erro destrói trabalho nem libera bancos do host.
     */
    ~CabecaDraftHIP() {
        if(estado_ && estado_->pendente) {
            std::fprintf(stderr,"cabeça draft: recursos preservados, conclusão HIP não comprovada\n");
            (void)estado_.release();
        }
    }

    /**
     * Copia as linhas/escalas reais da seleção sem requantizar.
     * @param pesos_completos endereço global.lm_head.peso INT8[248320,2560]
     * @param escalas_completas endereço global.lm_head.escala F32[248320]
     * @return void
     * @throws std::runtime_error HIP/alias ou wrapper já preparado
     * @llmdoc Origens e ativação não são alteradas. O caller conclui a carga dos
     *   pesos antes desta chamada; o stream próprio ordena copiar mapa→compactar e o
     *   preparo termina no hipStreamSynchronize. A cópia não é relida nem conferida.
     */
    void preparar_com_pesos(uint64_t pesos_completos,uint64_t escalas_completas) {
        auto& estado=disponivel();
        if(estado.preparado) throw std::runtime_error("cabeça draft: preparo duplicado");
        conferir_sem_alias(pesos_completos,uint64_t(dimensoes_modelo::VOCABULARIO)*dimensoes_modelo::OCULTO);
        conferir_sem_alias(escalas_completas,uint64_t(dimensoes_modelo::VOCABULARIO)*4);
        estado.pesos_originais=pesos_completos;
        estado.escalas_originais=escalas_completas;
        try {
            estado.pendente=true;
            exigir_HIP_cabeca(hipMemcpyAsync(reinterpret_cast<void*>(estado.mapa),estado.selecao.ids.data(),
                32768ull*4,hipMemcpyHostToDevice,estado.fluxo),"copiar mapa");
            hipLaunchKernelGGL(draft_podado::preparar_pesos,dim3(estado.blocos),dim3(256),0,estado.fluxo,
                reinterpret_cast<const uint8_t*>(pesos_completos),reinterpret_cast<const float*>(escalas_completas),
                reinterpret_cast<const int32_t*>(estado.mapa),reinterpret_cast<uint8_t*>(estado.pesos),
                reinterpret_cast<float*>(estado.escalas));
            exigir_HIP_cabeca(hipGetLastError(),"lançar compactação");
            exigir_HIP_cabeca(hipStreamSynchronize(estado.fluxo),"concluir preparo");
            estado.pendente=false;
            estado.preparado=true;
        } catch(...) { estado.falhou=true;throw; }
    }

    /**
     * Executa argmax restrito/remapeamento e devolve tempo real dos eventos HIP.
     * @param ativacao_BF16 endereço BF16[1,2560] do mixer final, produtor já concluído
     * @param saida_ID_original endereço exclusivo I32[1] para ID original remapeado
     * @return double milissegundos HIP entre eventos, incluindo zeragens da chamada
     * @throws std::runtime_error preparo ausente, HIP/alias/resultado inválido
     * @llmdoc Não aplica RMS extra. Não aloca device. Retorna somente após fim do
     *   stream/cópia de erro comprovados; evento não mede argmax full ou tempo end-to-end.
     */
    double executar(uint64_t ativacao_BF16,uint64_t saida_ID_original) {
        auto& estado=disponivel();
        if(!estado.preparado) throw std::runtime_error("cabeça draft: execução antes de preparar");
        conferir_sem_alias(ativacao_BF16,uint64_t(dimensoes_modelo::OCULTO)*2);
        conferir_sem_alias(saida_ID_original,4);
        if((saida_ID_original<estado.pesos_originais+uint64_t(dimensoes_modelo::VOCABULARIO)*dimensoes_modelo::OCULTO &&
            estado.pesos_originais<saida_ID_original+4) ||
           (saida_ID_original<estado.escalas_originais+uint64_t(dimensoes_modelo::VOCABULARIO)*4 &&
            estado.escalas_originais<saida_ID_original+4))
            throw std::runtime_error("cabeça draft: saída sobre banco original completo");
        if(ativacao_BF16<saida_ID_original+4 && saida_ID_original<ativacao_BF16+uint64_t(dimensoes_modelo::OCULTO)*2)
            throw std::runtime_error("cabeça draft: alias ativação/saída");
        try {
            estado.pendente=true;
            exigir_HIP_cabeca(hipEventRecord(estado.inicio,estado.fluxo),"registrar início");
            draft_podado::lancar_cabeca(reinterpret_cast<const uint8_t*>(estado.pesos),
                reinterpret_cast<const float*>(estado.escalas),reinterpret_cast<const uint16_t*>(ativacao_BF16),
                reinterpret_cast<const int32_t*>(estado.mapa),reinterpret_cast<f3s::ResultadoCabeca*>(estado.parciais),
                reinterpret_cast<unsigned int*>(estado.ticket),reinterpret_cast<f3s::ResultadoCabeca*>(estado.resultado),
                reinterpret_cast<int32_t*>(saida_ID_original),reinterpret_cast<uint32_t*>(estado.erro),
                estado.blocos,estado.fluxo);
            exigir_HIP_cabeca(hipEventRecord(estado.fim,estado.fluxo),"registrar fim");
            exigir_HIP_cabeca(hipMemcpyAsync(&estado.erro_HOST,reinterpret_cast<const void*>(estado.erro),4,
                hipMemcpyDeviceToHost,estado.fluxo),"copiar erro da cabeça");
            exigir_HIP_cabeca(hipStreamSynchronize(estado.fluxo),"concluir cabeça e cópia de erro");
            estado.pendente=false;
            if(estado.erro_HOST) throw std::runtime_error("cabeça draft: remapeamento retornou ID inválido");
            float tempo=0;
            exigir_HIP_cabeca(hipEventElapsedTime(&tempo,estado.inicio,estado.fim),"ler tempo HIP");
            if(!std::isfinite(tempo) || tempo<0) throw std::runtime_error("cabeça draft: tempo HIP inválido");
            return double(tempo);
        } catch(...) { estado.falhou=true;throw; }
    }

    /**
     * Informa se o host precisa conservar a sessão por falta de quiescência comprovada.
     * @return bool true enquanto algum trabalho enfileirado não teve conclusão confirmada
     * @throws Nenhuma exceção
     * @llmdoc Consultar no catch antes de liberar o owner/session do host. False não
     *   mascara a exceção original: só informa que os bancos já não têm trabalho pendente.
     */
    bool tem_trabalho_pendente() const noexcept { return estado_ && estado_->pendente; }

    /**
     * SHA-256 do mapa carregado, para o log.
     * @return const std::string& SHA-256 dos bytes do mapa lido
     * @throws Nenhuma exceção em uma instância construída
     * @llmdoc Só registro: o valor não foi comparado com nada e não prova proveniência.
     */
    const std::string& SHA256_selecao() const { return estado_->selecao.SHA256; }
};
#endif
}  // namespace megakernel::host_win
