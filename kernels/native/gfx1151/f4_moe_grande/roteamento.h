/**
 * Agrupamento GPU estável de rotas MoE sem limite de máscara de 64 tokens.
 *
 * Responsabilidades: contar por ladrilho, construir CSR, dispersar coeficientes
 * e emitir faixas; conservar a ordem inteira token/especialista da referência;
 * preservar testemunhos por classe somente no ramo diagnóstico inválido;
 * resumir entrada BF16 e logits F32 do vencedor após a cauda, antes do reúso;
 * materializar duas fronteiras GPU de HC_MoE3 somente nos modos HC explícitos;
 * observar entradas/saídas da norma fundida e seu peso compartilhado no modo norma;
 * observar entrada por cabeça e escala antes da projeção QSA3 no modo projeção;
 * associar publicações locais por cabeça aos mesmos vencedoresCAS históricos;
 * classificar fontes F32 por bits e associar brackets próprios sem novo CAS;
 * observar P0/P1 da projeção de entrada e associar produtores507 aos mesmos CAS,
 * conservando estados independentes e ausência fora de camada3/p0/M2048.
 * HC da atenção516 resume fontes simultâneas antesHC_CIMA e associa o tail aos mesmosCAS.
 * Publicador532 relê somente o elemento testemunhado e observa percurso/contadores
 * do mesmo HCbaixo, após admissão de endereços e extensões reais.
 * Contagem sem registrador diagnóstico e prefixos/faixas num único lançamento paralelo, com os mesmos inteiros
 * da CSR. Executor de prefill M8B: faixas por segmento de tokens, com o bit pequeno decidido pela contagem do
 * especialista no segmento.
 * @package megakernel.native.gfx1151.f4_moe_grande
 * @llmdoc Kernels em sequência no mesmo stream, sem espera entre CTAs. Atômicos
 *   operam somente sobre inteiros (histograma, máscaras e código de erro).
 */
#pragma once
#include <hip/hip_runtime.h>
#include "interface.h"
#include "../dimensoes_modelo.h"

namespace moe_grande {
enum Erro : uint32_t { ID_INVALIDO = 1, ID_REPETIDO = 2, PESO_INVALIDO = 4, CAPACIDADE_INVALIDA = 8 };

/**
 * Resume um vetor BF16 ou F32 na fronteira GPU contratada pelo chamador.
 * @tparam T uint16_t para bits BF16 ou float para F32
 * @param origem vetor vivo, admitido pelo HOST com capacidade explícita
 * @param elementos quantidade contratada do vetor
 * @return ResumoNaoFinitosMOE presença, contagem e primeiro índice/bits não finitos
 * @throws Nenhuma; não aloca, espera ou modifica a origem.
 * @llmdoc Classifica expoentes por bits crus sem recomputar a aritmética. O laço
 *   crescente escolhe o menor índice apenas deste vetor. Não mede os operandos
 *   originalmente consumidos nem exclui corrupção transitória anterior.
 */
template<class T>
__device__ inline ResumoNaoFinitosMOE resumir_nao_finitos(const T* origem, uint32_t elementos) {
    static_assert(sizeof(T) == 2 || sizeof(T) == 4, "resumo admite BF16 ou F32");
    ResumoNaoFinitosMOE resumo{1u, elementos, 0u, elementos, 0u};
    for (uint32_t indice = 0; indice < elementos; ++indice) {
        uint32_t bits, mascara;
        if constexpr (sizeof(T) == 2) {
            bits = origem[indice]; mascara = 0x7f80u;
        } else {
            bits = __float_as_uint(origem[indice]); mascara = 0x7f800000u;
        }
        if ((bits & mascara) == mascara) {
            if (!resumo.naoFinitos) { resumo.primeiroIndice = indice; resumo.primeirosBits = bits; }
            ++resumo.naoFinitos;
        }
    }
    return resumo;
}

/** Compara campos contratuais, sem comparar padding ou valores do modelo.
 * @param a identidade publicada pela GPU ou esperada pelo HOST
 * @param b identidade real da chamada ativa
 * @return bool igualdade de todos os campos, inclusive contexto e camada
 * @throws Nenhuma; somente comparações inteiras.
 * @llmdoc Usada antes da publicação posterior, no vencedorCAS e após a cerca HOST.
 */
__host__ __device__ inline bool mesma_identidade_HC(const IdentidadeHCMOE& a, const IdentidadeHCMOE& b) {
    return a.chamada == b.chamada && a.requisicao == b.requisicao && a.posicao == b.posicao &&
        a.contextoAnterior == b.contextoAnterior && a.contextoUltimo == b.contextoUltimo &&
        a.tokens == b.tokens && a.camada == b.camada;
}

/** Confere estado e identidade de uma publicação local sem ler floats.
 * @param registro publicação própria da cabeça/token, em tabela ou testemunho
 * @param esperada identidade completa da chamada ativa
 * @param tokenGlobal token escolhido pelo CAS ou esperado pelo consumidor
 * @param cabeca cabeça de0a23 esperada, não inferida do payload
 * @return bool mesma chamada/token/cabeça/janela e estado2
 * @throws Nenhuma; compara somente inteiros, sem aceitar ausência como finitude.
 * @llmdoc Janela64 é contrato explícito deste modo, validado contra o executor.
 * Subtrações só ocorrem após bounds; não anuncia conclusão de outras CTAs.
 */
__host__ __device__ inline bool mesma_publicacao_local_QSA(const RegistroPublicacaoLocalQSAHCMOE& registro,
    const IdentidadeHCMOE& esperada, uint32_t tokenGlobal, uint32_t cabeca) {
    if (tokenGlobal >= esperada.tokens || esperada.tokens > TOKENS_MAXIMOS_HC_MOE ||
        cabeca >= CABECAS_PROJECAO_QSA_MOE) return false;
    const uint32_t janela = tokenGlobal / TOKENS_JANELA_PUBLICACAO_QSA_MOE;
    const uint32_t inicio = janela * TOKENS_JANELA_PUBLICACAO_QSA_MOE;
    const uint32_t restantes = esperada.tokens - inicio;
    const uint32_t linhas = restantes < TOKENS_JANELA_PUBLICACAO_QSA_MOE ? restantes : TOKENS_JANELA_PUBLICACAO_QSA_MOE;
    return registro.estado == 2 && mesma_identidade_HC(registro.identidade,esperada) &&
        registro.tokenGlobal == tokenGlobal && registro.cabeca == cabeca && registro.janela == janela &&
        registro.inicioJanela == inicio && registro.linhasJanela == linhas &&
        registro.tokenLocal == tokenGlobal - inicio && registro.tokenLocal < linhas;
}

/** Classifica um padrão F32 por inteiros, sem inferir causa.
 * @param bits representação F32 crua
 * @return uint32_t classe exclusiva de NaN, infinito, zero ou finito com sinal
 * @throws Nenhuma; não converte os bits em float.
 * @llmdoc Zero negativo continua zero, não denominador negativo finito.
 * Usar classe NF do gate não significa que sigmoid tenha saída inválida. */
__host__ __device__ inline uint32_t classificar_bits_fonte_QSA(uint32_t bits) {
    const uint32_t modulo = bits & 0x7fffffffu;
    if (modulo > 0x7f800000u) return FONTE_NAN_QSA;
    if (modulo == 0x7f800000u)
        return bits & 0x80000000u ? FONTE_INFINITO_NEGATIVO_QSA : FONTE_INFINITO_POSITIVO_QSA;
    if (!modulo) return FONTE_ZERO_QSA;
    return bits & 0x80000000u ? FONTE_NEGATIVA_FINITA_QSA : FONTE_FINITA_QSA;
}

/** Resume as classes NF de um vetor F32 vivo, em ordem crescente.
 * @param origem fonte device com capacidade admitida antes do lançamento
 * @param elementos quantidade contratada, sem incluir partes inativas
 * @return ResumoClassesF32QSAHCMOE contagens e primeiro índice/bits crus
 * @throws Nenhuma; não modifica fontes ou calcula reduções FP.
 * @llmdoc Varredura sequencial somente da thread0 do wrapper diagnóstico.
 * Observa memória, não os operandos originalmente carregados pela primitiva. */
__device__ inline ResumoClassesF32QSAHCMOE resumir_classes_fontes_QSA(const float* origem, uint32_t elementos) {
    ResumoClassesF32QSAHCMOE resumo{};
    resumo.presente = 1; resumo.elementos = elementos; resumo.primeiroIndice = elementos;
    for (uint32_t indice = 0; indice < elementos; ++indice) {
        const uint32_t bits = __float_as_uint(origem[indice]);
        const uint32_t classe = classificar_bits_fonte_QSA(bits);
        if (classe == FONTE_NAN_QSA || classe == FONTE_INFINITO_POSITIVO_QSA || classe == FONTE_INFINITO_NEGATIVO_QSA) {
            if (resumo.primeiroIndice == elementos) { resumo.primeiroIndice = indice; resumo.primeirosBits = bits; }
            resumo.quantidadeNaN += classe == FONTE_NAN_QSA;
            resumo.infinitosPositivos += classe == FONTE_INFINITO_POSITIVO_QSA;
            resumo.infinitosNegativos += classe == FONTE_INFINITO_NEGATIVO_QSA;
        }
    }
    return resumo;
}

/** Bits507 independentes do latchMoE, compartilhados pelas fronteiras diagnósticas.
 * @llmdoc Cada bit indica contrato inválido/inconclusivo, nunca não finitude. */
enum ErroProdutoresQSA : uint32_t {
    ERRO_ESCOPO_PRODUTORES_QSA = 1, ERRO_PREDECESSOR_PRODUTORES_QSA = 2,
    ERRO_CONTAGEM_PRODUTORES_QSA = 4, ERRO_ID_PRODUTORES_QSA = 8,
    ERRO_TABELA_PRODUTORES_QSA = 16, ERRO_PAGINA_PRODUTORES_QSA = 32,
    ERRO_EXTENSAO_PRODUTORES_QSA = 64, ERRO_MAPA_PRODUTORES_QSA = 128,
    ERRO_FONTE_PRODUTORES_QSA = 256
};

/** Delimita as novas observações, sem consultar registros de chamadas anteriores.
 * @param vista identidade real e controle opcional da chamada
 * @return bool verdadeiro somente no escopo camada3/p0/M2048
 * @throws Nenhuma; compara somente metadados.
 * @llmdoc Os demais modos permanecem ausentes, sem herdar fontes de p0. */
__host__ __device__ inline bool no_escopo_produtores_QSA(const VistaHCMOE& vista) {
    return vista.controleProdutoresQSA && vista.identidade.posicao == 0 &&
        vista.identidade.tokens == 2048 && vista.identidade.camada == CAMADA_HC_MOE;
}

/** Delimita atenção516 em p0 e sua publicação532 nos dois blocosM2048.
 * @param vista reserva e identidade reais da chamada atual
 * @return bool escopo próprio, sem ampliar os produtores507 ou P0 históricos
 * @throws Nenhuma; compara somente metadados, sem ler memória device.
 * @llmdoc Somente o opt-inpublicação admite p2048 além de p0, na atenção3.
 * Cada bloco renova chamada/contextos e sobrescreve seus registros; não herda p0. */
__host__ __device__ inline bool no_escopo_HC_atencao(const VistaHCMOE& vista) {
    return vista.controleHCAtencao && vista.controleProdutoresQSA &&
        vista.identidade.tokens==2048 && vista.identidade.camada==CAMADA_HC_MOE &&
        (vista.identidade.posicao==0 || (vista.publicacaoHCAtencao && vista.identidade.posicao==2048));
}

/** Confere identidade própria da atenção contra a chamada atual.
 * @param identidade campos observados na fronteira anteriorHC_CIMA
 * @param chamada pedido real, também utilizado pelo prefixo507
 * @return bool identidadeATENCAO completa da mesma chamada
 * @throws Nenhuma; compara campos inteiros.
 * @llmdoc Origem e versão não são inferidas do token ou da identidadeMoE. */
__host__ __device__ inline bool mesma_identidade_HC_atencao(const IdentidadeHCAtencao& identidade,
    const IdentidadeHCMOE& chamada) {
    return identidade.origem==1 && identidade.versao==516 && mesma_identidade_HC(identidade.chamada,chamada);
}
/** Confere o mapa inteiro do elemento532 sem tocar a memória apontada.
 * @param registro testemunho produzido no publicador da instânciaMT32/S8
 * @param identidade chamada real admitida peloHOST
 * @return bool identidade, limites, endereço e geometria correspondentes
 * @throws Nenhuma; ausência ou divergência é inconclusiva.
 * @llmdoc Máscara prova presença de finalizadora no epílogo, nunca quietude.
 * Não interpreta bitsF32 como floats nem certifica o store físico doISA. */
__host__ __device__ inline bool conferir_registro_publicacao_HC(const RegistroPublicacaoHCAtencao& registro,
    const IdentidadeHCMOE& identidade) {
    if (registro.estado!=2 || !mesma_identidade_HC(registro.identidade,identidade) ||
        !identidade.chamada || (identidade.posicao!=0 && identidade.posicao!=2048) || identidade.tokens!=2048 || identidade.camada!=3 ||
        registro.token>=2048 || registro.canal>=320 || registro.bloco>=512 || registro.parteK>=8 ||
        registro.bloco%8!=registro.parteK || registro.bloco/8!=registro.token/32 ||
        registro.fio>=224 || registro.via!=registro.fio%32 || registro.fio/32!=registro.canal/48 ||
        registro.canal%16!=(registro.via&15u) || registro.token%2!=registro.via/16 ||
        !registro.baseSaida || (registro.baseSaida&15u) || registro.baseSaida>UINT64_MAX-2048ull*320*2 ||
        registro.endereco!=registro.baseSaida+2*(uint64_t(registro.token)*320+registro.canal) ||
        registro.publicarBF16Bits>0xffffu || !(registro.mascaraLadrilhos&(uint64_t(1)<<(registro.token/32)))) return false;
    return (registro.resultadoF32Bits&0x7fffffffu)>0x7f800000u ||
        (registro.publicarBF16Bits&0x7fffu)>0x7f80u;
}
/**
 * Zera um objeto POD diretamente na memória de destino sem alocar temporário na pilha privada.
 *
 * @tparam T tipo POD da estrutura diagnóstica
 * @param destino objeto já alocado em memória global do dispositivo
 * @return void
 * @throws Nenhuma; escreve zeros em palavras de 32 bits e cauda em bytes.
 * @llmdoc Evita que atribuições `destino = {}` de structs diagnósticas grandes gerem `alloca`
 *   na pilha privada por lane (spill de scratch) nos kernels de `roteamento.h`.
 */
template<class T>
__device__ inline void zerar_memoria_dispositivo(T& destino) {
    constexpr size_t totalBytes = sizeof(T);
    auto* bytes = reinterpret_cast<uint8_t*>(&destino);
    if constexpr (alignof(T) >= 4) {
        auto* palavras = reinterpret_cast<uint32_t*>(&destino);
        constexpr size_t totalPalavras = totalBytes / sizeof(uint32_t);
        #pragma clang loop unroll(disable)
        for (size_t i = 0; i < totalPalavras; ++i) palavras[i] = 0u;
        #pragma clang loop unroll(disable)
        for (size_t i = totalPalavras * sizeof(uint32_t); i < totalBytes; ++i) bytes[i] = 0u;
    } else {
        #pragma clang loop unroll(disable)
        for (size_t i = 0; i < totalBytes; ++i) bytes[i] = 0u;
    }
}

/**
 * Copia um objeto POD diretamente entre regiões globais sem temporário na pilha privada.
 *
 * @tparam T tipo POD da estrutura diagnóstica
 * @param destino objeto de destino em memória global
 * @param origem objeto de origem em memória global
 * @return void
 * @throws Nenhuma; copia em palavras de 32 bits e cauda em bytes.
 * @llmdoc Substitui cópias de agregados grandes no ramo diagnóstico para manter `ScratchSize == 0`
 *   e pressão baixa de VGPR/SGPR.
 */
template<class T>
__device__ inline void copiar_memoria_dispositivo(T& destino, const T& origem) {
    constexpr size_t totalBytes = sizeof(T);
    auto* dstBytes = reinterpret_cast<uint8_t*>(&destino);
    const auto* srcBytes = reinterpret_cast<const uint8_t*>(&origem);
    if constexpr (alignof(T) >= 4) {
        auto* dstPalavras = reinterpret_cast<uint32_t*>(&destino);
        const auto* srcPalavras = reinterpret_cast<const uint32_t*>(&origem);
        constexpr size_t totalPalavras = totalBytes / sizeof(uint32_t);
        #pragma clang loop unroll(disable)
        for (size_t i = 0; i < totalPalavras; ++i) dstPalavras[i] = srcPalavras[i];
        #pragma clang loop unroll(disable)
        for (size_t i = totalPalavras * sizeof(uint32_t); i < totalBytes; ++i) dstBytes[i] = srcBytes[i];
    } else {
        #pragma clang loop unroll(disable)
        for (size_t i = 0; i < totalBytes; ++i) dstBytes[i] = srcBytes[i];
    }
}

/** Resume fontes simultâneas do HC da atenção, sem modificar sua aritmética.
 * @param vista tabelas próprias e controle516 admitidos antes da cadeia
 * @param residuo resíduoF32 ainda vivo, quatro ramos por token
 * @param normado normaBF16 anterior aoHC_BAIXO, ainda viva
 * @param baixo saídaBF16 de320canais doHC_BAIXO
 * @param injecao quatro canaisF32 do mesmoHC_BAIXO
 * @param pesoNorma pesoF32 readonly da norma da atenção3
 * @param escalaBaixo escalaF32[324] doHC_BAIXO da atenção3
 * @param escalaCima escalaF32[10240] intercalada doHC_CIMA
 * @param bytesBaixo capacidade física real do bancoBaixo, necessária somente532
 * @param contadoresBaixo os64contadores do mesmo lançamentoHCbaixo, admitidos peloHOST
 * @param bytesContadores capacidade real do planoHCbaixo, pelo menos256bytes no opt-in
 * @return void
 * @throws Nenhuma; admissãoHOST protege capacidades e disjunções.
 * @llmdoc 16CTAs de128threads, um escritor por token; token0 observa pesos uma
 * vez. Sem LDS/barreira/CAS/fence. No opt-in532 observa finalizadores/contadores
 * antes de testar estadoNaN, inclusive estado0, e salva os64contadores crus da
 * mesma leitura usada na contagemNZ. No opt-in532 os dois blocos p0/p2048 têm
 * identidade própria; produtores507/P0 continuam exclusivos de p0. Snapshot não
 * certifica quietude geral, finitude nem cargas originais. Contadores fora do contrato não são lidos. */
static __global__ void resumir_antes_HC_CIMA_atencao(VistaHCMOE vista, const float* residuo,
    const uint16_t* normado, const uint16_t* baixo, const float* injecao, const float* pesoNorma,
    const float* escalaBaixo, const float* escalaCima, uint64_t bytesBaixo,
    const uint32_t* contadoresBaixo, uint64_t bytesContadores) {
    const uint32_t token=blockIdx.x*blockDim.x+threadIdx.x;
    if (!no_escopo_HC_atencao(vista) || token>=2048) return;
    auto& registro=vista.registrosHCAtencao[token];
    registro={}; registro.identidade={vista.identidade,1u,516u}; registro.token=token; registro.estado=1;
    for (uint32_t ramo=0;ramo<dimensoes_modelo::HC_RAMOS;++ramo) {
        const size_t base=(size_t(token)*dimensoes_modelo::HC_RAMOS+ramo)*OCULTO;
        registro.residuoF32[ramo]=resumir_nao_finitos(residuo+base,OCULTO);
        registro.normadoBF16[ramo]=resumir_nao_finitos(normado+base,OCULTO);
        registro.injecaoF32[ramo]=resumir_nao_finitos(injecao+size_t(token)*dimensoes_modelo::HC_RAMOS+ramo,1);
    }
    registro.baixoBF16=resumir_nao_finitos(baixo+size_t(token)*dimensoes_modelo::HC_POSTO,dimensoes_modelo::HC_POSTO);
    registro.estado=2;
    if (!token) {
        auto& pesos=vista.controleHCAtencao->pesosAtencao;
        pesos={}; pesos.identidade={vista.identidade,1u,516u}; pesos.estado=1;
        for (uint32_t ramo=0;ramo<dimensoes_modelo::HC_RAMOS;++ramo)
            pesos.pesoNormaF32[ramo]=resumir_nao_finitos(pesoNorma+ramo*OCULTO,OCULTO);
        pesos.escalaBaixoF32=resumir_nao_finitos(escalaBaixo,dimensoes_modelo::HC_POSTO);
        pesos.escalaInjecaoF32=resumir_nao_finitos(escalaBaixo+dimensoes_modelo::HC_POSTO,dimensoes_modelo::HC_RAMOS);
        pesos.escalaCimaF32=resumir_nao_finitos(escalaCima,dimensoes_modelo::HC_LARGURA);
        pesos.estado=2;
        const uintptr_t baseContadores=reinterpret_cast<uintptr_t>(contadoresBaixo);
        if (vista.publicacaoHCAtencao && baseContadores && !(baseContadores&3u) &&
            bytesContadores>=64u*sizeof(uint32_t) && bytesContadores<=UINTPTR_MAX-baseContadores) {
            auto& publicacao=*vista.publicacaoHCAtencao;
            publicacao.finalizadoresObservados=uint32_t(__popcll(publicacao.mascaraLadrilhos));
            uint32_t contadoresNaoZerados=0;
            for (uint32_t indice=0;indice<64;++indice) {
                const uint32_t contador=contadoresBaixo[indice];
                publicacao.contadoresFinais[indice]=contador;
                contadoresNaoZerados+=contador!=0;
            }
            publicacao.contadoresNaoZerados=contadoresNaoZerados;
            if (publicacao.estado) {
                const uint64_t base=reinterpret_cast<uintptr_t>(baixo);
                publicacao.estadoReleitura=3;
                if (conferir_registro_publicacao_HC(publicacao,vista.identidade) &&
                    bytesBaixo>=2048ull*320*2 && bytesBaixo<=UINT64_MAX-base &&
                    publicacao.baseSaida==base) {
                    publicacao.releituraBF16Bits=baixo[size_t(publicacao.token)*320+publicacao.canal];
                    publicacao.estadoReleitura=2;
                }
            }
        }
    }
}

/** Resolve o leiaute real dos52vetores Q/gate/K/V da projeção.
 * @param vetor ordinal de0a51 admitido pelo chamador
 * @return uint32_t deslocamento em elementos F32 na linha13952
 * @throws Nenhuma; não acessa memória.
 * @llmdoc Q/gate são intercalados por cabeça; K e V têm dois grupos. */
__device__ inline uint32_t deslocamento_vetor_produtores_QSA(uint32_t vetor) {
    return vetor < dimensoes_modelo::ATENCAO_CABECAS_Q ? vetor * (2 * dimensoes_modelo::ATENCAO_DIM_CABECA) :
        vetor < (2 * dimensoes_modelo::ATENCAO_CABECAS_Q) ?
            (vetor - dimensoes_modelo::ATENCAO_CABECAS_Q) * (2 * dimensoes_modelo::ATENCAO_DIM_CABECA) +
            dimensoes_modelo::ATENCAO_DIM_CABECA :
        vetor < (2 * dimensoes_modelo::ATENCAO_CABECAS_Q + dimensoes_modelo::ATENCAO_CABECAS_KV) ?
            dimensoes_modelo::ATENCAO_LINHAS_Q_PORTA + (vetor - (2 * dimensoes_modelo::ATENCAO_CABECAS_Q)) *
            dimensoes_modelo::ATENCAO_DIM_CABECA :
            dimensoes_modelo::ATENCAO_DESLOCAMENTO_V +
            (vetor - (2 * dimensoes_modelo::ATENCAO_CABECAS_Q + dimensoes_modelo::ATENCAO_CABECAS_KV)) *
            dimensoes_modelo::ATENCAO_DIM_CABECA;
}

/** Observa a entradaBF16 e, uma vez, as escalas antes da projeção de entrada.
 * @param vista tabelas próprias e identidade admitidas antes da cadeia
 * @param entrada fonteBF16 Mpor2560 apósHC da atenção
 * @param escala escalasF32 no leiaute13952 da projeção
 * @return void
 * @throws Nenhuma; capacidades e disjunções são admitidas pelo HOST.
 * @llmdoc Uma thread por token, grade ceil(M/128)por128, sem barreiras.
 * Token0 publica as52escalas compartilhadas; P1 permanece ausente até seu kernel. */
static __global__ void resumir_P0_produtores_QSA(VistaHCMOE vista, const uint16_t* entrada, const float* escala) {
    const uint32_t token = blockIdx.x * blockDim.x + threadIdx.x;
    if (!no_escopo_produtores_QSA(vista) || token >= vista.identidade.tokens || token >= vista.capacidade) return;
    auto& registro = vista.registrosProjecaoEntradaQSA[token];
    zerar_memoria_dispositivo(registro);
    registro.identidade = vista.identidade; registro.token = token; registro.estadoP0 = 1;
    registro.entradaBF16 = resumir_nao_finitos(entrada + size_t(token) * OCULTO, OCULTO);
    registro.estadoP0 = 2;
    if (token == 0) {
        auto& escalas = vista.controleProdutoresQSA->escalas;
        zerar_memoria_dispositivo(escalas);
        escalas.identidade = vista.identidade; escalas.estado = 1;
        #pragma clang loop unroll(disable)
        for (uint32_t vetor = 0; vetor < VETORES_PROJECAO_ENTRADA_QSA_MOE; ++vetor)
            escalas.vetores[vetor] = resumir_classes_fontes_QSA(escala + deslocamento_vetor_produtores_QSA(vetor),
                ELEMENTOS_CABECA_PROJECAO_QSA_MOE);
        escalas.estado = 2;
        vista.controleProdutoresQSA->escopo = 1;
    }
}

/** Observa os52vetores F32 depois da projeção e antes da preparaçãoQSA.
 * @param vista mesma tabela e identidade de P0
 * @param projecao saídaF32 Mpor13952 ainda viva
 * @return void
 * @throws Nenhuma; predecessor inválido publica erro sem apagar a presença de P0.
 * @llmdoc Uma thread por token sem barreiras. EstadoP1 próprio só chega a2 após
 * todos os resumos; identidade/P0 inválidos não autorizam leitura da projeção. */
static __global__ void resumir_P1_produtores_QSA(VistaHCMOE vista, const float* projecao) {
    const uint32_t token = blockIdx.x * blockDim.x + threadIdx.x;
    if (!no_escopo_produtores_QSA(vista) || token >= vista.identidade.tokens || token >= vista.capacidade) return;
    auto& registro = vista.registrosProjecaoEntradaQSA[token];
    if (registro.estadoP0 != 2 || registro.token != token || !mesma_identidade_HC(registro.identidade, vista.identidade)) {
        registro.erroContrato |= ERRO_PREDECESSOR_PRODUTORES_QSA;
        registro.estadoP1 = 3;
        atomicOr(&vista.controleProdutoresQSA->errosContrato, uint32_t(ERRO_PREDECESSOR_PRODUTORES_QSA));
        return;
    }
    registro.estadoP1 = 1;
    for (uint32_t vetor = 0; vetor < VETORES_PROJECAO_ENTRADA_QSA_MOE; ++vetor)
        registro.vetores[vetor] = resumir_classes_fontes_QSA(projecao + size_t(token) * dimensoes_modelo::ATENCAO_LINHAS_ENTRADA +
            deslocamento_vetor_produtores_QSA(vetor), ELEMENTOS_CABECA_PROJECAO_QSA_MOE);
    registro.estadoP1 = 2;
}

/** Materializa normado e baixo de todos os tokens antes de HC_CIMA.
 * @param vista tabela exclusiva e identidade admitidas pelo HOST
 * @param normado BF16[M,10240] vivo na fronteira anterior
 * @param baixo BF16[M,320] produzido pelo HC_BAIXO desta subcamada
 * @return void
 * @throws Nenhuma; o HOST valida capacidades antes do lançamento.
 * @llmdoc Um escritor por token sobrescreve todos os campos, inclusive X ausente.
 * Publica somente estado1: nenhum leitor pode tratar esta metade como completa.
 * Novo kernel diagnóstico, não parte da aritmética ou do latch do produto.
 */
static __global__ void resumir_antes_HC_CIMA(VistaHCMOE vista, const uint16_t* normado, const uint16_t* baixo) {
    const uint32_t token = blockIdx.x * blockDim.x + threadIdx.x;
    if (token >= vista.identidade.tokens || token >= vista.capacidade) return;
    RegistroHCMOE registro{};
    registro.identidade = vista.identidade; registro.token = token;
    registro.normadoBF16 = resumir_nao_finitos(normado + size_t(token) * dimensoes_modelo::HC_LARGURA,
        dimensoes_modelo::HC_LARGURA);
    registro.baixoBF16 = resumir_nao_finitos(baixo + size_t(token) * dimensoes_modelo::HC_POSTO, dimensoes_modelo::HC_POSTO);
    vista.registros[token] = registro;
    atomicExch(&vista.registros[token].estado, 1u);
}

/** Completa X de todos os tokens depois de HC_CIMA e antes do roteador.
 * @param vista mesma tabela e identidade da fronteira anterior
 * @param entrada BF16[M,2560] já publicado por HC_CIMA
 * @return void
 * @throws Nenhuma; lançamento anterior e posterior estão no mesmo stream.
 * @llmdoc Não publica completude sobre registro ausente, antigo ou de outro token.
 * Estado2 só é escrito após o resumo de X. A fronteira de kernels ordena consumo
 * posterior pelo vencedorCAS; não há polling, espera, relógio ou fence HOST nova.
 */
static __global__ void resumir_depois_HC_CIMA(VistaHCMOE vista, const uint16_t* entrada) {
    const uint32_t token = blockIdx.x * blockDim.x + threadIdx.x;
    if (token >= vista.identidade.tokens || token >= vista.capacidade) return;
    auto& registro = vista.registros[token];
    if (registro.estado != 1 || registro.token != token ||
        !mesma_identidade_HC(registro.identidade, vista.identidade)) return;
    registro.entradaBF16 = resumir_nao_finitos(entrada + size_t(token) * OCULTO, OCULTO);
    atomicExch(&registro.estado, 2u);
}

/** Preserva as entradas reais antes da norma fundida do HC_MoE3.
 * @param vista reservas próprias e identidade admitidas antes da cadeia
 * @param residuo resíduoA F32[M,4,2560], anterior à combinação da atenção
 * @param saidaQSA saída projetada da QSA F32[M,2560], comum aos quatro ramos
 * @param injecao logits F32[M,4] do HC da atenção, ainda não sobrescritos
 * @param peso norma F32[4,2560], compartilhada entre todos os tokens
 * @return void
 * @throws Nenhuma; forma, capacidade e disjunção são conferidas no HOST.
 * @llmdoc Sobrescreve todo registro ativo sem memset; estado1 indica a fronteira
 * anterior completa. Somente a thread do token0 varre o peso, publicando estado2
 * próprio após seus quatro resumos. A fronteira de kernels ordena o consumo.
 */
static __global__ void resumir_antes_norma_HC(VistaHCMOE vista, const float* residuo,
    const float* saidaQSA, const float* injecao, const float* peso) {
    const uint32_t token = blockIdx.x * blockDim.x + threadIdx.x;
    if (token >= vista.identidade.tokens || token >= vista.capacidade) return;
    RegistroNormaHCMOE registro{};
    registro.identidade = vista.identidade; registro.token = token;
    for (uint32_t ramo = 0; ramo < dimensoes_modelo::HC_RAMOS; ++ramo) {
        registro.residuoAntesF32[ramo] = resumir_nao_finitos(residuo + (size_t(token) * dimensoes_modelo::HC_RAMOS + ramo) *
            OCULTO, OCULTO);
        registro.injecaoAntesF32[ramo] = resumir_nao_finitos(injecao + size_t(token) * dimensoes_modelo::HC_RAMOS + ramo, 1);
    }
    registro.saidaQSAF32 = resumir_nao_finitos(saidaQSA + size_t(token) * OCULTO, OCULTO);
    vista.registrosNorma[token] = registro;
    atomicExch(&vista.registrosNorma[token].estado, 1u);
    if (token == 0) {
        RegistroPesoNormaHCMOE registroPeso{};
        registroPeso.identidade = vista.identidade;
        for (uint32_t ramo = 0; ramo < dimensoes_modelo::HC_RAMOS; ++ramo)
            registroPeso.ramosF32[ramo] = resumir_nao_finitos(peso + size_t(ramo) * OCULTO, OCULTO);
        *vista.pesoNorma = registroPeso;
        atomicExch(&vista.pesoNorma->estado, 2u);
    }
}

/** Preserva resíduoB e normado depois da norma, antes da preparação HC_BAIXO.
 * @param vista mesma reserva e identidade da fronteira anterior
 * @param residuo resíduoB F32[M,4,2560] produzido pela combinação fundida
 * @param normado BF16[M,4,2560] produzido pela normalização fundida
 * @return void
 * @throws Nenhuma; o HOST mantém as fontes vivas até o fim deste lançamento.
 * @llmdoc Exige estado1 e identidade de cada token antes de completar estado2.
 * Não relê o inject já morto nem transforma observação de memória em operandos
 * certificados. Não há espera, temporização ou alteração do latch do produto.
 */
static __global__ void resumir_depois_norma_HC(VistaHCMOE vista, const float* residuo, const uint16_t* normado) {
    const uint32_t token = blockIdx.x * blockDim.x + threadIdx.x;
    if (token >= vista.identidade.tokens || token >= vista.capacidade) return;
    auto& registro = vista.registrosNorma[token];
    if (registro.estado != 1 || registro.token != token ||
        !mesma_identidade_HC(registro.identidade, vista.identidade)) return;
    for (uint32_t ramo = 0; ramo < dimensoes_modelo::HC_RAMOS; ++ramo) {
        const size_t inicio = (size_t(token) * dimensoes_modelo::HC_RAMOS + ramo) * OCULTO;
        registro.residuoDepoisF32[ramo] = resumir_nao_finitos(residuo + inicio, OCULTO);
        registro.normadoDepoisBF16[ramo] = resumir_nao_finitos(normado + inicio, OCULTO);
    }
    atomicExch(&registro.estado, 2u);
}

/** Preserva a entrada por cabeça e a escala após todaQSA3, antes da projeção.
 * @param vista tabelas próprias e identidade admitidas antes da cadeia
 * @param entrada BF16[M,24,256] já combinado com o gate, entrada real do GEMM
 * @param escala F32[2560] por canal, compartilhada entre os tokens
 * @return void
 * @throws Nenhuma; HOST confere forma, capacidade, alinhamento e disjunção.
 * @llmdoc Um escritor por token sobrescreve todo o registro, publicando estado2
 * somente após as24cabeças; primeiroIndice é local à cabeça de256elementos.
 * Token0 observa a escala uma vez e publica seu estado2.
 * A fronteira de kernels ordena o CAS posterior; não lê pesoINT8, espera ou altera
 * a aritmética. Não distingue produção QSA de sobrescrita por janelas posteriores.
 */
static __global__ void resumir_antes_projecao_QSA_HC(VistaHCMOE vista, const uint16_t* entrada, const float* escala) {
    const uint32_t token = blockIdx.x * blockDim.x + threadIdx.x;
    if (token >= vista.identidade.tokens || token >= vista.capacidade) return;
    RegistroProjecaoQSAHCMOE registro{};
    registro.identidade = vista.identidade; registro.token = token;
    for (uint32_t cabeca = 0; cabeca < CABECAS_PROJECAO_QSA_MOE; ++cabeca) {
        const size_t inicio = (size_t(token) * CABECAS_PROJECAO_QSA_MOE + cabeca) * ELEMENTOS_CABECA_PROJECAO_QSA_MOE;
        registro.cabecasBF16[cabeca] = resumir_nao_finitos(entrada + inicio, ELEMENTOS_CABECA_PROJECAO_QSA_MOE);
    }
    vista.registrosProjecaoQSA[token] = registro;
    atomicExch(&vista.registrosProjecaoQSA[token].estado, 2u);
    if (token == 0) {
        RegistroEscalaProjecaoQSAHCMOE registroEscala{};
        registroEscala.identidade = vista.identidade;
        registroEscala.escalaF32 = resumir_nao_finitos(escala, OCULTO);
        *vista.escalaProjecaoQSA = registroEscala;
        atomicExch(&vista.escalaProjecaoQSA->estado, 2u);
    }
}

/**
 * Preserva dados crus do primeiro escritor inválido de uma classe na GPU.
 * @param e entradas reais do roteador, ainda não sobrescritas
 * @param a controle diagnóstico e identidade real da camada neste lançamento
 * @param token índice do token cuja validação já encontrou erro
 * @param bits bits efetivamente verificados neste token
 * @param classe bit ID_REPETIDO ou PESO_INVALIDO que seleciona o testemunho
 * @param registro destino próprio da classe no banco diagnóstico
 * @return void
 * @throws Nenhuma; chamada device somente após validação do token.
 * @llmdoc Só executa no caminho inválido opt-in. Cada AtomicCAS escolhe um
 *   escritor da classe, não o menor token universal ou o primeiro produtor físico.
 *   Reconfere os mesmos predicados na GPU para escolher o primeiro slot ofensivo
 *   dessa classe no token; não altera OR/latch ou aritmética. Publica estado2
 *   somente após ambos os resumos pós-cauda e todo o payload. As releituras não
 *   certificam os operandos originais nem excluem corrupção transitória anterior.
 *   O HOST consome apenas depois da fence normal; o diagnóstico pode perturbar.
 *   Em HC_camada3 copia o bracket já completo do mesmo token/identidade, antes
 *   de estado2 da rota. Camada diferente ou origem incompleta ficam ausentes;
 *   não substitui o vencedor, não tenta novamente nem relê intermediários mortos.
 *   No modo norma copia também token/peso com as duas fronteiras completas e
 *   identidades iguais, antes de publicar o mesmo estado2 do testemunho da rota.
 *   No modo projeção copia também entrada por cabeça e escala da mesma chamada,
 *   sem novo CAS, releitura das fontes mortas ou troca do token vencedor.
 *   Publicação local conserva as24cabeças com identidade e estado próprios;
 *   somente a conferência posterior pode afirmar associação integral.
 *   Produtores507 copia os três registros crus somente em camada3/p0/M2048;
 *   preserva ausências/erros por fronteira, sem duplicar escalas/KV compartilhadas.
 *   Atenção532 conserva snapshot516 fresco do mesmoCAS/token também em p2048,
 *   separado do escopo507/P0, sem herdar registros ou trocar identidade do bloco.
 */
__device__ inline void registrar_roteamento_invalido(Entrada e, Agrupamento a, uint32_t token, uint32_t bits,
    uint32_t classe, RegistroRoteamentoInvalidoMOE& registro) {
    if (atomicCAS(&registro.estado, 0u, 1u) != 0u) return;
    registro.camada = a.camadaDiagnostico; registro.token = token; registro.bits = bits;
    registro.slot = ESCOLHAS; registro.slotAnterior = ESCOLHAS;
    registro.bitsSlot = 0; registro.id = -1;
    const float porta = e.compartilhado[token];
    registro.portaBits = __float_as_uint(porta); registro.pesoBits = registro.portaBits;
    registro.bitsPorta = (!isfinite(porta) || porta < 0.f || porta > 1.f) ? PESO_INVALIDO : 0u;
    for (uint32_t k = 0; k < ESCOLHAS; ++k) {
        const int32_t id = e.indices[size_t(token) * ESCOLHAS + k];
        const float peso = e.pesos[size_t(token) * ESCOLHAS + k];
        registro.ids[k] = id; registro.pesosBits[k] = __float_as_uint(peso);
        uint32_t bitsSlot = 0, anterior = ESCOLHAS;
        if (id < 0 || id >= int32_t(ROTEADOS)) bitsSlot |= ID_INVALIDO;
        if (!isfinite(peso) || peso < 0.f) bitsSlot |= PESO_INVALIDO;
        for (uint32_t j = 0; j < k; ++j) if (id == e.indices[size_t(token) * ESCOLHAS + j]) {
            bitsSlot |= ID_REPETIDO;
            if (anterior == ESCOLHAS) anterior = j;
        }
        if ((bitsSlot & classe) && !registro.bitsSlot) {
            registro.slot = k; registro.slotAnterior = anterior; registro.bitsSlot = bitsSlot;
            registro.id = id; registro.pesoBits = __float_as_uint(peso);
        }
    }
    if (!registro.bitsSlot && classe == PESO_INVALIDO && registro.bitsPorta)
        registro.bitsSlot = PESO_INVALIDO;
    zerar_memoria_dispositivo(registro.entradaBF16);
    zerar_memoria_dispositivo(registro.logitsF32);
    if (a.fronteiraRoteador.entrada && a.fronteiraRoteador.trabalho) {
        registro.entradaBF16 = resumir_nao_finitos(a.fronteiraRoteador.entrada + size_t(token) * OCULTO, OCULTO);
        const size_t ladrilho = token / TOKENS_POR_LADRILHO_ROTEADOR;
        const size_t linha = token % TOKENS_POR_LADRILHO_ROTEADOR;
        const auto* logits = reinterpret_cast<const float*>(a.fronteiraRoteador.trabalho +
            ladrilho * PASSO_TRABALHO_ROTEADOR + DESLOCAMENTO_LOGITS_ROTEADOR);
        registro.logitsF32 = resumir_nao_finitos(logits + linha * ROTEADOS, ROTEADOS);
    }
    if (a.fronteiraHC.controle) {
        auto& destinoHC = classe == ID_REPETIDO ? a.fronteiraHC.controle->primeiroIDRepetido :
            a.fronteiraHC.controle->primeiroPesoInvalido;
        zerar_memoria_dispositivo(destinoHC);
        if (a.camadaDiagnostico == CAMADA_HC_MOE && token < a.fronteiraHC.identidade.tokens &&
            token < a.fronteiraHC.capacidade) {
            const auto& origemHC = a.fronteiraHC.registros[token];
            if (origemHC.estado == 2 && origemHC.token == token &&
                mesma_identidade_HC(origemHC.identidade, a.fronteiraHC.identidade))
                copiar_memoria_dispositivo(destinoHC, origemHC);
        }
    }
    if (a.fronteiraHC.controleNorma) {
        auto& destinoNorma = classe == ID_REPETIDO ? a.fronteiraHC.controleNorma->primeiroIDRepetido :
            a.fronteiraHC.controleNorma->primeiroPesoInvalido;
        zerar_memoria_dispositivo(destinoNorma);
        if (a.camadaDiagnostico == CAMADA_HC_MOE && token < a.fronteiraHC.identidade.tokens &&
            token < a.fronteiraHC.capacidade) {
            const auto& origemNorma = a.fronteiraHC.registrosNorma[token];
            const auto& origemPeso = *a.fronteiraHC.pesoNorma;
            if (origemNorma.estado == 2 && origemNorma.token == token && origemPeso.estado == 2 &&
                mesma_identidade_HC(origemNorma.identidade, a.fronteiraHC.identidade) &&
                mesma_identidade_HC(origemPeso.identidade, a.fronteiraHC.identidade)) {
                copiar_memoria_dispositivo(destinoNorma.token, origemNorma);
                copiar_memoria_dispositivo(destinoNorma.peso, origemPeso);
            }
        }
    }
    if (a.fronteiraHC.controleProjecaoQSA) {
        auto& destinoProjecao = classe == ID_REPETIDO ? a.fronteiraHC.controleProjecaoQSA->primeiroIDRepetido :
            a.fronteiraHC.controleProjecaoQSA->primeiroPesoInvalido;
        zerar_memoria_dispositivo(destinoProjecao);
        if (a.camadaDiagnostico == CAMADA_HC_MOE && token < a.fronteiraHC.identidade.tokens &&
            token < a.fronteiraHC.capacidade) {
            const auto& origemProjecao = a.fronteiraHC.registrosProjecaoQSA[token];
            const auto& origemEscala = *a.fronteiraHC.escalaProjecaoQSA;
            if (origemProjecao.estado == 2 && origemProjecao.token == token && origemEscala.estado == 2 &&
                mesma_identidade_HC(origemProjecao.identidade, a.fronteiraHC.identidade) &&
                mesma_identidade_HC(origemEscala.identidade, a.fronteiraHC.identidade)) {
                copiar_memoria_dispositivo(destinoProjecao.token, origemProjecao);
                copiar_memoria_dispositivo(destinoProjecao.escala, origemEscala);
            }
        }
    }
    if (a.fronteiraHC.controlePublicacaoLocalQSA) {
        auto& destinoLocal = classe == ID_REPETIDO ? a.fronteiraHC.controlePublicacaoLocalQSA->primeiroIDRepetido :
            a.fronteiraHC.controlePublicacaoLocalQSA->primeiroPesoInvalido;
        zerar_memoria_dispositivo(destinoLocal);
        if (a.camadaDiagnostico == CAMADA_HC_MOE && token < a.fronteiraHC.identidade.tokens &&
            token < a.fronteiraHC.capacidade) {
            #pragma clang loop unroll(disable)
            for (uint32_t cabeca = 0; cabeca < CABECAS_PROJECAO_QSA_MOE; ++cabeca) {
                const auto& origemLocal = a.fronteiraHC.registrosPublicacaoLocalQSA[size_t(token) * CABECAS_PROJECAO_QSA_MOE + cabeca];
                if (mesma_publicacao_local_QSA(origemLocal,a.fronteiraHC.identidade,token,cabeca))
                    copiar_memoria_dispositivo(destinoLocal.cabecas[cabeca], origemLocal);
            }
        }
    }
    if (a.fronteiraHC.controleFontesCombinarQSA) {
        auto& destinoFontes = classe == ID_REPETIDO ? a.fronteiraHC.controleFontesCombinarQSA->primeiroIDRepetido :
            a.fronteiraHC.controleFontesCombinarQSA->primeiroPesoInvalido;
        zerar_memoria_dispositivo(destinoFontes);
        if (a.camadaDiagnostico == CAMADA_HC_MOE && token < a.fronteiraHC.identidade.tokens && token < a.fronteiraHC.capacidade) {
            #pragma clang loop unroll(disable)
            for (uint32_t cabeca = 0; cabeca < CABECAS_PROJECAO_QSA_MOE; ++cabeca) {
                const auto& origemFontes = a.fronteiraHC.registrosFontesCombinarQSA[size_t(token) * CABECAS_PROJECAO_QSA_MOE + cabeca];
                const auto& local = origemFontes.publicacao;
                if (mesma_identidade_HC(local.identidade,a.fronteiraHC.identidade) &&
                    local.tokenGlobal == token && local.cabeca == cabeca)
                    copiar_memoria_dispositivo(destinoFontes.cabecas[cabeca], origemFontes);
            }
        }
    }
    if (no_escopo_produtores_QSA(a.fronteiraHC) && a.camadaDiagnostico == CAMADA_HC_MOE &&
        token < a.fronteiraHC.identidade.tokens && token < a.fronteiraHC.capacidade) {
        auto& destinoProdutores = classe == ID_REPETIDO ? a.fronteiraHC.controleProdutoresQSA->primeiroIDRepetido :
            a.fronteiraHC.controleProdutoresQSA->primeiroPesoInvalido;
        copiar_memoria_dispositivo(destinoProdutores.projecao, a.fronteiraHC.registrosProjecaoEntradaQSA[token]);
        copiar_memoria_dispositivo(destinoProdutores.entrada, a.fronteiraHC.registrosEntradaParcialQSA[token]);
        copiar_memoria_dispositivo(destinoProdutores.saida, a.fronteiraHC.registrosSaidaParcialQSA[token]);
    }
    if (no_escopo_HC_atencao(a.fronteiraHC) && a.camadaDiagnostico==CAMADA_HC_MOE &&
        token<a.fronteiraHC.identidade.tokens && token<a.fronteiraHC.capacidade) {
        const auto& origem=a.fronteiraHC.registrosHCAtencao[token];
        if (origem.estado==2 && origem.token==token &&
            mesma_identidade_HC_atencao(origem.identidade,a.fronteiraHC.identidade)) {
            auto& destino=classe==ID_REPETIDO ? a.fronteiraHC.controleHCAtencao->primeiroIDRepetido :
                a.fronteiraHC.controleHCAtencao->primeiroPesoInvalido;
            copiar_memoria_dispositivo(destino, origem);
        }
    }
    atomicExch(&registro.estado, 2u);
}

/**
 * Conta as rotas de 128 tokens, incluindo o compartilhado.
 * @param e entradas top-k já completas
 * @param a agrupamento com erro inicialmente zero
 * @return void
 * @throws Nenhuma; kernel sinaliza erros no latch inteiro existente.
 * @llmdoc Cada bloco grava uma linha completa do histograma, inclusive zeros.
 *   IDs/pesos inválidos são sinalizados, nunca substituídos por especialista zero.
 *   O diagnóstico opt-in reivindica testemunhos separados dos bits2/4 somente
 *   no ramo inválido, sem novos lançamentos, sem alteração dos predicados e sem
 *   alocar structs temporárias na pilha privada (zero spill de scratch).
 */
static __global__ __launch_bounds__(TAMANHO_BLOCO) void contar_rotas(Entrada e, Agrupamento a) {
    __shared__ uint32_t contagens[ESPECIALISTAS];
    for(uint32_t i = threadIdx.x; i < ESPECIALISTAS; i += TAMANHO_BLOCO) contagens[i] = 0;
    __syncthreads();
    const uint32_t token = blockIdx.x * TOKENS_POR_GRUPO + threadIdx.x;
    if(token < e.tokens) {
        uint32_t erro = 0;
        for(uint32_t k = 0; k < ESCOLHAS; ++k) {
            const int32_t especialista = e.indices[size_t(token) * ESCOLHAS + k];
            const float peso = e.pesos[size_t(token) * ESCOLHAS + k];
            if(especialista < 0 || especialista >= int32_t(ROTEADOS)) erro |= ID_INVALIDO;
            if(!isfinite(peso) || peso < 0.f) erro |= PESO_INVALIDO;
            for(uint32_t j = 0; j < k; ++j)
                if(especialista == e.indices[size_t(token) * ESCOLHAS + j]) erro |= ID_REPETIDO;
        }
        const float compartilhado = e.compartilhado[token];
        if(!isfinite(compartilhado) || compartilhado < 0.f || compartilhado > 1.f) erro |= PESO_INVALIDO;
        if(erro) {
            atomicOr(a.erro, erro);
            if (a.diagnostico) {
                #pragma clang loop unroll(disable)
                for (uint32_t passo = 0; passo < 2u; ++passo) {
                    const uint32_t classe = passo == 0u ? uint32_t(ID_REPETIDO) : uint32_t(PESO_INVALIDO);
                    if (erro & classe) {
                        auto& destino = passo == 0u ? a.diagnostico->primeiroIDRepetido
                                                    : a.diagnostico->primeiroPesoInvalido;
                        registrar_roteamento_invalido(e, a, token, erro, classe, destino);
                    }
                }
            }
        }
        else {
            for(uint32_t k = 0; k < ESCOLHAS; ++k)
                atomicAdd(&contagens[e.indices[size_t(token) * ESCOLHAS + k]], 1u);
            atomicAdd(&contagens[ROTEADOS], 1u);
        }
    }
    __syncthreads();
    for(uint32_t i = threadIdx.x; i < ESPECIALISTAS; i += TAMANHO_BLOCO)
        a.contagens[size_t(blockIdx.x) * ESPECIALISTAS + i] = contagens[i];
}

/**
 * Conta as rotas sem o registrador diagnóstico (candidata 1131), lançado quando Agrupamento::diagnostico é nulo.
 * @param e entradas top-k já completas
 * @param a agrupamento com erro inicialmente zero e diagnostico nulo
 * @return void
 * @throws Nenhuma; kernel sinaliza erros no latch inteiro existente.
 * @llmdoc Mesmo corpo de contar_rotas sem o bloco que exige Agrupamento::diagnostico
 *   não nulo: mesmo histograma, predicados e latch. O kernel de produção mantém o
 *   próprio corpo, byte a byte o da base: extraí-lo para um corpo comum mudou o código
 *   GPU de contar_rotas. A hipótese é que a cópia dos registros HC/QSA dentro do
 *   registrador inlinado é o que dá pilha privada (scratch) ao kernel, cobrada em todo
 *   lançamento mesmo sem erro. O HOST só lança este kernel com diagnostico nulo.
 */
static __global__ __launch_bounds__(TAMANHO_BLOCO) void contar_rotas_sem_diagnostico(Entrada e, Agrupamento a) {
    __shared__ uint32_t contagens[ESPECIALISTAS];
    for(uint32_t i = threadIdx.x; i < ESPECIALISTAS; i += TAMANHO_BLOCO) contagens[i] = 0;
    __syncthreads();
    const uint32_t token = blockIdx.x * TOKENS_POR_GRUPO + threadIdx.x;
    if(token < e.tokens) {
        uint32_t erro = 0;
        for(uint32_t k = 0; k < ESCOLHAS; ++k) {
            const int32_t especialista = e.indices[size_t(token) * ESCOLHAS + k];
            const float peso = e.pesos[size_t(token) * ESCOLHAS + k];
            if(especialista < 0 || especialista >= int32_t(ROTEADOS)) erro |= ID_INVALIDO;
            if(!isfinite(peso) || peso < 0.f) erro |= PESO_INVALIDO;
            for(uint32_t j = 0; j < k; ++j)
                if(especialista == e.indices[size_t(token) * ESCOLHAS + j]) erro |= ID_REPETIDO;
        }
        const float compartilhado = e.compartilhado[token];
        if(!isfinite(compartilhado) || compartilhado < 0.f || compartilhado > 1.f) erro |= PESO_INVALIDO;
        if(erro) atomicOr(a.erro, erro);
        else {
            for(uint32_t k = 0; k < ESCOLHAS; ++k)
                atomicAdd(&contagens[e.indices[size_t(token) * ESCOLHAS + k]], 1u);
            atomicAdd(&contagens[ROTEADOS], 1u);
        }
    }
    __syncthreads();
    for(uint32_t i = threadIdx.x; i < ESPECIALISTAS; i += TAMANHO_BLOCO)
        a.contagens[size_t(blockIdx.x) * ESPECIALISTAS + i] = contagens[i];
}

/** Threads da CTA única de prefixar_grupos_preparar_faixas: uma por especialista, em ondas inteiras. */
constexpr uint32_t TAMANHO_BLOCO_FAIXAS = (ESPECIALISTAS + 31) / 32 * 32;
/** Ondas wave32 dessa CTA. */
constexpr uint32_t ONDAS_BLOCO_FAIXAS = TAMANHO_BLOCO_FAIXAS / 32;
static_assert(ONDAS_BLOCO_FAIXAS <= 32, "os totais por onda cabem numa única onda de varredura");

/**
 * Varredura inclusiva inteira de dois valores dentro da onda wave32.
 * @param valores par (quantidade, faixas) da lane; recebe a soma inclusiva das lanes 0..lane
 * @param lane via de 0 a 31
 * @return void
 * @throws Nenhuma; somente inteiros sem sinal e trocas entre vias.
 * @llmdoc Adição uint32_t é associativa (inclusive módulo 2^32), logo o resultado
 *   é exatamente o da soma serial em ordem crescente de via. Todas as 32 vias
 *   participam de cada __shfl_up; a via abaixo de d só não acumula.
 */
__device__ __forceinline__ void varrer_onda_faixas(uint32_t (&valores)[2], uint32_t lane) {
    #pragma unroll
    for(uint32_t d = 1; d < 32; d <<= 1) {
        const uint32_t quantidade = __shfl_up(valores[0], d, 32);
        const uint32_t faixas = __shfl_up(valores[1], d, 32);
        if(lane >= d) { valores[0] += quantidade; valores[1] += faixas; }
    }
}

/**
 * Prefixa ladrilhos e especialistas e emite as faixas num único lançamento (candidata 1131).
 * @param e quantidade de tokens
 * @param a histogramas completos de contar_rotas, saídas e capacidade contratada
 * @return void
 * @throws Nenhuma; capacidade inconsistente vira CAPACIDADE_INVALIDA no latch inteiro.
 * @llmdoc Uma CTA de TAMANHO_BLOCO_FAIXAS threads, thread t = especialista t. Cada
 *   thread percorre as contagens dos ladrilhos do seu especialista (prefixo exclusivo
 *   por ladrilho em a.prefixos e total), depois a CTA calcula os prefixos exclusivos da
 *   quantidade (deslocamentos) e da quantidade de faixas, ceil(q/64), de cada
 *   especialista: varredura por onda, totais das ondas na LDS e varredura deles pela
 *   onda 0. Cada especialista grava as suas faixas a partir do seu índice, em ordem
 *   crescente de especialista (o compartilhado 512 por último), cortadas em
 *   TOKENS_POR_FAIXA, com o bit pequeno quando o especialista tem até 8 tokens. Tudo é
 *   inteiro: o resultado não depende da ordem das threads. No ramo de erro: deslocamentos[e]
 *   só se o índice da primeira faixa de e não passa da capacidade, faixa só com índice
 *   abaixo dela, e sem deslocamentos[513] nem numero_faixas quando a soma das faixas a
 *   excede; o teste base == 11M e a publicação final ficam com a thread 0. O latch é
 *   lido uma vez por todas as threads antes de qualquer barreira e nenhuma thread o
 *   escreve antes da última barreira: o retorno antecipado é uniforme na CTA.
 */
static __global__ __launch_bounds__(TAMANHO_BLOCO_FAIXAS) void prefixar_grupos_preparar_faixas(Entrada e, Agrupamento a) {
    if(*a.erro) return;
    __shared__ uint32_t somas_ondas[2][ONDAS_BLOCO_FAIXAS];
    const uint32_t especialista = threadIdx.x, onda = threadIdx.x / 32, lane = threadIdx.x % 32;
    uint32_t quantidade = 0;
    if(especialista < ESPECIALISTAS) {
        const uint32_t grupos = (e.tokens + TOKENS_POR_GRUPO - 1) / TOKENS_POR_GRUPO;
        for(uint32_t grupo = 0; grupo < grupos; ++grupo) {
            const size_t indice = size_t(grupo) * ESPECIALISTAS + especialista;
            a.prefixos[indice] = quantidade;
            quantidade += a.contagens[indice];
        }
        a.totais[especialista] = quantidade;
    }
    const uint32_t faixas = quantidade / TOKENS_POR_FAIXA + (quantidade % TOKENS_POR_FAIXA != 0u);
    uint32_t inclusivos[2] = {quantidade, faixas};
    varrer_onda_faixas(inclusivos, lane);
    if(lane == 31) { somas_ondas[0][onda] = inclusivos[0]; somas_ondas[1][onda] = inclusivos[1]; }
    __syncthreads();
    if(onda == 0) {
        uint32_t totais_ondas[2] = {lane < ONDAS_BLOCO_FAIXAS ? somas_ondas[0][lane] : 0u,
                                    lane < ONDAS_BLOCO_FAIXAS ? somas_ondas[1][lane] : 0u};
        varrer_onda_faixas(totais_ondas, lane);
        if(lane < ONDAS_BLOCO_FAIXAS) { somas_ondas[0][lane] = totais_ondas[0]; somas_ondas[1][lane] = totais_ondas[1]; }
    }
    __syncthreads();
    const uint32_t base = (onda ? somas_ondas[0][onda - 1] : 0u) + inclusivos[0] - quantidade;
    const uint32_t numero = (onda ? somas_ondas[1][onda - 1] : 0u) + inclusivos[1] - faixas;
    const uint32_t base_total = somas_ondas[0][ONDAS_BLOCO_FAIXAS - 1];
    const uint32_t faixas_total = somas_ondas[1][ONDAS_BLOCO_FAIXAS - 1];
    if(especialista < ESPECIALISTAS) {
        if(numero <= a.capacidade_faixas) a.deslocamentos[especialista] = base;
        for(uint32_t j = 0; j < faixas; ++j) {
            const uint32_t indice = numero + j;
            if(indice >= a.capacidade_faixas) break;
            const uint32_t inicio = j * TOKENS_POR_FAIXA, restante = quantidade - inicio;
            a.faixas[indice] = {especialista, base + inicio,
                restante < TOKENS_POR_FAIXA ? restante : TOKENS_POR_FAIXA, quantidade <= 8 ? 1u : 0u};
        }
    }
    if(threadIdx.x) return;
    if(faixas_total > a.capacidade_faixas) {
        atomicOr(a.erro, uint32_t(CAPACIDADE_INVALIDA));
        return;
    }
    a.deslocamentos[ESPECIALISTAS] = base_total;
    if(base_total != e.tokens * PARCELAS) {
        atomicOr(a.erro, uint32_t(CAPACIDADE_INVALIDA));
        return;
    }
    *a.numero_faixas = faixas_total;
}

/** Maior contagem de faixa pequena: o "quantidade <= 8" de prefixar_grupos_preparar_faixas, aplicado aqui ao segmento. */
constexpr uint32_t TOKENS_FAIXA_PEQUENA = 8;

/**
 * Conta ou grava as faixas de um especialista com o bit pequeno decidido por segmento de tokens.
 * @tparam GRAVAR falso só conta; verdadeiro grava as faixas a partir de numero (até a capacidade)
 * @param a contagens por ladrilho de 128 tokens (contar_rotas), lista de faixas e capacidade
 * @param especialista especialista desta thread, de 0 a 512
 * @param grupos ladrilhos de 128 tokens do bloco
 * @param gruposSegmento ladrilhos de cada segmento (tokensSegmento/128), não nulo
 * @param base primeira linha compacta do especialista (deslocamentos[especialista]); só lida com GRAVAR
 * @param numero índice da primeira faixa do especialista; só lido com GRAVAR
 * @return quantidade de faixas do especialista (a mesma nas duas instâncias)
 * @throws Nenhuma; só inteiros.
 * @llmdoc As linhas compactas do especialista seguem a ordem dos tokens (dispersar_rotas: prefixo por ladrilho e
 *   posição dentro dele), e o segmento é múltiplo de 128 tokens: as linhas de cada segmento são contíguas e vêm em
 *   ordem de segmento. Segmento com quantidade q entre 1 e TOKENS_FAIXA_PEQUENA vira uma faixa pequena de q linhas
 *   (o bloco daquele segmento sozinho teria o especialista inteiro com q tokens, pequeno = 1); segmento com mais
 *   entra numa corrida larga, cortada em faixas de TOKENS_POR_FAIXA como em prefixar_grupos_preparar_faixas,
 *   com pequeno = 0.
 *   Segmentos largos seguidos do mesmo especialista ficam na mesma corrida (faixas que cruzam a fronteira entre
 *   segmentos: a via larga não depende da composição da faixa, medido no ensaio focal M4096 e no M8B de 25/11/2026);
 *   a corrida fecha antes de uma faixa pequena e no fim, e segmento vazio não a fecha (as linhas dos vizinhos seguem
 *   contíguas). Faixas de índice a partir da capacidade não são gravadas, como em prefixar_grupos_preparar_faixas.
 */
template <bool GRAVAR>
__device__ __forceinline__ uint32_t percorrer_faixas_segmentos(const Agrupamento& a, uint32_t especialista,
    uint32_t grupos, uint32_t gruposSegmento, uint32_t base, uint32_t numero) {
    uint32_t faixas = 0, consumidas = 0, corrida = 0;
    const auto gravar = [&](uint32_t primeira, uint32_t quantidade, uint32_t pequeno) {
        if constexpr (GRAVAR) {
            const uint32_t indice = numero + faixas;
            if(indice < a.capacidade_faixas) a.faixas[indice] = {especialista, primeira, quantidade, pequeno};
        }
        ++faixas;
    };
    const auto fechar_corrida = [&]() {
        for(uint32_t inicio = 0; inicio < corrida; inicio += TOKENS_POR_FAIXA) {
            const uint32_t restante = corrida - inicio;
            gravar(base + consumidas - corrida + inicio, restante < TOKENS_POR_FAIXA ? restante : TOKENS_POR_FAIXA, 0u);
        }
        corrida = 0;
    };
    for(uint32_t inicio = 0; inicio < grupos; inicio += gruposSegmento) {
        const uint32_t fim = inicio + gruposSegmento < grupos ? inicio + gruposSegmento : grupos;
        uint32_t quantidade = 0;
        for(uint32_t grupo = inicio; grupo < fim; ++grupo)
            quantidade += a.contagens[size_t(grupo) * ESPECIALISTAS + especialista];
        if(!quantidade) continue;
        if(quantidade > TOKENS_FAIXA_PEQUENA) {
            corrida += quantidade;
            consumidas += quantidade;
            continue;
        }
        fechar_corrida();
        gravar(base + consumidas, quantidade, 1u);
        consumidas += quantidade;
    }
    fechar_corrida();
    return faixas;
}

/**
 * Prefixa ladrilhos e especialistas e emite as faixas por segmento de tokens num único lançamento.
 * @param e quantidade de tokens
 * @param a histogramas completos de contar_rotas, saídas e capacidade (capacidade_faixas_segmentos)
 * @param gruposSegmento ladrilhos de 128 tokens por segmento (16 para segmentos de 2048), não nulo
 * @return void
 * @throws Nenhuma; segmento nulo ou capacidade insuficiente vira CAPACIDADE_INVALIDA no latch inteiro.
 * @llmdoc Mesmo texto de prefixar_grupos_preparar_faixas (CTA única, thread t = especialista t, prefixos por
 *   ladrilho, totais, deslocamentos e as duas varreduras de onda), com a contagem e a gravação das faixas de cada
 *   especialista feitas por percorrer_faixas_segmentos. prefixos, totais e deslocamentos saem idênticos aos da
 *   versão de produção (só dependem das contagens); as faixas mudam só no corte e no bit pequeno, decididos por
 *   segmento, e continuam em ordem crescente de especialista (o compartilhado por último), o que preserva a
 *   indução de progresso da espera da vez na redução (a parcela anterior de um token é de especialista de ID menor,
 *   logo de faixa de índice menor). Ramo de erro como na versão de produção; o teste do segmento nulo é uniforme
 *   (argumento do kernel) e vem antes de qualquer barreira. Texto do modo 1 da candidata
 *   MOE-M4096-BITS-IGUAIS-20261125, sem o argumento do modo 2.
 */
static __global__ __launch_bounds__(TAMANHO_BLOCO_FAIXAS) void prefixar_grupos_preparar_faixas_segmentos(Entrada e,
    Agrupamento a, uint32_t gruposSegmento) {
    if(*a.erro) return;
    if(!gruposSegmento) {
        if(!threadIdx.x) atomicOr(a.erro, uint32_t(CAPACIDADE_INVALIDA));
        return;
    }
    __shared__ uint32_t somas_ondas[2][ONDAS_BLOCO_FAIXAS];
    const uint32_t especialista = threadIdx.x, onda = threadIdx.x / 32, lane = threadIdx.x % 32;
    const uint32_t grupos = (e.tokens + TOKENS_POR_GRUPO - 1) / TOKENS_POR_GRUPO;
    uint32_t quantidade = 0, faixas = 0;
    if(especialista < ESPECIALISTAS) {
        for(uint32_t grupo = 0; grupo < grupos; ++grupo) {
            const size_t indice = size_t(grupo) * ESPECIALISTAS + especialista;
            a.prefixos[indice] = quantidade;
            quantidade += a.contagens[indice];
        }
        a.totais[especialista] = quantidade;
        faixas = percorrer_faixas_segmentos<false>(a, especialista, grupos, gruposSegmento, 0u, 0u);
    }
    uint32_t inclusivos[2] = {quantidade, faixas};
    varrer_onda_faixas(inclusivos, lane);
    if(lane == 31) { somas_ondas[0][onda] = inclusivos[0]; somas_ondas[1][onda] = inclusivos[1]; }
    __syncthreads();
    if(onda == 0) {
        uint32_t totais_ondas[2] = {lane < ONDAS_BLOCO_FAIXAS ? somas_ondas[0][lane] : 0u,
                                    lane < ONDAS_BLOCO_FAIXAS ? somas_ondas[1][lane] : 0u};
        varrer_onda_faixas(totais_ondas, lane);
        if(lane < ONDAS_BLOCO_FAIXAS) { somas_ondas[0][lane] = totais_ondas[0]; somas_ondas[1][lane] = totais_ondas[1]; }
    }
    __syncthreads();
    const uint32_t base = (onda ? somas_ondas[0][onda - 1] : 0u) + inclusivos[0] - quantidade;
    const uint32_t numero = (onda ? somas_ondas[1][onda - 1] : 0u) + inclusivos[1] - faixas;
    const uint32_t base_total = somas_ondas[0][ONDAS_BLOCO_FAIXAS - 1];
    const uint32_t faixas_total = somas_ondas[1][ONDAS_BLOCO_FAIXAS - 1];
    if(especialista < ESPECIALISTAS) {
        if(numero <= a.capacidade_faixas) a.deslocamentos[especialista] = base;
        (void)percorrer_faixas_segmentos<true>(a, especialista, grupos, gruposSegmento, base, numero);
    }
    if(threadIdx.x) return;
    if(faixas_total > a.capacidade_faixas) {
        atomicOr(a.erro, uint32_t(CAPACIDADE_INVALIDA));
        return;
    }
    a.deslocamentos[ESPECIALISTAS] = base_total;
    if(base_total != e.tokens * PARCELAS) {
        atomicOr(a.erro, uint32_t(CAPACIDADE_INVALIDA));
        return;
    }
    *a.numero_faixas = faixas_total;
}

/**
 * Dispersa tokens e coeficientes na CSR, com posição estável em cada especialista.
 * @param e entradas válidas
 * @param a prefixos, deslocamentos e saídas
 * @return void
 * @throws Nenhuma; erro anterior no latch inteiro encerra o kernel sem escrita.
 * @llmdoc Máscara de 128 bits por especialista representa apenas este ladrilho;
 *   popcounts anteriores dão a posição por token, independente da ordem de CTAs.
 *   linhas[token][0..9] é ordenado por ID, não por probabilidade; shared ocupa 10.
 */
static __global__ __launch_bounds__(TAMANHO_BLOCO) void dispersar_rotas(Entrada e, Agrupamento a) {
    if(blockIdx.x == 0 && threadIdx.x == 0 && a.bilhete_porta)
        __hip_atomic_store(a.bilhete_porta, 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
    if(*a.erro) return;
    __shared__ uint32_t mascaras[ESPECIALISTAS][4];
    for(uint32_t i = threadIdx.x; i < ESPECIALISTAS * 4; i += TAMANHO_BLOCO)
        reinterpret_cast<uint32_t*>(mascaras)[i] = 0;
    __syncthreads();
    const uint32_t token = blockIdx.x * TOKENS_POR_GRUPO + threadIdx.x;
    const uint32_t onda = threadIdx.x / 32, lane = threadIdx.x % 32;
    if(token < e.tokens) {
        for(uint32_t k = 0; k < ESCOLHAS; ++k)
            atomicOr(&mascaras[e.indices[size_t(token) * ESCOLHAS + k]][onda], 1u << lane);
        atomicOr(&mascaras[ROTEADOS][onda], 1u << lane);
    }
    __syncthreads();
    if(token < e.tokens) {
        for(uint32_t k = 0; k < PARCELAS; ++k) {
            const uint32_t especialista = k == ESCOLHAS ? ROTEADOS : uint32_t(e.indices[size_t(token) * ESCOLHAS + k]);
            uint32_t posicao = __popc(mascaras[especialista][onda] & ((1u << lane) - 1u));
            for(uint32_t anterior = 0; anterior < onda; ++anterior) posicao += __popc(mascaras[especialista][anterior]);
            const uint32_t linha = a.deslocamentos[especialista] +
                a.prefixos[size_t(blockIdx.x) * ESPECIALISTAS + especialista] + posicao;
            uint32_t ordem = ESCOLHAS;
            if(k < ESCOLHAS) {
                ordem = 0;
                for(uint32_t j = 0; j < ESCOLHAS; ++j)
                    ordem += e.indices[size_t(token) * ESCOLHAS + j] < int32_t(especialista);
            }
            a.tokens[linha] = empacotar_entrada_csr(token, ordem);
            a.coeficientes[linha] = k == ESCOLHAS ? e.compartilhado[token] : e.pesos[size_t(token) * ESCOLHAS + k];
            a.linhas[size_t(token) * PARCELAS + ordem] = linha;
        }
    }
}
} // namespace moe_grande
