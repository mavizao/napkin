/**
 * Reúso estático de memória por lifetime do prefill externo maior que64.
 *
 * Responsabilidades: representar simultaneidade das fases do executor, colorir
 * bancos alinhados e provar que nenhum par simultâneo sobrepõe bytes.
 * @package megakernel.prefill_grande
 * @llmdoc Só capacidades/metadados HOST, sem estimar alocabilidade, residência,
 * tempo ou valores do modelo. Não divide tokens/camadas nem altera kernels.
 * Requer todos os lançamentos na mesma cadeia ordenada, sem trabalho concorrente. A primeira metade da projeção
 * de saída GDN roda junto com a segunda metade da recorrência; por isso SAIDA_MOE vive também em RECORRENCIA,
 * disjunta de PROJECAO e TEMP_RECORRENCIAS. A combinação HC da camada que precede a PLE é feita dentro dela: HC_B
 * (x'), SAIDA_MOE (y) e HC_INJECAO (logits) vivem também em PLE, e o scratch PLE começa depois de HC_B (no lugar do
 * scratch MoE, que não vive em PLE) para não sobrepor x'. A segunda metade da entrada GDN roda junto com a primeira
 * faixa da recorrência; por isso ENTRADA_DENSA vive também em RECORRENCIA, disjunta de ATENCAO, SAIDA_MOE e
 * TEMP_RECORRENCIAS.
 */
#pragma once
#include <algorithm>
#include <array>
#include <numeric>
#include <memory>
#include <string>
#include <vector>
#include "orcamento_prefill.h"
#include "../dimensoes_modelo.h"

namespace megakernel::prefill_grande {
/** @llmdoc Fases ordenadas de uma camada e das fronteiras PLE/cabeça. */
enum class FaseMemoriaPrefill : uint32_t {
    NORMA_ATENCAO, MISTURADOR_ATENCAO, DENSA_ENTRADA, RECORRENCIA,
    DENSA_SAIDA, ATUALIZAR_ATENCAO, MISTURADOR_MOE, MOE, COMBINAR_MOE,
    PLE, NORMA_FINAL, MISTURADOR_FINAL, CABECA, CONSUMIDOR_HC, TOTAL
};
/** @llmdoc Scratch de cada classe, sem somar classes que não coexistem. */
enum class ClasseTemporariaPrefill : uint32_t { HC, MOE, RECORRENCIAS, PLE, SAIDA, TOTAL };

/**
 * Converte uma fase em bit de simultaneidade.
 * @param fase etapa do contrato
 * @return uint32_t bit único
 * @throws Não lança.
 * @llmdoc Não representa duração nem dependência medida.
 */
inline constexpr uint32_t bit_fase(FaseMemoriaPrefill fase) { return 1u << uint32_t(fase); }

/** @llmdoc Intervalo lógico e conjunto de fases em que o conteúdo deve sobreviver. */
struct BancoVivoPrefill {
    std::string nome;
    uint64_t bytes=0,deslocamento=0;
    uint32_t fases=0;
    bool fixado=false;
};

/** @llmdoc Compatibilidade dos bancos comuns e cinco temporariosPorClasse com endereços por fase. */
struct PlanoMemoriaPorFases {
    PlanoMemoriaPrefill comum{};
    std::array<FaixaPrefill,uint32_t(ClasseTemporariaPrefill::TOTAL)> temporarios{};
    std::vector<BancoVivoPrefill> vidas;
};

/**
 * Confere intervalos segundo simultaneidade, não segundo ordem de enumeração.
 * @param plano layout já colorido
 * @return void
 * @throws std::runtime_error banco fora da arena ou sobreposição simultânea
 * @llmdoc PLE mantém HC_A como entrada e saída ponto a ponto. HC_B vive somente
 * da atualização de atenção à combinação MoE e na PLE, que lê x' dele. O scratch MoE vive até a combinação
 * MoE, que lê as parcelas enquanto grava HC_A, o normado e os contadores do HC
 * baixo seguinte: todos ficam disjuntos.
 */
inline void conferir_vidas_prefill(const PlanoMemoriaPorFases& plano) {
    for(size_t i=0;i<plano.vidas.size();++i) {
        const auto& a=plano.vidas[i];
        if(!a.bytes || !a.fases || a.deslocamento%256 ||
           a.deslocamento>plano.comum.bytes || a.bytes>plano.comum.bytes-a.deslocamento)
            throw std::runtime_error("phased bank outside the arena: "+a.nome);
        for(size_t j=0;j<i;++j) {
            const auto& b=plano.vidas[j];
            if((a.fases&b.fases) && a.deslocamento<somar_bytes(b.deslocamento,b.bytes) &&
               b.deslocamento<somar_bytes(a.deslocamento,a.bytes))
                throw std::runtime_error("overlapping simultaneous lifetimes: "+a.nome+" / "+b.nome);
        }
    }
}

/**
 * Dimensiona o mesmo programa com buffers mortos reutilizados entre fases.
 * @param tokens bloco externo inteiro, maior que64
 * @param temporarios orçamentos canônicos dos cinco operadores
 * @return PlanoMemoriaPorFases com simultaneidade conferida e capacidade inteira
 * @throws std::runtime_error forma, overflow ou conflito de lifetime
 * @llmdoc Os mesmos dois resíduos são usados: atenção produz B, MoE produz A,
 * portanto cada camada começa/termina em A. PLE fecha in-place em A, operação já
 * permitido por fechar_residuo_PLE; nenhum valor é arredondado ou copiado de modo distinto.
 * Pins reservam HC_A em0, HC_B após HC_A e o scratch MoE após HC_B, vivo em MOE e
 * COMBINAR_MOE: a combinação fundida (soma das parcelas + combinação HC + norma
 * seguinte) lê as parcelas e o mapa do scratch e grava HC_A, o NORMADO e os
 * contadores do TEMP_HC no mesmo kernel, então NORMADO e TEMP_HC também vivem em
 * COMBINAR_MOE. Os demais bancos recebem primeiro intervalo compatível, em
 * ordem de capacidade. HC_B, SAIDA_MOE e HC_INJECAO vivem também em PLE e o
 * scratch PLE começa após HC_B, onde começa o scratch MoE (os dois nunca vivem
 * juntos); a arena pode crescer pelo que o scratch PLE passar do fim do scratch
 * MoE e pela recolocação dos bancos vivos em PLE.
 */
inline PlanoMemoriaPorFases planejar_memoria_por_fases(uint32_t tokens,const TemporariosPrefill& temporarios) {
    conferir_quantidade_prefill(tokens);
    if(tokens<=64) throw std::runtime_error("phased layout is exclusive to blocks larger than64");
    using F=FaseMemoriaPrefill;
    const auto fases=[](std::initializer_list<F> lista) {
        uint32_t bits=0;for(auto fase:lista) bits|=bit_fase(fase);return bits;
    };
    const uint32_t todas=(1u<<uint32_t(F::TOTAL))-1;
    PlanoMemoriaPorFases plano;plano.comum.tokens=tokens;
    std::array<uint32_t,uint32_t(BancoPrefill::TOTAL)> comuns{};
    std::array<uint32_t,uint32_t(ClasseTemporariaPrefill::TOTAL)> temporariosPorClasse{};
    const auto adicionar=[&](const std::string& nome,uint64_t bytes,uint32_t vivos,bool fixado=false,uint64_t deslocamento=0) {
        if(!bytes || !vivos) throw std::runtime_error("phased bank empty: "+nome);
        const auto id=uint32_t(plano.vidas.size());
        plano.vidas.push_back({nome,bytes,deslocamento,vivos,fixado});return id;
    };
    const auto comum=[&](BancoPrefill banco,const char* nome,uint64_t bytes,uint32_t vivos,bool fixado=false,uint64_t deslocamento=0) {
        comuns[uint32_t(banco)]=adicionar(nome,bytes,vivos,fixado,deslocamento);
    };
    const uint64_t HC=multiplicar_bytes(tokens,dimensoes_modelo::HC_LARGURA*4);
    // Bancos lidos pela combinação HC feita dentro da PLE (normar_porta_combinando_PLE).
    const uint32_t combinacaoNaPLE=bit_fase(F::PLE);
    const uint64_t inicioTemporariosPLE=somar_bytes(alinhar_bytes(HC),alinhar_bytes(HC));
    comum(BancoPrefill::RESIDUO_A,"RESIDUO_A",HC,
        fases({F::NORMA_ATENCAO,F::MISTURADOR_ATENCAO,F::DENSA_ENTRADA,F::RECORRENCIA,F::DENSA_SAIDA,
               F::ATUALIZAR_ATENCAO,F::COMBINAR_MOE,F::PLE,F::NORMA_FINAL,F::MISTURADOR_FINAL,F::CABECA,F::CONSUMIDOR_HC}),true,0);
    comum(BancoPrefill::RESIDUO_B,"RESIDUO_B",HC,
        fases({F::ATUALIZAR_ATENCAO,F::MISTURADOR_MOE,F::MOE,F::COMBINAR_MOE})|combinacaoNaPLE,true,alinhar_bytes(HC));
    comum(BancoPrefill::NORMADO,"NORMADO",multiplicar_bytes(tokens,dimensoes_modelo::PASSO_NORMADO*2),
        fases({F::NORMA_ATENCAO,F::MISTURADOR_ATENCAO,F::ATUALIZAR_ATENCAO,F::MISTURADOR_MOE,F::COMBINAR_MOE,
               F::NORMA_FINAL,F::MISTURADOR_FINAL}));
    // A segunda metade da entrada GDN lê o x de ENTRADA_DENSA enquanto a primeira faixa da recorrência roda.
    const uint32_t entradaNaRecorrencia=bit_fase(F::RECORRENCIA);
    comum(BancoPrefill::ENTRADA_DENSA,"ENTRADA_DENSA",multiplicar_bytes(tokens,dimensoes_modelo::PASSO_ENTRADA_DENSA*2),
        fases({F::MISTURADOR_ATENCAO,F::DENSA_ENTRADA,F::MISTURADOR_MOE,F::MOE,F::MISTURADOR_FINAL,F::CABECA})|
        entradaNaRecorrencia);
    comum(BancoPrefill::HC_BAIXO,"HC_BAIXO",multiplicar_bytes(tokens,dimensoes_modelo::HC_POSTO*2),
        fases({F::MISTURADOR_ATENCAO,F::MISTURADOR_MOE,F::MISTURADOR_FINAL}));
    comum(BancoPrefill::HC_INJECAO,"HC_INJECAO",multiplicar_bytes(tokens,dimensoes_modelo::HC_RAMOS*4),
        fases({F::MISTURADOR_ATENCAO,F::DENSA_ENTRADA,F::RECORRENCIA,F::DENSA_SAIDA,
               F::ATUALIZAR_ATENCAO,F::MISTURADOR_MOE,F::MOE,F::COMBINAR_MOE})|combinacaoNaPLE);
    comum(BancoPrefill::PROJECAO,"PROJECAO",multiplicar_bytes((tokens + 15u) & ~15u,dimensoes_modelo::PROJECAO_ENTRADA_LINHAS*4),
        fases({F::DENSA_ENTRADA,F::RECORRENCIA}));
    comum(BancoPrefill::ATENCAO,"ATENCAO",multiplicar_bytes(tokens,dimensoes_modelo::SAIDA_MISTURADOR*2),fases({F::RECORRENCIA,F::DENSA_SAIDA}));
    comum(BancoPrefill::SAIDA_MOE,"SAIDA_MOE",multiplicar_bytes(tokens,dimensoes_modelo::OCULTO*4),
        fases({F::RECORRENCIA,F::DENSA_SAIDA,F::ATUALIZAR_ATENCAO,F::MOE,F::COMBINAR_MOE})|combinacaoNaPLE);
    comum(BancoPrefill::TOKENS,"TOKENS",multiplicar_bytes(tokens,8),todas);
    comum(BancoPrefill::COMPRIMENTOS,"COMPRIMENTOS",multiplicar_bytes(tokens,4),todas);
    comum(BancoPrefill::ENGRAM_IDS,"ENGRAM_IDS",multiplicar_bytes(tokens,16*8),todas);
    comum(BancoPrefill::ENGRAM_SLOTS,"ENGRAM_SLOTS",multiplicar_bytes(tokens,16*4),todas);
    comum(BancoPrefill::ERRO_MOE,"ERRO_MOE",4,todas);
    temporariosPorClasse[uint32_t(ClasseTemporariaPrefill::HC)]=adicionar("TEMP_HC",temporarios.HC,
        fases({F::MISTURADOR_ATENCAO,F::MISTURADOR_MOE,F::COMBINAR_MOE,F::MISTURADOR_FINAL}));
    temporariosPorClasse[uint32_t(ClasseTemporariaPrefill::MOE)]=adicionar("TEMP_MOE",temporarios.MoE,
        fases({F::MOE,F::COMBINAR_MOE}),true,somar_bytes(alinhar_bytes(HC),alinhar_bytes(HC)));
    temporariosPorClasse[uint32_t(ClasseTemporariaPrefill::RECORRENCIAS)]=adicionar("TEMP_RECORRENCIAS",temporarios.recorrencias,bit_fase(F::RECORRENCIA));
    temporariosPorClasse[uint32_t(ClasseTemporariaPrefill::PLE)]=adicionar("TEMP_PLE",temporarios.PLE,bit_fase(F::PLE),true,inicioTemporariosPLE);
    temporariosPorClasse[uint32_t(ClasseTemporariaPrefill::SAIDA)]=adicionar("TEMP_SAIDA",temporarios.saida,bit_fase(F::CABECA));
    std::vector<uint32_t> ordem(plano.vidas.size());std::iota(ordem.begin(),ordem.end(),0u);
    std::stable_sort(ordem.begin(),ordem.end(),[&](uint32_t a,uint32_t b) {
        return plano.vidas[a].bytes>plano.vidas[b].bytes;
    });
    std::vector<uint32_t> colocados;
    for(uint32_t id=0;id<plano.vidas.size();++id) if(plano.vidas[id].fixado) colocados.push_back(id);
    for(auto id:ordem) {
        auto& banco=plano.vidas[id];if(banco.fixado) continue;
        uint64_t inicio=0;
        for(;;) {
            uint64_t proximo=inicio;
            for(auto anterior:colocados) {
                const auto& outro=plano.vidas[anterior];
                if((banco.fases&outro.fases) && inicio<somar_bytes(outro.deslocamento,outro.bytes) &&
                   outro.deslocamento<somar_bytes(inicio,banco.bytes))
                    proximo=std::max(proximo,alinhar_bytes(somar_bytes(outro.deslocamento,outro.bytes)));
            }
            if(proximo==inicio) break;
            inicio=proximo;
        }
        banco.deslocamento=inicio;colocados.push_back(id);
    }
    for(const auto& banco:plano.vidas)
        plano.comum.bytes=std::max(plano.comum.bytes,alinhar_bytes(somar_bytes(banco.deslocamento,banco.bytes)));
    for(uint32_t id=0;id<uint32_t(BancoPrefill::TEMPORARIOS);++id) {
        const auto& banco=plano.vidas[comuns[id]];
        plano.comum.bancos[id]={banco.deslocamento,banco.bytes};
    }
    for(uint32_t id=0;id<temporariosPorClasse.size();++id) {
        const auto& banco=plano.vidas[temporariosPorClasse[id]];
        plano.temporarios[id]={banco.deslocamento,banco.bytes};
    }
    plano.comum.bancos[uint32_t(BancoPrefill::TEMPORARIOS)]=plano.temporarios[uint32_t(ClasseTemporariaPrefill::MOE)];
    conferir_vidas_prefill(plano);
    return plano;
}

/**
 * Seleciona o plano realmente usado pelo executor, conservando o legado até64.
 * @param contrato forma e posição reais dos operadores
 * @param capacidadeTokens contexto físico reservado
 * @param blocosCabeca grade explícita da cabeça
 * @param fases recebe metadados somente quando M é maior que64
 * @return plano dos bancos comuns com capacidade admitida
 * @throws std::runtime_error forma/planejamento incompatível
 * @llmdoc Em M<=64 chama exatamente os planejadores antigos com a posição real.
 * Em M>64 orçamento usa o maior fim de contexto; os operadores continuam
 * recebendo o contrato real, sem trocar máscara/partes/tiles/aritmética.
 */
inline PlanoMemoriaPrefill planejar_memoria_executor(const prefill_recorrencias::ContratoBloco& contrato,
    uint32_t capacidadeTokens,uint32_t blocosCabeca,std::unique_ptr<PlanoMemoriaPorFases>& fases) {
    if(contrato.tokens<=64) {
        fases.reset();
        return planejar_memoria(contrato.tokens,planejar_temporarios(contrato,blocosCabeca));
    }
    const auto maior=prefill_recorrencias::montar_contrato_bloco(contrato.tokens,
        capacidadeTokens-contrato.tokens,capacidadeTokens,contrato.janela,contrato.partes,contrato.tiles_por_parte);
    fases=std::make_unique<PlanoMemoriaPorFases>(planejar_memoria_por_fases(contrato.tokens,
        planejar_temporarios(maior,blocosCabeca)));
    return fases->comum;
}

/**
 * Resolve o scratch da classe sem alterar os parâmetros legados até64.
 * @param plano bancos comuns admitidos
 * @param fases metadados grandes, ou nullptr no legado
 * @param classe operador que usará o scratch
 * @return FaixaPrefill relativa à arena
 * @throws std::runtime_error classe inválida
 * @llmdoc No legado todas as classes recebem EXATAMENTE a mesma faixa/capacidade
 * TEMPORARIOS antiga. Não acrescenta alocação nem alias para M<=64.
 */
inline FaixaPrefill temporario_prefill(const PlanoMemoriaPrefill& plano,const PlanoMemoriaPorFases* fases,
                                     ClasseTemporariaPrefill classe) {
    if(uint32_t(classe)>=uint32_t(ClasseTemporariaPrefill::TOTAL))
        throw std::runtime_error("invalid prefill temporary class");
    return fases ? fases->temporarios[uint32_t(classe)] : plano.bancos[uint32_t(BancoPrefill::TEMPORARIOS)];
}

/**
 * Admite uma arena física já reservada para o layout por fases.
 * @param plano capacidades e lifetimes previamente montados
 * @param endereco endereço real do banco, sem desreferenciar
 * @param capacidade bytes efetivamente reservados
 * @return void
 * @throws std::runtime_error arena nula/desalinhada/curta ou lifetime inválido
 * @llmdoc Não prova alocabilidade física; só admite o endereço que o owner já alocou.
 */
inline void conferir_arena_por_fases(const PlanoMemoriaPorFases& plano,uint64_t endereco,uint64_t capacidade) {
    if(!endereco || endereco%256 || capacidade<plano.comum.bytes)
        throw std::runtime_error("phased arena missing, misaligned or short");
    (void)somar_bytes(endereco,plano.comum.bytes);
    conferir_vidas_prefill(plano);
}
} // namespace megakernel::prefill_grande
