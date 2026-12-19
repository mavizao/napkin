/**
 * Preparação host do prefill grande B1 no Windows 395.
 *
 * Responsabilidades:
 * - admitir identidade, tokens e contexto físico de um bloco completo;
 * - consumir a antecipação CPU F9 somente para a identidade exata;
 * - ler as linhas Engram das faltas numa thread auxiliar enquanto a camada 0 é enfileirada ou,
 *   antecipada pelo dono, enquanto o draft-prefill do bloco anterior corre;
 * - vincular os destinos GPU da tabela do passo só ao bloco de mesma identidade;
 * - resolver e publicar TODOS os IDs Engram em uma única transação do dono;
 * - separar publicação de tabelas de publicação do contexto de sequência.
 *
 * @package megakernel.host_win
 * @llmdoc Não chama preparar_passo com M grande: essa API é limitada a64.
 *   Usa NivelQuente::preparar/efetivar, cujo contrato admite n<2^28. Uma resolução
 *   única protege todos os IDs distintos do bloco contra despejo. A thread
 *   auxiliar F9 só calcula hash; a thread de linhas só lê tabela e diretório e
 *   escreve o staging; LRU e HIP permanecem no consumidor dono.
 *   Observação HOST opt-in separa consumo do auxiliar e resolver sem inferir
 *   sobreposição GPU ou acrescentar uma cerca à transação existente.
 */
#pragma once
#include <array>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <future>
#include <memory>
#include <stdexcept>
#include <utility>
#include <vector>
#include "../native/gfx1151/dimensoes_modelo.h"
#include "../native/gfx1151/engram/engram_sincrono.h"
#include "../native/gfx1151/soma_cpu/antecipacao_ngram.h"
#include "../native/gfx1151/prefill_grande/contrato_prefill.h"
#include "marca_sequencia.h"

namespace megakernel::host_win {

/** @llmdoc Recibo de preparação; seu contexto ainda não foi comprometido pela execução target. */
struct EngramPrefillGrande {
    engram::PassoEngram passo;
    soma_cpu::TelemetriaAntecipacaoNgram telemetria;
    std::array<int64_t, 2> contextoFinal;
};

/**
 * Confere o pedido completo antes de submeter hash ou alterar a GPU.
 * @param pedido identidade e tokens completos do próximo bloco
 * @param capacidadeTokens contexto físico já reservado na sessão
 * @return void
 * @throws std::runtime_error forma, posição, contexto ou token fora do contrato
 * @llmdoc Não há truncamento, padding causal ou token padrão. EOS é um ID válido.
 */
inline void conferir_pedido_prefill(const soma_cpu::PedidoAntecipacaoNgram& pedido, uint64_t capacidadeTokens) {
    prefill_grande::conferir_quantidade_prefill(pedido.quantidade);
    if (pedido.tokens.size() != pedido.quantidade || pedido.posicao < 0 ||
        capacidadeTokens > uint64_t(INT32_MAX) || uint64_t(pedido.posicao) > capacidadeTokens ||
        pedido.quantidade > capacidadeTokens - uint64_t(pedido.posicao))
        throw std::runtime_error("pedido prefill grande fora da forma ou contexto físico");
    for (int64_t token : pedido.tokens)
        if (token < 0 || token >= dimensoes_modelo::VOCABULARIO) throw std::runtime_error("token prefill fora do vocabulário");
    for (int64_t token : pedido.contexto)
        if (token < 0 || token >= dimensoes_modelo::VOCABULARIO)
            throw std::runtime_error("contexto prefill fora do vocabulário");
}

/**
 * Obtém os dois últimos tokens causais após um bloco real.
 * @param pedido bloco admitido com o contexto anterior
 * @return std::array<int64_t,2> contexto posterior ao bloco
 * @throws std::runtime_error bloco vazio ou cardinalidade incoerente
 * @llmdoc Uma cauda de um token conserva o último token do contexto anterior;
 *   não acessa tokens[-1] nem cria token de padding.
 */
inline std::array<int64_t, 2> contexto_apos_prefill(const soma_cpu::PedidoAntecipacaoNgram& pedido) {
    if (!pedido.quantidade || pedido.tokens.size() != pedido.quantidade)
        throw std::runtime_error("contexto posterior exige bloco real não vazio");
    if (pedido.quantidade == 1) return {pedido.contexto[1], pedido.tokens.back()};
    return {pedido.tokens[pedido.tokens.size() - 2], pedido.tokens.back()};
}

/**
 * Submete exclusivamente o hash do bloco conhecido ao auxiliar limitado.
 * @param auxiliar worker F9 construído com constantes e EOS da tabela real
 * @param pedido identidade completa, inclusive requisição e contexto anterior
 * @param capacidadeTokens contexto físico reservado
 * @return void
 * @throws std::runtime_error pedido inválido, auxiliar ocupado ou orçamento recusado
 * @throws std::bad_alloc impossibilidade de alocar o pacote limitado
 * @llmdoc O dono pode preparar descritores independentes enquanto o hash avança;
 *   não lança o consumidor PLE com slots incompletos. Não mede ganho por construção.
 */
inline void antecipar_engram_prefill(soma_cpu::AntecipacaoNgram& auxiliar,
                                    const soma_cpu::PedidoAntecipacaoNgram& pedido, uint64_t capacidadeTokens) {
    conferir_pedido_prefill(pedido, capacidadeTokens);
    auxiliar.submeter(pedido);
}

/**
 * Engram do bloco entre o consumo do hash e a publicação antes da PLE.
 * @llmdoc A ordem dos membros é contrato: `linhas` é destruído primeiro (o
 *   std::future de std::async espera a thread auxiliar), antes de `ids`, que a
 *   thread lê. Mover o objeto não realoca `ids`; o preparo guarda o ponteiro.
 *   `pedido` é a identidade do bloco que gerou o hash: o vínculo dos destinos
 *   recusa um preparo de outro bloco, inclusive quando ele foi antecipado.
 */
struct PreparoEngramPrefillGrande {
    soma_cpu::PedidoAntecipacaoNgram pedido;                    ///< identidade completa do bloco do hash
    std::vector<int64_t> ids;                                   ///< hash do bloco, I64[M*16]
    soma_cpu::TelemetriaAntecipacaoNgram telemetria;
    int64_t* idsGPU = nullptr;                                  ///< destino conferido da tabela do passo (ids)
    int32_t* slotsGPU = nullptr;                                ///< destino conferido da tabela do passo (slots)
    /// Instantes HOST (ns do steady_clock) de início e fim da fase 1 na thread auxiliar; compartilhado com ela.
    std::shared_ptr<std::array<uint64_t, 2>> instantesLeitura;
    std::future<engram::NivelQuente::PreparoResolver> linhas;  ///< fase 1 do resolver na thread auxiliar
};

/**
 * Lê o relógio monotônico do HOST em nanossegundos.
 * @return uint64_t ns do steady_clock, a base dos carimbos do prefill (carimbos_abertura, perfil_HOST_E3)
 * @throws Nenhuma
 * @llmdoc Só instrumentação da linha engram_leitura_linhas.
 */
inline uint64_t instante_leitura_ns() noexcept {
    return uint64_t(std::chrono::duration_cast<std::chrono::nanoseconds>(
        std::chrono::steady_clock::now().time_since_epoch()).count());
}

/**
 * Consome o hash e começa a ler as linhas Engram das faltas numa thread auxiliar.
 * @param auxiliar worker que recebeu este pedido completo
 * @param pedido identidade exata do bloco, não uma cópia de identificação antiga
 * @param capacidadeTokens contexto físico reservado
 * @param tabela tabela PLE real, já aberta, viva até publicar_engram_prefill
 * @param quente dono único do nível quente compartilhado com decode, vivo até publicar_engram_prefill
 * @return PreparoEngramPrefillGrande hash consumido e fase 1 do resolver em andamento, sem destinos GPU
 * @throws std::runtime_error identidade, capacidade ou hash inválido (antes de qualquer GPU)
 * @throws std::system_error thread auxiliar não criada
 * @llmdoc Consome o hash e reserva o staging do pior caso na thread dona; a
 *   thread auxiliar só executa NivelQuente::preparar (plano sem mutar e cópia das
 *   linhas da tabela para o staging, sem GPU). Não toca a arena nem a GPU, então
 *   pode ser chamada antes do draft-prefill do bloco anterior, com o resíduo
 *   ainda cedido. Enquanto o preparo existe, a thread dona só pode enfileirar
 *   trabalho de GPU que não lê o nível quente nem a tabela do passo, e não pode
 *   chamar o nível quente; o plano vale para o diretório do instante da chamada
 *   e o efetivar recusa o preparo se outro resolver acontecer no meio. A thread
 *   auxiliar carimba início e fim da fase 1 em instantesLeitura (só instrumentação).
 */
inline PreparoEngramPrefillGrande iniciar_linhas_engram_prefill(soma_cpu::AntecipacaoNgram& auxiliar,
    const soma_cpu::PedidoAntecipacaoNgram& pedido, uint64_t capacidadeTokens,
    const engram::TabelaPLE& tabela, engram::NivelQuente& quente) {
    conferir_pedido_prefill(pedido, capacidadeTokens);
    const uint64_t n = prefill_grande::multiplicar_bytes(pedido.quantidade, engram::CABECAS);
    if (n >= (1ull << 28)) throw std::runtime_error("bloco prefill além dos índices u32 do Engram");
    auto pacote = prefill_grande::medir_HOST_prefill("Engram_consumo_antecipacao", [&] {
        return auxiliar.obter(pedido);
    });
    if (!pacote || pacote->ids.size() != n)
        throw std::runtime_error("hash antecipado do prefill com tamanho divergente");
    PreparoEngramPrefillGrande preparo;
    preparo.pedido = pedido;
    preparo.telemetria = pacote->telemetria;
    preparo.ids = std::move(pacote->ids);
    quente.reservar_preparo(size_t(n), true);
    const int64_t* ids = preparo.ids.data();
    auto instantes = std::make_shared<std::array<uint64_t, 2>>();
    preparo.instantesLeitura = instantes;
    preparo.linhas = std::async(std::launch::async, [&quente, &tabela, ids, n, instantes] {
        (*instantes)[0] = instante_leitura_ns();
        auto planejado = quente.preparar(ids, size_t(n), tabela, true);
        (*instantes)[1] = instante_leitura_ns();
        return planejado;
    });
    return preparo;
}

/**
 * Confere a identidade do preparo e vincula os destinos GPU da tabela do passo.
 * @param preparo devolvido por iniciar_linhas_engram_prefill, ainda sem destinos
 * @param pedido identidade exata do bloco em execução
 * @param idsGPU destino I64[M*16] estável durante o bloco
 * @param bytesIDs capacidade efetiva de idsGPU
 * @param slotsGPU destino I32[M*16] estável durante o bloco
 * @param bytesSlots capacidade efetiva de slotsGPU
 * @return void
 * @throws std::runtime_error preparo de outro bloco, já vinculado, sem fase 1 ou destinos ausentes, desalinhados,
 *   curtos ou sobrepostos
 * @llmdoc Só metadados HOST: nada é escrito nos destinos antes do efetivar, já
 *   com a GPU parada. A identidade compara requisição, posição, quantidade,
 *   contexto n-gram e todos os tokens; divergência é erro, nunca reaproveitamento.
 */
inline void vincular_destinos_engram_prefill(PreparoEngramPrefillGrande& preparo,
    const soma_cpu::PedidoAntecipacaoNgram& pedido, int64_t* idsGPU, uint64_t bytesIDs,
    int32_t* slotsGPU, uint64_t bytesSlots) {
    const auto& origem = preparo.pedido;
    if (!preparo.linhas.valid() || preparo.idsGPU || preparo.slotsGPU ||
        origem.requisicao != pedido.requisicao || origem.posicao != pedido.posicao ||
        origem.quantidade != pedido.quantidade || origem.contexto != pedido.contexto ||
        origem.tokens != pedido.tokens)
        throw std::runtime_error("preparo Engram de outro bloco prefill ou já vinculado");
    const uint64_t n = prefill_grande::multiplicar_bytes(pedido.quantidade, engram::CABECAS);
    const uint64_t idsNecessarios = prefill_grande::multiplicar_bytes(n, sizeof(int64_t));
    const uint64_t slotsNecessarios = prefill_grande::multiplicar_bytes(n, sizeof(int32_t));
    if (!idsGPU || !slotsGPU || bytesIDs < idsNecessarios || bytesSlots < slotsNecessarios ||
        (reinterpret_cast<uintptr_t>(idsGPU) & 7u) || (reinterpret_cast<uintptr_t>(slotsGPU) & 3u))
        throw std::runtime_error("tabela GPU do prefill ausente, desalinhada ou curta");
    const uint64_t enderecoIDs = reinterpret_cast<uintptr_t>(idsGPU);
    const uint64_t enderecoSlots = reinterpret_cast<uintptr_t>(slotsGPU);
    const uint64_t fimIDs = prefill_grande::somar_bytes(enderecoIDs, idsNecessarios);
    const uint64_t fimSlots = prefill_grande::somar_bytes(enderecoSlots, slotsNecessarios);
    if (enderecoIDs < fimSlots && enderecoSlots < fimIDs)
        throw std::runtime_error("IDs e slots do prefill não podem compartilhar armazenamento");
    preparo.idsGPU = idsGPU; preparo.slotsGPU = slotsGPU;
}

/**
 * Conclui a fase 1 e publica a tabela Engram inteira antes do primeiro consumidor PLE.
 * @param preparo de iniciar_linhas_engram_prefill para este pedido, já vinculado por vincular_destinos_engram_prefill
 * @param pedido identidade exata corrente
 * @param quente o mesmo nível quente do preparo
 * @param mutacaoIniciada recebe true antes da mutação do diretório
 * @param noFluxo false: efetivar com a GPU parada (caminho de sempre); true: efetivar_no_fluxo em fluxoPublicacao
 *   (opt-in prefill_publicacao_engram=fluxo), sem cerca do device e sem esperar a gravação
 * @param fluxoPublicacao stream do prefill onde a gravação entra quando noFluxo; o stream nulo é o do prefill de
 *   produção e é válido (a escolha é noFluxo, nunca o valor do stream); ignorado com noFluxo false
 * @return EngramPrefillGrande IDs, slots, contagens e contexto final ainda não comprometido
 * @throws std::runtime_error erro da fase 1 (id, capacidade, linha NaN), destinos não vinculados, identidade ou
 *   publicação
 * @throws std::bad_alloc slots não alocáveis
 * @llmdoc NivelQuente::preparar conferiu todos os IDs e a cardinalidade ANTES da
 *   mutação; efetivar impõe a GPU parada (espera também o trabalho já enfileirado
 *   pela thread dona), protege todos os acertos antes de admitir faltas e grava
 *   faltas, IDs e slots em uma transação. Não se resolve em fatias: uma fatia
 *   posterior poderia despejar uma linha ainda necessária pela primeira. Uma falha
 *   HIP envenena o cache; o erro propaga sem fallback. O contexto final só avança
 *   após o target concluir. Mesmos bytes publicados da transação única anterior. Com noFluxo, a
 *   gravação entra no stream do prefill antes da PLE enfileirada a seguir e o LRU corre enquanto a camada 0
 *   ainda roda na GPU; o bloco anterior terminou com hipStreamSynchronize no concluir, então nenhum leitor do
 *   nível quente está em voo (contrato de NivelQuente::efetivar_no_fluxo).
 *   Depois da fase 1 publica no stderr a linha engram_leitura_linhas (janela da thread auxiliar, faltas e fatias),
 *   só instrumentação, sem efeito sobre bytes ou ordem.
 */
inline EngramPrefillGrande publicar_engram_prefill(PreparoEngramPrefillGrande& preparo,
    const soma_cpu::PedidoAntecipacaoNgram& pedido, engram::NivelQuente& quente, bool& mutacaoIniciada,
    bool noFluxo, hipStream_t fluxoPublicacao) {
    if (!preparo.linhas.valid()) throw std::runtime_error("Engram do prefill sem preparo em andamento");
    if (!preparo.idsGPU || !preparo.slotsGPU) throw std::runtime_error("Engram do prefill sem destinos GPU vinculados");
    const auto planejado = prefill_grande::medir_HOST_prefill("Engram_espera_linhas_auxiliar", [&] {
        return preparo.linhas.get();
    });
    if (!preparo.instantesLeitura) throw std::runtime_error("Engram do prefill sem instantes da leitura das linhas");
    const auto& leitura = *preparo.instantesLeitura;
    if (std::fprintf(stderr, "engram_leitura_linhas requisicao=%llu posicao=%lld inicio_preparar_HOST_ns=%llu "
            "fim_preparar_HOST_ns=%llu faltas=%zu fatias=%zu escopo=thread_auxiliar_preparar_com_plano_e_linhas%s\n",
            (unsigned long long)pedido.requisicao, (long long)pedido.posicao, (unsigned long long)leitura[0],
            (unsigned long long)leitura[1], planejado.ids_faltas.size(),
            engram::TabelaPLE::fatias_leitura(planejado.ids_faltas.size()), marca_sequencia_stderr()) < 0)
        throw std::runtime_error("linha engram_leitura_linhas não publicável");
    EngramPrefillGrande resultado;
    resultado.telemetria = preparo.telemetria;
    resultado.passo.ids = std::move(preparo.ids);
    const size_t n = resultado.passo.ids.size();
    if (n != prefill_grande::multiplicar_bytes(pedido.quantidade, engram::CABECAS))
        throw std::runtime_error("preparo Engram de outro pedido prefill");
    resultado.passo.slots.resize(n);
    mutacaoIniciada = true;
    resultado.passo.contagem = prefill_grande::medir_HOST_prefill("Engram_efetivar_integral", [&] {
        return noFluxo ?
            quente.efetivar_no_fluxo(planejado, resultado.passo.ids.data(), n, resultado.passo.slots.data(),
                                     preparo.idsGPU, preparo.slotsGPU, fluxoPublicacao) :
            quente.efetivar(planejado, resultado.passo.ids.data(), n, resultado.passo.slots.data(),
                            preparo.idsGPU, preparo.slotsGPU);
    });
    resultado.contextoFinal = contexto_apos_prefill(pedido);
    return resultado;
}

}  // namespace megakernel::host_win
