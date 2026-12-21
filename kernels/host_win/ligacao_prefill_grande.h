/**
 * Ligação do prefill grande aos pesos e aos estados reais do decode.
 *
 * Responsabilidades:
 * - resolver pesos pelo Plano carregado e pelos vínculos do programa;
 * - conferir os 277 estados do alvo, seus aliases e a paginação B1;
 * - montar ModeloPrefill sem alocar pesos, caches ou estados substitutos;
 * - derivar os controles GDN de cada bloco dos controles HOST vivos;
 * - reaproveitar, por opção do dono, a ligação estática entre blocos e refazer só os controles;
 * - preparar a publicação atômica dos controles HOST após conclusão da GPU;
 * - chamar, na rota M8B, o executor M8B e publicar os controles avançados por todos os sub-blocos.
 *
 * @package megakernel.host_win
 * @llmdoc Usa nomes de programa_estatico_alvo::nome_manifesto_395, não os
 *   estados legados de montar_plano. Endereços são metadados: não há leitura
 *   de device, lançamento, teste numérico ou prova de residência neste módulo.
 */
#pragma once
#include <array>
#include <cstdint>
#include <map>
#include <set>
#include "estado_vaga_qwen_hip.h"
#include "../native/gfx1151/dimensoes_modelo.h"
#include "../native/gfx1151/prefill_grande/executor_prefill.h"

namespace megakernel::host_win {

/** @llmdoc Fatia comprimida Delta-E8M0 (endereço device alinhado a 16 B + tamanho comprimido em bytes). */
struct FatiaDeltaE8M0Prefill {
    const uint8_t* ptr = nullptr;
    uint32_t bytes = 0;
};

/**
 * Overlay opcional de sessão para vincular os bancos MoE comprimidos `Delta-E8M0` sobre `ModeloPrefill` sem mutar os
 * metadados imutáveis do `Plano` compartilhado.
 * @llmdoc Mantém todas as projeções densas (`entrada` e `saida`) em `E8M0` bruto (zero rascunhos L2 e zero lançamentos
 *   extras de descompressão no prefill).
 */
struct OverlayDeltaE8M0Prefill {
    std::array<FatiaDeltaE8M0Prefill, dimensoes_modelo::CAMADAS> moe_gs{};
    std::array<FatiaDeltaE8M0Prefill, dimensoes_modelo::CAMADAS> moe_us{};
    std::array<FatiaDeltaE8M0Prefill, dimensoes_modelo::CAMADAS> moe_ds{};
};

/**
 * Aplica o `OverlayDeltaE8M0Prefill` sobre um `ModeloPrefill` recém-ligado.
 *
 * @param modelo modelo do prefill grande ligado ao `Plano`
 * @param overlay bancos MoE comprimidos `Delta-E8M0` da sessão
 * @return void
 * @throws std::runtime_error fatia MoE ausente em alguma camada
 * @llmdoc Preserva 100% das verificações de `ligar_prefill_grande` sobre o `Plano` compartilhado antes de substituir
 *   exclusivamente os ponteiros de escala `E8M0` dos especialistas MoE pelas fatias `Delta-E8M0` da sessão.
 */
inline void aplicar_overlay_delta_e8m0_prefill(prefill_grande::ModeloPrefill& modelo,
                                               const OverlayDeltaE8M0Prefill& overlay) {
    constexpr uint64_t BYTES_BRUTOS_MOE =
        uint64_t(dimensoes_modelo::MOE_LINHAS_ROTEADOR) *
        (uint64_t(dimensoes_modelo::MOE_INTERMEDIARIO) * uint64_t(dimensoes_modelo::OCULTO) / 32ull);
    constexpr uint32_t NUM_SB_MOE_ESPERADO =
        mxfp4_delta_e8m0::contar_superblocos_delta_e8m0(uint32_t(BYTES_BRUTOS_MOE));
    constexpr uint64_t MIN_BYTES_DELTA_MOE =
        mxfp4_delta_e8m0::calcular_bytes_banco_delta_e8m0(NUM_SB_MOE_ESPERADO, 0u);
    for (uint32_t i = 0; i < dimensoes_modelo::CAMADAS; ++i) {
        auto& c = modelo.camadas[i];
        if (!overlay.moe_gs[i].ptr || !overlay.moe_us[i].ptr || !overlay.moe_ds[i].ptr ||
            overlay.moe_gs[i].bytes < MIN_BYTES_DELTA_MOE ||
            overlay.moe_us[i].bytes < MIN_BYTES_DELTA_MOE ||
            overlay.moe_ds[i].bytes < MIN_BYTES_DELTA_MOE) {
            throw std::runtime_error("prefill Delta-E8M0: compressed MoE bank missing or truncated at layer " +
                                     std::to_string(i));
        }
        c.especialistas.escala_porta = overlay.moe_gs[i].ptr;
        c.especialistas.bytes_escala_porta_delta = overlay.moe_gs[i].bytes;
        c.especialistas.escala_expansao = overlay.moe_us[i].ptr;
        c.especialistas.bytes_escala_expansao_delta = overlay.moe_us[i].bytes;
        c.especialistas.escala_reducao = overlay.moe_ds[i].ptr;
        c.especialistas.bytes_escala_reducao_delta = overlay.moe_ds[i].bytes;
        c.especialistas.escala_delta_e8m0 = true;
    }
}

/** @llmdoc Vista emprestada de um programa alvo já carregado; não possui os bancos. */
struct ProgramaPrefillCompartilhado {
    const std::vector<Ligacao>& ligacoes;
    const std::vector<uint64_t>& enderecos;
    ControlesGDN& controles;
};

/** @llmdoc Estado físico único, apesar de aparecer nos manifestos de várias formas. */
struct EstadoPrefillCompartilhado {
    std::string nome;
    uint32_t tipo;
    uint64_t elementos;
    uint64_t endereco;
};

/** @llmdoc Marca de camada sem vínculo `.gdn.controle` (camadas QSA) em buffersControleGDN. */
constexpr uint32_t SEM_CONTROLE_GDN_PREFILL = UINT32_MAX;

/**
 * @llmdoc Modelo emprestado e inventário completo; conservar os donos vivos até consumir o resíduo.
 *   buffersControleGDN guarda, por forma e camada, o id do vínculo `.gdn.controle` já conferido na ligação
 *   completa; derivar_controles_GDN_prefill usa esses ids para refazer só os controles de um bloco.
 */
struct LigacaoPrefillGrande {
    prefill_grande::ModeloPrefill modelo{};
    std::vector<EstadoPrefillCompartilhado> estados;
    uint32_t capacidadeTokens = 0;
    uint32_t capacidadeRegistros = 0;
    std::vector<std::array<uint32_t, dimensoes_modelo::CAMADAS>> buffersControleGDN;  ///< um arranjo por forma, na ordem de `programas`
};

/** @llmdoc Índice de um manifesto carregado, com validação estrutural antes da resolução. */
class IndicePrefillGrande {
    const ProgramaPrefillCompartilhado& programa_;
    const Plano* plano_ = nullptr;
    uint32_t paginasPool_ = 0;
    bool kvCacheFp8_ = false;
    std::map<std::string, const Ligacao*> nomes_;
public:
    /**
     * Indexa os vínculos sem copiar dados de GPU.
     * @param programa manifesto e endereços do mesmo programa
     * @param plano plano opcional para resolver `bytes_delta_e8m0` físicos na checagem de isolamento
     * @param paginasPool total de páginas físicas do pool compartilhado QSA (0 = tamanho lógico do manifesto)
     * @param kvCacheFp8 verdadeiro quando o pool KV QSA usa formato FP8 E4M3FN
     * @return índice validado
     * @throws std::runtime_error IDs, nomes, tipos, bytes ou endereços inconsistentes
     * @llmdoc O bool proprio descreve o vínculo do programa, não propriedade exclusiva
     *   da alocação: ligar_bancos mantém esse bool nos estados compartilhados.
     */
    explicit IndicePrefillGrande(const ProgramaPrefillCompartilhado& programa, const Plano* plano = nullptr,
                                 uint32_t paginasPool = 0, bool kvCacheFp8 = false)
        : programa_(programa), plano_(plano), paginasPool_(paginasPool), kvCacheFp8_(kvCacheFp8) {
        if (programa.ligacoes.size() != programa.enderecos.size())
            throw std::runtime_error("prefill: manifest and addresses have different sizes");
        static constexpr uint32_t larguras[] = {0, 4, 2, 1, 4, 8};
        for (size_t i = 0; i < programa.ligacoes.size(); ++i) {
            const auto& l = programa.ligacoes[i];
            if (l.buffer != i || l.tipo == 0 || l.tipo > 5 || !l.elementos ||
                l.bytes != prefill_grande::multiplicar_bytes(l.elementos, larguras[l.tipo]) ||
                !nomes_.emplace(l.nome, &l).second || !programa.enderecos[i])
                throw std::runtime_error("prefill: invalid structural binding: " + l.nome);
            (void)prefill_grande::somar_bytes(programa.enderecos[i], prefill_grande::alinhar_bytes(l.bytes));
        }
    }

    /**
     * Exige um vínculo pelo nome e contrato lógico.
     * @param nome nome canônico do manifesto
     * @param categoria categoria esperada
     * @param tipo código do ABI
     * @param elementos forma linear exata
     * @return referência ao vínculo original
     * @throws std::runtime_error vínculo ausente ou incompatível
     * @llmdoc Estados são mutáveis e próprios do programa; pesos são readonly e do Plano.
     */
    const Ligacao& exigir(const std::string& nome, const char* categoria, uint32_t tipo,
                         uint64_t elementos) const {
        const auto it = nomes_.find(nome);
        if (it == nomes_.end()) throw std::runtime_error("prefill: missing binding: " + nome);
        const auto& l = *it->second;
        const bool peso = l.categoria == "peso";
        if (l.categoria != categoria || l.tipo != tipo || l.elementos != elementos ||
            l.imutavel != (peso || l.categoria == "entrada") || l.proprio == peso ||
            (peso ? l.banco_plano < 0 : l.banco_plano != -1))
            throw std::runtime_error("prefill: incompatible contract: " + nome);
        return l;
    }

    /**
     * Obtém o endereço efetivamente instalado no programa.
     * @param ligacao vínculo deste índice
     * @return uint64_t endereço device
     * @throws std::out_of_range ID inválido
     * @llmdoc Nunca usa endereços de estados legados do Plano.
     */
    uint64_t endereco(const Ligacao& ligacao) const { return programa_.enderecos.at(ligacao.buffer); }

    /**
     * Recusa qualquer sobreposição de um estado com outro vínculo do programa.
     * @param estado estado persistente conferido
     * @return void
     * @throws std::runtime_error alias parcial, estado compartilhado por nomes ou temporário sobreposto
     * @llmdoc A mesma identidade entre programas é aceita externamente; dentro de
     *   um manifesto nenhum estado pode ser também scratch, entrada ou peso.
     */
    void conferir_isolamento(const Ligacao& estado) const {
        auto termina = [](const std::string& s, const char* suf) -> bool {
            const size_t n = std::char_traits<char>::length(suf);
            return s.size() >= n && s.compare(s.size() - n, n, suf) == 0;
        };
        auto bytes_fisicos = [&](const Ligacao& l) -> uint64_t {
            if (l.categoria == "estado") {
                if (termina(l.nome, ".raw_key_cache") && l.bytes > dimensoes_modelo::QSA_ANEL_RAW_BYTES)
                    return dimensoes_modelo::QSA_ANEL_RAW_BYTES;
                if (paginasPool_ > 0u) {
                    if (termina(l.nome, ".k_cache") || termina(l.nome, ".v_cache"))
                        return kvCacheFp8_
                            ? f3_qsahc::kv_fp8_bytes_totais_banco(paginasPool_)
                            : (uint64_t(paginasPool_) * 16ull * uint64_t(dimensoes_modelo::ATENCAO_DIM_KV) * 2ull);
                    if (termina(l.nome, ".compressed_key_cache"))
                        return uint64_t(paginasPool_) * 4ull * uint64_t(dimensoes_modelo::INDEXADOR_DIM_CABECA) * 2ull;
                }
            }
            if (plano_ && l.banco_plano >= 0 && size_t(l.banco_plano) < plano_->bancos.size()) {
                const auto& bp = plano_->bancos[size_t(l.banco_plano)];
                if (bp.bytes_delta_e8m0 > 0u) return bp.bytes_delta_e8m0;
            }
            return l.bytes;
        };
        const auto inicio = endereco(estado);
        const auto fim = prefill_grande::somar_bytes(inicio, prefill_grande::alinhar_bytes(bytes_fisicos(estado)));
        for (const auto& l : programa_.ligacoes) {
            if (l.buffer == estado.buffer) continue;
            const auto outro = endereco(l);
            const auto outroFim = prefill_grande::somar_bytes(outro, prefill_grande::alinhar_bytes(bytes_fisicos(l)));
            if (inicio < outroFim && outro < fim)
                throw std::runtime_error("prefill: state alias between " + estado.nome + " and " + l.nome);
        }
    }

    /**
     * Confere se o inventário persistente contém somente os nomes admitidos.
     * @param esperados conjunto completo dos 277 nomes do alvo
     * @return void
     * @throws std::runtime_error estado adicional ou quantidade divergente
     * @llmdoc Um programa com estados MTP próprios não é uma vista de alvo puro.
     */
    void conferir_inventario(const std::set<std::string>& esperados) const {
        size_t quantidade = 0;
        for (const auto& l : programa_.ligacoes) if (l.categoria == "estado") {
            ++quantidade;
            if (!esperados.count(l.nome)) throw std::runtime_error("prefill: unexpected state: " + l.nome);
        }
        constexpr size_t ESTADOS_ALVO = size_t(dimensoes_modelo::CAMADAS)
            + 5u * size_t(dimensoes_modelo::CAMADAS_GDN)
            + 4u * size_t(dimensoes_modelo::CAMADAS_ATENCAO) + 1u;
        if (quantidade != ESTADOS_ALVO || esperados.size() != ESTADOS_ALVO)
            throw std::runtime_error("prefill: persistent inventory differs from the expected target states");
    }
};

/**
 * Retorna o prefixo de uma camada do alvo.
 * @param camada índice em 0..47
 * @return std::string L00..L47
 * @throws std::runtime_error índice fora do alvo
 * @llmdoc Contrato literal do manifesto, independente da posição do buffer.
 */
inline std::string prefixo_prefill_grande(uint32_t camada) {
    if (camada >= dimensoes_modelo::CAMADAS) throw std::runtime_error("prefill: layer outside the target");
    return "L" + std::string(camada < 10 ? "0" : "") + std::to_string(camada);
}

/**
 * Resolve e confere um peso carregado, incluindo forma lógica do Plano.
 * @tparam T tipo de armazenamento usado pelo consumidor
 * @param plano plano real já carregado
 * @param indice manifesto do alvo
 * @param nome nome do vínculo, antes de banco_do_binding
 * @param dtype dtype exato do banco carregado
 * @param tipo código do ABI
 * @param forma dimensões do banco carregado
 * @return const T* endereço emprestado
 * @throws std::runtime_error nome, forma, dtype, tamanho, classe ou endereço divergente
 * @llmdoc Aliases readonly como qsa.freq são resolvidos pela API existente.
 */
template<class T>
inline const T* peso_prefill_grande(const Plano& plano, const IndicePrefillGrande& indice,
    const std::string& nome, const char* dtype, uint32_t tipo, const std::vector<uint64_t>& forma) {
    uint64_t elementos = 1;
    for (const auto d : forma) elementos = prefill_grande::multiplicar_bytes(elementos, d);
    const auto& l = indice.exigir(nome, "peso", tipo, elementos);
    const auto banco = plano.exigir(banco_do_binding(nome));
    const auto& b = plano.bancos.at(banco);
    if (l.banco_plano != banco || l.banco != b.nome || b.classe != "peso" || b.dtype != dtype ||
        b.forma != forma_texto(forma) || b.bytes != prefill_grande::alinhar_bytes(l.bytes) ||
        !b.endereco || b.endereco % 256 || indice.endereco(l) != b.endereco)
        throw std::runtime_error("prefill: incompatible weight bank: " + nome);
    return reinterpret_cast<const T*>(b.endereco);
}

/**
 * Resolve e confere uma projeção MXFP4 densa diretamente do Plano carregado.
 * @param plano plano real já carregado com gdn_mxfp4 ativo
 * @param nome prefixo lógico da projeção (ex.: "L01.gdn.in_proj" ou "L00.gdn.out_proj")
 * @param n linhas de peso
 * @param k colunas de peso, múltiplo positivo de 32
 * @return PesosProjecao com pesoMXFP4 e escalaE8M0 preenchidos e peso/escala nulos
 * @throws std::runtime_error banco ausente, classe/dtype/forma/tamanho/endereço incompatível
 * @llmdoc Lê direto dos bancos do Plano sem exigir I8/F32_ESCALA no índice do manifesto do programa.
 *   Confere classe "peso", dtypes U8_MXFP4_DENSA ([N,K/2]) e E8M0_DENSA ([N,K/32]), bytes alinhados
 *   a 256 B e endereços device não nulos alinhados a 256 B.
 */
inline prefill_grande::PesosProjecao projecao_mxfp4_prefill_grande(
    const Plano& plano, const std::string& nome, uint32_t n, uint32_t k) {
    if (!k || k % 32 != 0)
        throw std::runtime_error("prefill: dense MXFP4 projection with k not a multiple of 32: " + nome);
    const std::vector<uint64_t> formaPeso{n, k / 2};
    const std::vector<uint64_t> formaEscala{n, k / 32};
    const auto idPeso = plano.exigir(banco_do_binding(nome + ".peso"));
    const auto idEscala = plano.exigir(banco_do_binding(nome + ".escala"));
    const auto& bPeso = plano.bancos.at(idPeso);
    const auto& bEscala = plano.bancos.at(idEscala);
    const uint64_t bytesPeso = prefill_grande::alinhar_bytes(prefill_grande::multiplicar_bytes(n, k / 2));
    const uint64_t bytesEscala = prefill_grande::alinhar_bytes(prefill_grande::multiplicar_bytes(n, k / 32));
    if (bPeso.classe != "peso" || bPeso.dtype != "U8_MXFP4_DENSA" || bPeso.forma != forma_texto(formaPeso) ||
        bPeso.bytes != bytesPeso || !bPeso.endereco || bPeso.endereco % 256)
        throw std::runtime_error("prefill: incompatible dense MXFP4 weight bank: " + nome + ".peso");
    if (bEscala.classe != "peso" || bEscala.dtype != "E8M0_DENSA" || bEscala.forma != forma_texto(formaEscala) ||
        bEscala.bytes != bytesEscala || !bEscala.endereco || bEscala.endereco % 256)
        throw std::runtime_error("prefill: incompatible dense E8M0 scale bank: " + nome + ".escala");
    return prefill_grande::PesosProjecao{
        nullptr, nullptr,
        reinterpret_cast<const uint8_t*>(bPeso.endereco),
        reinterpret_cast<const uint8_t*>(bEscala.endereco)
    };
}

/**
 * Deriva os controles GDN do bloco a partir dos controles HOST vivos de cada forma.
 * @param ligacao ligação com modelo, capacidadeRegistros e buffersControleGDN já conferidos
 * @param programas formas atuais, na mesma ordem da ligação que preencheu buffersControleGDN
 * @return void
 * @throws std::runtime_error formas em quantidade diferente, CAP ou camadas divergentes, controle fora de B1,
 *   ausente, duplicado ou divergente entre formas
 * @llmdoc Corpo antes embutido em ligar_prefill_grande, agora único para a ligação completa e para a
 *   reaproveitada: mesma conta (controle_gdn_antes com T=8192 e o CAP da ligação) e mesmas recusas. Só lê o HOST;
 *   escreve apenas camadas[i].controleGDN das 36 camadas GDN.
 */
inline void derivar_controles_GDN_prefill(LigacaoPrefillGrande& ligacao,
    const std::vector<ProgramaPrefillCompartilhado>& programas) {
    using namespace prefill_grande;
    if (programas.empty() || ligacao.buffersControleGDN.size() != programas.size())
        throw std::runtime_error("prefill: GDN control bindings outside the bound shapes");
    const auto cap = int32_t(ligacao.capacidadeRegistros);
    for (uint32_t i = 0; i < dimensoes_modelo::CAMADAS; ++i) {
        auto& camada = ligacao.modelo.camadas[i];
        if (camada.QSA) continue;
        bool primeiro = true;
        for (size_t j = 0; j < programas.size(); ++j) {
            const auto& controles = programas[j].controles;
            const uint32_t buffer = ligacao.buffersControleGDN[j][i];
            size_t encontrados = 0;
            if (buffer == SEM_CONTROLE_GDN_PREFILL || controles.cap != cap ||
                controles.camadas.size() != dimensoes_modelo::CAMADAS_GDN)
                throw std::runtime_error("prefill: incompatible ReplaySSM controls");
            for (const auto& c : controles.camadas) if (c.buffer == buffer) {
                ++encontrados;
                if (c.estado.size() != 1) throw std::runtime_error("prefill: control outside B1");
                const auto& e = c.estado.front();
                const auto atual = controle_gdn_antes(e[0], e[1], e[2], 8192, cap);
                if (!primeiro && (camada.controleGDN.inicio != atual[0] ||
                    camada.controleGDN.registros != atual[1] || camada.controleGDN.historico != atual[3]))
                    throw std::runtime_error("prefill: HOST controls differ across shapes");
                camada.controleGDN = {atual[0], atual[1], atual[2], atual[3]}; primeiro = false;
            }
            if (encontrados != 1) throw std::runtime_error("prefill: HOST control missing or duplicated");
        }
    }
}

/**
 * Monta o modelo sobre os bancos existentes e confere todas as formas compartilhadas.
 * @param plano pesos carregados
 * @param programas primeiro alvo e demais formas que compartilham seus estados
 * @param capacidadeTokens capacidade física B1 (o contexto do serve), múltiplo de16, até CONTEXTO_MAXIMO_BLOCOS
 * @param paginasHOST espelho da tabela já publicada no device, em ordem lógica
 * @return LigacaoPrefillGrande modelo sem qualquer alocação device
 * @throws std::runtime_error qualquer incompatibilidade de pesos, estados, controles ou páginas
 * @llmdoc O dono garante que paginasHOST corresponde ao device e que nenhuma execução
 *   ocorre durante a ligação. M1/M4 podem ter IDs diferentes; nomes/bytes/endereços dos
 *   277 estados precisam ser iguais. Esta função não atualiza páginas nem controles HOST:
 *   registra os ids dos vínculos `.gdn.controle` e deriva os controles do bloco por
 *   derivar_controles_GDN_prefill, a mesma função da ligação reaproveitada.
 */
inline LigacaoPrefillGrande ligar_prefill_grande(const Plano& plano,
    const std::vector<ProgramaPrefillCompartilhado>& programas, uint32_t capacidadeTokens,
    const std::vector<int32_t>& paginasHOST, uint32_t paginasPool = 0, bool kvCacheFp8 = false) {
    using namespace prefill_grande;
    if (kvCacheFp8 && paginasPool == 0u)
        throw std::runtime_error("prefill: kv_cache=fp8 requires an active paged QSA pool");
    if (programas.empty() || !capacidadeTokens ||
        capacidadeTokens > prefill_recorrencias::CONTEXTO_MAXIMO_BLOCOS || capacidadeTokens % 16 ||
        paginasHOST.size() != capacidadeTokens / 16)
        throw std::runtime_error("prefill: invalid programs or page capacity");
    const auto paginas = capacidadeTokens / 16;
    const auto paginasFisicasMax = paginasPool ? paginasPool : paginas;
    if (paginasPool == 0u) {
        std::set<int32_t> fisicas;
        for (const auto pagina : paginasHOST)
            if (pagina < 0 || uint32_t(pagina) >= paginas || !fisicas.insert(pagina).second)
                throw std::runtime_error("prefill: page table outside the capacity or aliased");
    } else {
        for (const auto pagina : paginasHOST)
            if (pagina < 0 || uint32_t(pagina) >= paginasFisicasMax)
                throw std::runtime_error("prefill: page table outside the shared pool");
    }
    std::vector<IndicePrefillGrande> indices;
    for (const auto& programa : programas) indices.emplace_back(programa, &plano, paginasPool, kvCacheFp8);
    const auto& indice = indices.front();
    for (const auto& original : programas.front().ligacoes) if (original.categoria == "peso") {
        for (const auto& outro : indices) {
            const auto& l = outro.exigir(original.nome, "peso", original.tipo, original.elementos);
            if (l.banco != original.banco || l.banco_plano != original.banco_plano ||
                outro.endereco(l) != indice.endereco(original))
                throw std::runtime_error("prefill: weight not shared across shapes: " + original.nome);
        }
    }
    LigacaoPrefillGrande ligacao;
    ligacao.capacidadeTokens = capacidadeTokens;
    const auto cap = programas.front().controles.cap;
    if (cap < 1 || cap > 16) throw std::runtime_error("prefill: invalid ReplaySSM capacity");
    ligacao.capacidadeRegistros = uint32_t(cap);
    std::array<uint32_t, dimensoes_modelo::CAMADAS> semControles;
    semControles.fill(SEM_CONTROLE_GDN_PREFILL);
    ligacao.buffersControleGDN.assign(programas.size(), semControles);
    std::set<std::string> nomesEstados;
    const auto estado = [&](const std::string& nome, uint32_t tipo, uint64_t elementos) {
        const auto& original = indice.exigir(nome, "estado", tipo, elementos);
        const auto endereco = indice.endereco(original);
        if (endereco % 256) throw std::runtime_error("prefill: misaligned state: " + nome);
        for (const auto& outro : indices) {
            const auto& l = outro.exigir(nome, "estado", tipo, elementos);
            if (outro.endereco(l) != endereco) throw std::runtime_error("prefill: state not shared: " + nome);
            outro.conferir_isolamento(l);
        }
        if (!nomesEstados.insert(nome).second) throw std::runtime_error("prefill: repeated state: " + nome);
        uint64_t elemFisicos = elementos;
        auto termina = [](const std::string& s, const char* suf) -> bool {
            const size_t n = std::char_traits<char>::length(suf);
            return s.size() >= n && s.compare(s.size() - n, n, suf) == 0;
        };
        if (termina(nome, ".raw_key_cache") && elementos > dimensoes_modelo::QSA_ANEL_RAW_ELEMENTOS)
            elemFisicos = dimensoes_modelo::QSA_ANEL_RAW_ELEMENTOS;
        else if (paginasPool > 0u) {
            if (termina(nome, ".k_cache") || termina(nome, ".v_cache"))
                elemFisicos = kvCacheFp8
                    ? (f3_qsahc::kv_fp8_bytes_totais_banco(paginasPool) / 2ull)
                    : (uint64_t(paginasPool) * 16ull * uint64_t(dimensoes_modelo::ATENCAO_DIM_KV));
            else if (termina(nome, ".compressed_key_cache"))
                elemFisicos = uint64_t(paginasPool) * 4ull * uint64_t(dimensoes_modelo::INDEXADOR_DIM_CABECA);
        }
        ligacao.estados.push_back({nome, tipo, elemFisicos, endereco});
        return endereco;
    };
    const auto projecao = [&](const std::string& nome, uint32_t n, uint32_t k) {
        return PesosProjecao{peso_prefill_grande<int8_t>(plano, indice, nome + ".peso", "I8", 3, {n, k}),
            peso_prefill_grande<float>(plano, indice, nome + ".escala", "F32_ESCALA", 1, {n})};
    };
    const auto HC = [&](const std::string& nome, uint32_t n) {
        const auto baixo = projecao(nome + ".hc_down", n, dimensoes_modelo::HC_LARGURA);
        const auto cima = projecao(nome + ".hc_up", dimensoes_modelo::HC_LARGURA, dimensoes_modelo::HC_POSTO);
        return PesosHC{peso_prefill_grande<float>(plano, indice, nome + ".norma_hc", "F32", 1,
                {dimensoes_modelo::HC_LARGURA}),
            baixo.peso, baixo.escala, cima.peso, cima.escala};
    };
    auto& modelo = ligacao.modelo;
    const auto entrada = projecao("global.embed_tokens", dimensoes_modelo::VOCABULARIO, dimensoes_modelo::OCULTO);
    modelo.embedding = entrada.peso; modelo.escalaEmbedding = entrada.escala;
    modelo.finalHC = HC("global.hc_final", dimensoes_modelo::HC_POSTO);
    modelo.cabeca = projecao("global.lm_head", dimensoes_modelo::VOCABULARIO, dimensoes_modelo::OCULTO);
    const auto& tabela = indice.exigir("global.qsa.tabela", "entrada", 4, paginas);
    for (const auto& outro : indices) (void)outro.exigir("global.qsa.tabela", "entrada", 4, paginas);
    for (uint32_t i = 0; i < dimensoes_modelo::CAMADAS; ++i) {
        const auto pre = prefixo_prefill_grande(i);
        auto& camada = modelo.camadas[i];
        camada.QSA = (i + 1) % dimensoes_modelo::INTERVALO_ATENCAO == 0;
        camada.HCAtencao = HC(pre + ".hc_attn", dimensoes_modelo::HC_LINHAS_BAIXO);
        camada.HCMoE = HC(pre + ".hc_mlp", dimensoes_modelo::HC_LINHAS_BAIXO);
        const std::string nomeEntrada = pre + (camada.QSA ? ".qsa.entrada" : ".gdn.in_proj");
        const uint32_t nEntrada = camada.QSA ? uint32_t(dimensoes_modelo::ATENCAO_LINHAS_ENTRADA)
                                             : uint32_t(dimensoes_modelo::GDN_LINHAS_ENTRADA);
        const bool entradaMXFP4 = plano.gdn_mxfp4 && (camada.QSA || i >= 1) &&
            plano.bancos.at(plano.exigir(banco_do_binding(nomeEntrada + ".peso"))).dtype == "U8_MXFP4_DENSA";
        camada.entrada = entradaMXFP4
            ? projecao_mxfp4_prefill_grande(plano, nomeEntrada, nEntrada, dimensoes_modelo::OCULTO)
            : projecao(nomeEntrada, nEntrada, dimensoes_modelo::OCULTO);
        if (entradaMXFP4 && !camada.QSA && (plano.gdn_mxfp4_modo == 2 || plano.gdn_mxfp4_modo == 5 || plano.gdn_mxfp4_modo == 6)) {
            const uint32_t nAB = 2u * uint32_t(dimensoes_modelo::GDN_CABECAS_V);
            const std::string baseAB = pre + ".gdn.in_proj_ab";
            const auto& bPesoAB = plano.bancos.at(plano.exigir(baseAB + ".peso"));
            const auto& bEscAB = plano.bancos.at(plano.exigir(baseAB + ".escala"));
            const uint64_t bytesPesoAB = prefill_grande::alinhar_bytes(
                prefill_grande::multiplicar_bytes(nAB, dimensoes_modelo::OCULTO));
            const uint64_t bytesEscAB = prefill_grande::alinhar_bytes(uint64_t(nAB) * 4u);
            if (bPesoAB.classe != "peso" || bPesoAB.dtype != "I8" ||
                bPesoAB.forma != forma_texto({nAB, dimensoes_modelo::OCULTO}) ||
                bPesoAB.bytes != bytesPesoAB || !bPesoAB.endereco || bPesoAB.endereco % 256)
                throw std::runtime_error("prefill: incompatible in_proj_ab.peso bank: " + baseAB);
            if (bEscAB.classe != "peso" || bEscAB.dtype != "F32_ESCALA" ||
                bEscAB.forma != forma_texto({nAB}) || bEscAB.bytes != bytesEscAB ||
                !bEscAB.endereco || bEscAB.endereco % 256)
                throw std::runtime_error("prefill: incompatible in_proj_ab.escala bank: " + baseAB);
            camada.entrada.pesoAB = reinterpret_cast<const int8_t*>(bPesoAB.endereco);
            camada.entrada.escalaAB = reinterpret_cast<const float*>(bEscAB.endereco);
        }
        const std::string nomeSaida = pre + (camada.QSA ? ".qsa.o_proj" : ".gdn.out_proj");
        const uint32_t kSaida = camada.QSA ? uint32_t(dimensoes_modelo::ATENCAO_DIM)
                                           : uint32_t(dimensoes_modelo::GDN_DIM_V);
        const bool saidaMXFP4 = plano.gdn_mxfp4 &&
            plano.bancos.at(plano.exigir(banco_do_binding(nomeSaida + ".peso"))).dtype == "U8_MXFP4_DENSA";
        camada.saida = saidaMXFP4
            ? projecao_mxfp4_prefill_grande(plano, nomeSaida, dimensoes_modelo::OCULTO, kSaida)
            : projecao(nomeSaida, dimensoes_modelo::OCULTO, kSaida);
        camada.roteador = peso_prefill_grande<uint16_t>(plano, indice, pre + ".moe.router", "BF16", 2,
            {dimensoes_modelo::EXPERTS, dimensoes_modelo::OCULTO});
        camada.portaCompartilhada = peso_prefill_grande<uint16_t>(plano, indice, pre + ".moe.shared_gate", "BF16", 2,
            {dimensoes_modelo::OCULTO});
        auto& especialistas = camada.especialistas;
        especialistas.porta = peso_prefill_grande<uint8_t>(plano, indice, pre + ".moe.gw", "U8_MXFP4", 3,
            {dimensoes_modelo::MOE_LINHAS_ROTEADOR, dimensoes_modelo::MOE_INTERMEDIARIO * dimensoes_modelo::OCULTO / 2});
        especialistas.expansao = peso_prefill_grande<uint8_t>(plano, indice, pre + ".moe.uw", "U8_MXFP4", 3,
            {dimensoes_modelo::MOE_LINHAS_ROTEADOR, dimensoes_modelo::MOE_INTERMEDIARIO * dimensoes_modelo::OCULTO / 2});
        especialistas.reducao = peso_prefill_grande<uint8_t>(plano, indice, pre + ".moe.dw", "U8_MXFP4", 3,
            {dimensoes_modelo::MOE_LINHAS_ROTEADOR, dimensoes_modelo::MOE_INTERMEDIARIO * dimensoes_modelo::OCULTO / 2});
        especialistas.escala_porta = peso_prefill_grande<uint8_t>(plano, indice, pre + ".moe.gs", "E8M0", 3,
            {dimensoes_modelo::MOE_LINHAS_ROTEADOR, dimensoes_modelo::MOE_INTERMEDIARIO * dimensoes_modelo::OCULTO / 32});
        especialistas.escala_expansao = peso_prefill_grande<uint8_t>(plano, indice, pre + ".moe.us", "E8M0", 3,
            {dimensoes_modelo::MOE_LINHAS_ROTEADOR, dimensoes_modelo::MOE_INTERMEDIARIO * dimensoes_modelo::OCULTO / 32});
        especialistas.escala_reducao = peso_prefill_grande<uint8_t>(plano, indice, pre + ".moe.ds", "E8M0", 3,
            {dimensoes_modelo::MOE_LINHAS_ROTEADOR, dimensoes_modelo::MOE_INTERMEDIARIO * dimensoes_modelo::OCULTO / 32});
        (void)estado(pre + ".mlp.w4a16.trabalho", 1, 64ull * dimensoes_modelo::MOE_LINHAS_ROTEADOR);
        if (camada.QSA) {
            auto& QSA = camada.prepararQSA;
            QSA.tabela = reinterpret_cast<const int*>(indice.endereco(tabela));
            QSA.w_qnorm = peso_prefill_grande<float>(plano, indice, pre + ".qsa.q_norm", "F32", 1,
                {dimensoes_modelo::ATENCAO_DIM_CABECA});
            QSA.w_knorm = peso_prefill_grande<float>(plano, indice, pre + ".qsa.k_norm", "F32", 1,
                {dimensoes_modelo::ATENCAO_DIM_CABECA});
            QSA.w_iqnorm = peso_prefill_grande<float>(plano, indice, pre + ".qsa.iq_norm", "F32", 1,
                {dimensoes_modelo::INDEXADOR_DIM_CABECA});
            QSA.w_iknorm = peso_prefill_grande<float>(plano, indice, pre + ".qsa.ik_norm", "F32", 1,
                {dimensoes_modelo::INDEXADOR_DIM_CABECA});
            QSA.frequencias = peso_prefill_grande<float>(plano, indice, pre + ".qsa.freq", "F32", 1, {32});
            const auto nome = pre + ".self_attn.w8a16.";
            QSA.cache_k = reinterpret_cast<uint16_t*>(estado(nome + "k_cache", 2,
                uint64_t(paginas) * 16 * dimensoes_modelo::ATENCAO_DIM_KV));
            QSA.cache_v = reinterpret_cast<uint16_t*>(estado(nome + "v_cache", 2,
                uint64_t(paginas) * 16 * dimensoes_modelo::ATENCAO_DIM_KV));
            if (kvCacheFp8) {
                const uint64_t offEsc = f3_qsahc::kv_fp8_offset_escala_banco(paginasPool);
                QSA.escala_k = reinterpret_cast<float*>(reinterpret_cast<uint8_t*>(QSA.cache_k) + offEsc);
                QSA.escala_v = reinterpret_cast<float*>(reinterpret_cast<uint8_t*>(QSA.cache_v) + offEsc);
            } else {
                QSA.escala_k = nullptr;
                QSA.escala_v = nullptr;
            }
            QSA.cache_raw = reinterpret_cast<uint16_t*>(estado(nome + "raw_key_cache", 2,
                uint64_t(paginas) * 16 * dimensoes_modelo::INDEXADOR_DIM_CABECA));
            QSA.cache_comp = reinterpret_cast<uint16_t*>(estado(nome + "compressed_key_cache", 2,
                uint64_t(paginas) * 4 * dimensoes_modelo::INDEXADOR_DIM_CABECA));
        } else {
            const auto nome = pre + ".linear_attn.rec.";
            auto& GDN = camada.GDN;
            camada.capacidadeRegistros = uint32_t(cap);
            GDN.anel_conv = reinterpret_cast<float*>(estado(nome + "anel", 1, dimensoes_modelo::GDN_CANAIS_CONV * 8));
            GDN.checkpoint = reinterpret_cast<float*>(estado(nome + "checkpoint", 1,
                dimensoes_modelo::GDN_CABECAS_V * 4 * dimensoes_modelo::GDN_DIM_CABECA * 32));
            GDN.registros_k = reinterpret_cast<const float*>(estado(nome + "registros_k", 1,
                uint64_t(dimensoes_modelo::GDN_CABECAS_QK) * cap * dimensoes_modelo::GDN_DIM_CABECA));
            GDN.registros_erro = reinterpret_cast<const float*>(estado(nome + "erro", 1,
                uint64_t(dimensoes_modelo::GDN_CABECAS_V) * 4 * cap * 32));
            GDN.decaimentos = reinterpret_cast<const float*>(estado(nome + "decaimento", 1,
                uint64_t(dimensoes_modelo::GDN_CABECAS_V) * 4 * cap));
            GDN.pesos.conv = peso_prefill_grande<float>(plano, indice, pre + ".gdn.conv_w", "F32", 1,
                {dimensoes_modelo::GDN_CANAIS_CONV, 1, 4});
            GDN.pesos.alog = peso_prefill_grande<float>(plano, indice, pre + ".gdn.a_log", "F32", 1,
                {dimensoes_modelo::GDN_CABECAS_V});
            GDN.pesos.dtb = peso_prefill_grande<float>(plano, indice, pre + ".gdn.dt_bias", "F32", 1,
                {dimensoes_modelo::GDN_CABECAS_V});
            GDN.pesos.normw = peso_prefill_grande<float>(plano, indice, pre + ".gdn.norma", "F32", 1,
                {dimensoes_modelo::GDN_DIM_CABECA});
            (void)indice.exigir(pre + ".gdn.controle", "entrada", 4, 4);
            for (size_t j = 0; j < programas.size(); ++j)
                ligacao.buffersControleGDN[j][i] = indices[j].exigir(pre + ".gdn.controle", "entrada", 4, 4).buffer;
        }
    }
    derivar_controles_GDN_prefill(ligacao, programas);
    const auto chave = projecao("L01.ple.key_proj", dimensoes_modelo::HC_LARGURA, dimensoes_modelo::OCULTO);
    const auto valor = projecao("L01.ple.value_proj", dimensoes_modelo::OCULTO, dimensoes_modelo::OCULTO);
    modelo.PLE.chave = chave.peso; modelo.PLE.escalaChave = chave.escala;
    modelo.PLE.valor = valor.peso; modelo.PLE.escalaValor = valor.escala;
    modelo.PLE.normaChave = peso_prefill_grande<uint16_t>(plano, indice, "L01.ple.norm_key", "BF16", 2,
        {dimensoes_modelo::HC_LARGURA});
    modelo.PLE.normaConsulta = peso_prefill_grande<uint16_t>(plano, indice, "L01.ple.norm_query", "BF16", 2,
        {dimensoes_modelo::HC_LARGURA});
    modelo.PLE.normaConvolucao = peso_prefill_grande<uint16_t>(plano, indice, "L01.ple.norm_conv", "BF16", 2,
        {dimensoes_modelo::HC_LARGURA});
    modelo.PLE.convolucao = peso_prefill_grande<uint16_t>(plano, indice, "L01.ple.conv1d", "BF16", 2,
        {dimensoes_modelo::HC_LARGURA, 1, 4});
    modelo.historicoPLE = reinterpret_cast<uint16_t*>(estado("L01.ple.ple_conv_state", 2, dimensoes_modelo::HC_LARGURA * 9));
    for (const auto& outro : indices) outro.conferir_inventario(nomesEstados);
    return ligacao;
}

/**
 * Liga o bloco por inteiro e confere que nenhum estado cai dentro da arena privada.
 * @param plano pesos carregados
 * @param programas formas que compartilham os estados
 * @param capacidadeTokens capacidade física B1, múltiplo de16
 * @param paginasHOST espelho da tabela já publicada no device
 * @param arena início da memória privada do prefill
 * @param bytesArena capacidade da memória privada
 * @return LigacaoPrefillGrande ligação completa conferida
 * @throws std::runtime_error os de ligar_prefill_grande ou estado sobreposto à arena
 * @llmdoc Mesma sequência que executar_prefill_ligado fazia em linha (ligar e conferir_externo de cada estado);
 *   fica num só lugar para a ligação por bloco e para o preenchimento da ligação reaproveitada.
 */
inline LigacaoPrefillGrande ligar_e_conferir_prefill_grande(const Plano& plano,
    const std::vector<ProgramaPrefillCompartilhado>& programas, uint32_t capacidadeTokens,
    const std::vector<int32_t>& paginasHOST, uint64_t arena, uint64_t bytesArena, uint32_t paginasPool = 0,
    bool kvCacheFp8 = false) {
    auto ligacao = ligar_prefill_grande(plano, programas, capacidadeTokens, paginasHOST, paginasPool, kvCacheFp8);
    for (const auto& estado : ligacao.estados)
        prefill_grande::conferir_externo(reinterpret_cast<const void*>(estado.endereco),
            prefill_grande::multiplicar_bytes(estado.elementos, estado.tipo == 2 ? 2 : 4),
            256, arena, bytesArena);
    return ligacao;
}

/**
 * @llmdoc LIGACAO-REAPROVEITADA-1131: ligação completa guardada pelo dono do prefill e a identidade das entradas
 *   que a determinam. Pesos, estados, inventário, isolamento e conferência contra a arena dependem só do Plano,
 *   dos manifestos e endereços das formas (imutáveis na sessão), da capacidade, da tabela de páginas e da arena;
 *   os controles GDN mudam a cada bloco e são sempre refeitos dos controles vivos. Formas conferidas por
 *   identidade (endereço e tamanho dos vetores do dono), páginas por valor.
 */
struct CacheLigacaoPrefillGrande {
    /** @llmdoc Identidade de uma forma: vetores emprestados do dono e seus tamanhos no preenchimento. */
    struct IdentidadeForma {
        const std::vector<Ligacao>* ligacoes = nullptr;
        const std::vector<uint64_t>* enderecos = nullptr;
        size_t quantidadeLigacoes = 0;
        size_t quantidadeEnderecos = 0;
    };
    LigacaoPrefillGrande ligacao;          ///< ligação completa do preenchimento (controles refeitos a cada uso)
    const Plano* plano = nullptr;          ///< Plano do preenchimento
    std::vector<IdentidadeForma> formas;   ///< formas do preenchimento, na ordem de `programas`
    uint32_t capacidadeTokens = 0;         ///< capacidade física B1 do preenchimento
    uint32_t paginasPool = 0;              ///< páginas físicas do pool compartilhado QSA (0 = tabela estática por vaga)
    bool kvCacheFp8 = false;               ///< verdadeiro quando o pool KV QSA usa formato FP8 E4M3FN
    std::vector<int32_t> paginas;          ///< tabela de páginas do preenchimento, por valor
    uint64_t arena = 0, bytesArena = 0;    ///< arena da conferência externa dos estados
    const OverlayDeltaE8M0Prefill* deltaE8M0 = nullptr;  ///< identidade do overlay Delta-E8M0 aplicado (nulo = E8M0 bruto)
    bool valida = false;                   ///< falso antes do preenchimento e depois de qualquer falha de ligação

    /**
     * Confere se a ligação guardada vale para as entradas de agora.
     * @param planoAtual Plano do bloco
     * @param programas formas do bloco
     * @param capacidade capacidade física do bloco
     * @param paginasHOST tabela de páginas do bloco
     * @param arenaAtual arena do bloco
     * @param bytesArenaAtual capacidade da arena do bloco
     * @param deltaAtual overlay Delta-E8M0 ativo
     * @param paginasPoolAtual total de páginas do pool compartilhado QSA (0 = legado)
     * @param kvFp8Atual modo KV FP8 ativo
     * @return bool verdadeiro só se todas as entradas que determinam a ligação são as do preenchimento
     * @throws Nenhuma
     * @llmdoc Falso não é erro: o chamador religa por inteiro e repõe o guardado. Com pool compartilhado
     *   (`paginasPoolAtual > 0`), a tabela de páginas muda a cada requisição e basta conferir tamanho e limites.
     */
    bool vale_para(const Plano& planoAtual, const std::vector<ProgramaPrefillCompartilhado>& programas,
        uint32_t capacidade, const std::vector<int32_t>& paginasHOST, uint64_t arenaAtual,
        uint64_t bytesArenaAtual, const OverlayDeltaE8M0Prefill* deltaAtual = nullptr,
        uint32_t paginasPoolAtual = 0, bool kvFp8Atual = false) const noexcept {
        if (!valida || plano != &planoAtual || capacidadeTokens != capacidade || paginasPool != paginasPoolAtual ||
            kvCacheFp8 != kvFp8Atual || arena != arenaAtual || bytesArena != bytesArenaAtual ||
            deltaE8M0 != deltaAtual || formas.size() != programas.size())
            return false;
        if (paginasPoolAtual == 0u) {
            if (paginas != paginasHOST) return false;
        } else {
            if (paginasHOST.size() != capacidade / 16u) return false;
            for (const int32_t p : paginasHOST)
                if (p < 0 || uint32_t(p) >= paginasPoolAtual) return false;
        }
        for (size_t j = 0; j < programas.size(); ++j) {
            const auto& f = formas[j];
            if (f.ligacoes != &programas[j].ligacoes || f.enderecos != &programas[j].enderecos ||
                f.quantidadeLigacoes != programas[j].ligacoes.size() ||
                f.quantidadeEnderecos != programas[j].enderecos.size())
                return false;
        }
        return true;
    }
};

inline bool ligar_com_cache_prefill_grande(LigacaoPrefillGrande& ligacao, CacheLigacaoPrefillGrande& cache,
    const Plano& plano, const std::vector<ProgramaPrefillCompartilhado>& programas, uint32_t capacidadeTokens,
    const std::vector<int32_t>& paginasHOST, uint64_t arena, uint64_t bytesArena,
    const OverlayDeltaE8M0Prefill* deltaE8M0 = nullptr, uint32_t paginasPool = 0, bool kvCacheFp8 = false) {
    if (cache.vale_para(plano, programas, capacidadeTokens, paginasHOST, arena, bytesArena, deltaE8M0, paginasPool,
                        kvCacheFp8)) {
        cache.valida = false;
        ligacao = cache.ligacao;
        derivar_controles_GDN_prefill(ligacao, programas);
        cache.valida = true;
        return true;
    }
    cache.valida = false;
    ligacao = ligar_e_conferir_prefill_grande(plano, programas, capacidadeTokens, paginasHOST, arena, bytesArena,
                                              paginasPool, kvCacheFp8);
    if (deltaE8M0) aplicar_overlay_delta_e8m0_prefill(ligacao.modelo, *deltaE8M0);
    cache.ligacao = ligacao;
    cache.plano = &plano;
    cache.formas.clear();
    for (const auto& programa : programas)
        cache.formas.push_back({&programa.ligacoes, &programa.enderecos, programa.ligacoes.size(),
                                programa.enderecos.size()});
    cache.capacidadeTokens = capacidadeTokens;
    cache.paginasPool = paginasPool;
    cache.kvCacheFp8 = kvCacheFp8;
    cache.paginas = paginasHOST;
    cache.arena = arena;
    cache.bytesArena = bytesArena;
    cache.deltaE8M0 = deltaE8M0;
    cache.valida = true;
    return false;
}

/**
 * Publica os controles lógicos somente após o executor concluir o bloco.
 * @param ligacao vínculo usado para produzir o resultado
 * @param programas formas que compartilham os mesmos estados
 * @param pedido identidade do bloco concluído
 * @param resultado recibo devolvido pelo executor
 * @param ciclo vida da sessão e registro de falhas
 * @param contextoHOST contexto n-gram autoritativo do dono
 * @param posicaoHOST próxima posição autoritativa do dono
 * @return void
 * @throws std::runtime_error recibo, posição ou controles incompatíveis
 * @throws std::bad_alloc impossibilidade de preparar a publicação
 * @llmdoc Prepara cópias antes de qualquer escrita HOST. O commit usa swaps
 *   sem lançamento de exceção. O resíduo continua reservado para o draft;
 *   uma falha nesta publicação invalida a sessão já modificada na GPU.
 *   O controle final esperado é controle_gdn_final aplicado resultado.subblocos vezes
 *   (1 no executor de hoje, ceil(N/2048) no M8B, conferido contra a quantidade do pedido); a posição avança N.
 */
inline void publicar_controles_prefill(const LigacaoPrefillGrande& ligacao,
    const std::vector<ProgramaPrefillCompartilhado>& programas,
    const soma_cpu::PedidoAntecipacaoNgram& pedido, const prefill_grande::ResultadoPrefill& resultado,
    prefill_grande::CicloPrefill& ciclo, std::array<int64_t, 2>& contextoHOST, uint64_t& posicaoHOST) {
    try {
        conferir_pedido_prefill(pedido, ligacao.capacidadeTokens);
        if (programas.empty() || ciclo.invalidada || !ciclo.controlesPendentes ||
            !resultado.residuoHC || resultado.residuoHC != ciclo.residuoPendente ||
            pedido.contexto != contextoHOST || uint64_t(pedido.posicao) != posicaoHOST ||
            resultado.engram.contextoFinal != contexto_apos_prefill(pedido))
            throw std::runtime_error("prefill: HOST publication without a valid receipt or identity");
        // Aplicações de controle_gdn_final no bloco: 1 no executor de hoje; no M8B, uma por sub-bloco de 2048.
        const uint32_t esperadas = pedido.quantidade > 2048 ? (pedido.quantidade + 2047) / 2048 : 1;
        if (resultado.subblocos != esperadas)
            throw std::runtime_error("prefill: receipt sub-blocks differ from the requested count");
        const uint32_t aplicacoes = resultado.subblocos;
        std::vector<ControlesGDN> preparados;
        preparados.reserve(programas.size());
        for (const auto& programa : programas) {
            preparados.push_back(programa.controles);
            auto& preparado = preparados.back();
            if (preparado.cap != int32_t(ligacao.capacidadeRegistros) ||
                preparado.camadas.size() != dimensoes_modelo::CAMADAS_GDN)
                throw std::runtime_error("prefill: controls changed during the block");
            std::set<uint32_t> usados;
            for (uint32_t i = 0; i < dimensoes_modelo::CAMADAS; ++i) {
                if (ligacao.modelo.camadas[i].QSA) continue;
                const auto nome = prefixo_prefill_grande(i) + ".gdn.controle";
                const auto vinculo = std::find_if(programa.ligacoes.begin(), programa.ligacoes.end(),
                    [&](const Ligacao& l) { return l.nome == nome; });
                if (vinculo == programa.ligacoes.end()) throw std::runtime_error("prefill: control removed: " + nome);
                auto controle = std::find_if(preparado.camadas.begin(), preparado.camadas.end(),
                    [&](const ControlesGDN::Camada& c) { return c.buffer == vinculo->buffer; });
                if (controle == preparado.camadas.end() || controle->estado.size() != 1 || !usados.insert(controle->buffer).second)
                    throw std::runtime_error("prefill: invalid HOST control in the publication: " + nome);
                const auto& anterior = ligacao.modelo.camadas[i].controleGDN;
                if (controle->estado.front() != std::array<int32_t, 3>{anterior.inicio, anterior.registros, anterior.historico})
                    throw std::runtime_error("prefill: HOST control changed during the block: " + nome);
                auto esperado = prefill_recorrencias::controle_gdn_final(anterior, ligacao.capacidadeRegistros);
                for (uint32_t k = 1; k < aplicacoes; ++k)
                    esperado = prefill_recorrencias::controle_gdn_final(esperado, ligacao.capacidadeRegistros);
                const auto& final = resultado.controles[i];
                if (final.inicio != esperado.inicio || final.registros != esperado.registros ||
                    final.modo != esperado.modo || final.historico != esperado.historico)
                    throw std::runtime_error("prefill: mismatched final control: " + nome);
                controle->estado.front() = {final.inicio, final.registros, final.historico};
                controle->atual.clear();
            }
        }
        for (size_t i = 0; i < programas.size(); ++i)
            programas[i].controles.camadas.swap(preparados[i].camadas);
        contextoHOST = resultado.engram.contextoFinal;
        posicaoHOST += pedido.quantidade;
        ciclo.controlesPendentes = false;
    } catch (...) {
        ciclo.erroOriginal = std::current_exception();
        ciclo.invalidada = true;
        throw;
    }
}

/**
 * Drena a antecipação depois de uma falha anterior à entrada no executor.
 * @param auxiliar antecipador exclusivo da sessão
 * @param ciclo recebe falhas secundárias sem substituir a causa original
 * @return void
 * @throws Não lança; registra falhas de drenagem no ciclo e invalida a sessão.
 * @llmdoc Mantém a limpeza em uma fronteira HOST não inline. O chamador já
 *   preservou erroOriginal; esta função não relança, não submete trabalho e não
 *   altera a classificação de antecipação assumida pelo executor.
 */
__attribute__((noinline)) inline void drenar_antecipacao_na_falha(
    soma_cpu::AntecipacaoNgram& auxiliar, prefill_grande::CicloPrefill& ciclo) noexcept {
    try {
        const auto drenagem = auxiliar.cancelar_e_drenar();
        if (drenagem.erro_pedido) ciclo.erroAntecipacao = drenagem.erro_pedido;
    } catch (...) {
        ciclo.erroLimpeza = std::current_exception();
        ciclo.invalidada = true;
    }
}

/**
 * Liga e executa o bloco sem deixar uma antecipação órfã se a ligação falhar.
 * @param plano pesos efetivamente carregados
 * @param programas formas alvo compartilhadas
 * @param paginasHOST espelho autoritativo da tabela já publicada
 * @param pedido bloco completo conhecido
 * @param configuracao opções explícitas da execução
 * @param auxiliar antecipador F9 exclusivo deste dono
 * @param tabela tabela Engram aberta
 * @param quente cache Engram da sessão
 * @param arena memória privada previamente reservada
 * @param bytesArena capacidade da memória privada
 * @param ciclo estado persistente da execução
 * @param ligacao recebe o vínculo usado, necessário para publicar controles
 * @param cache ligação guardada do dono (LIGACAO-REAPROVEITADA-1131); nulo liga o bloco por inteiro, como antes
 * @param M8B verdadeiro só na rota M8B: chama executar_prefill_M8B em vez do executor de hoje
 * @return ResultadoPrefill bloco concluído, ainda sem publicação HOST
 * @throws std::exception erro original de ligação, preparação ou execução
 * @llmdoc Se a limpeza falha, guarda erroLimpeza e invalida a sessão, mas
 *   relança a causa original. O dono deve relatar também erroAntecipacao e
 *   erroLimpeza quando presentes. A ligação e a execução têm fronteiras de erro
 *   distintas: depois da ligação, somente o executor assume a drenagem e registra
 *   sua causa original. Sem consumidor F6 implícito. O observador HOST opt-in
 *   delimita ligação e execução separadamente, sem criar sincronizações. Com cache,
 *   a fase `ligacao_admissao` continua medida no mesmo lugar e só refaz os controles
 *   GDN quando a ligação guardada vale; uma falha de ligação invalida o cache.
 */
/**
 * Aplica frequências e fator de atenção YaRN (`mscale`) nas camadas QSA do modelo de prefill grande.
 * @param modelo modelo ligado
 * @param freq_dev ponteiro GPU para 32 floats YaRN (nullptr = não altera)
 * @param mscale_yarn fator de atenção YaRN em cos/sin rotacionados (`1.0f` = nativo δ = 0)
 * @return void
 */
inline void aplicar_yarn_prefill(decltype(LigacaoPrefillGrande::modelo)& modelo,
                                 const float* freq_dev,
                                 float mscale_yarn) noexcept {
    if (!freq_dev && mscale_yarn == 1.0f) return;
    for (uint32_t i = 0; i < dimensoes_modelo::CAMADAS; ++i) {
        if (!modelo.camadas[i].QSA) continue;
        if (freq_dev) modelo.camadas[i].prepararQSA.frequencias = freq_dev;
        modelo.camadas[i].prepararQSA.mscale_yarn = mscale_yarn;
    }
}

inline prefill_grande::ResultadoPrefill executar_prefill_ligado(const Plano& plano,
    const std::vector<ProgramaPrefillCompartilhado>& programas, const std::vector<int32_t>& paginasHOST,
    const soma_cpu::PedidoAntecipacaoNgram& pedido, const prefill_grande::ConfiguracaoPrefill& configuracao,
    soma_cpu::AntecipacaoNgram& auxiliar, const engram::TabelaPLE& tabela, engram::NivelQuente& quente,
    uint64_t arena, uint64_t bytesArena, prefill_grande::CicloPrefill& ciclo, LigacaoPrefillGrande& ligacao,
    CacheLigacaoPrefillGrande* cache = nullptr, bool M8B = false,
    const OverlayDeltaE8M0Prefill* deltaE8M0 = nullptr,
    const float* yarnFreqDev = nullptr, float yarnMscale = 1.0f) {
    try {
        if (ciclo.invalidada || ciclo.controlesPendentes || ciclo.residuoPendente)
            throw std::runtime_error("prefill: session busy or invalid before binding");
        ciclo.erroLimpeza = nullptr; ciclo.erroAntecipacao = nullptr;
        prefill_grande::MedicaoHOSTPrefill medicaoLigacao("ligacao_admissao");
        if (cache)
            (void)ligar_com_cache_prefill_grande(ligacao, *cache, plano, programas, configuracao.capacidadeTokens,
                paginasHOST, arena, bytesArena, deltaE8M0, configuracao.paginasPoolQSA, configuracao.kvCacheFp8);
        else {
            ligacao = ligar_e_conferir_prefill_grande(plano, programas, configuracao.capacidadeTokens, paginasHOST,
                arena, bytesArena, configuracao.paginasPoolQSA, configuracao.kvCacheFp8);
            if (deltaE8M0) aplicar_overlay_delta_e8m0_prefill(ligacao.modelo, *deltaE8M0);
        }
        aplicar_yarn_prefill(ligacao.modelo, yarnFreqDev, yarnMscale);
        medicaoLigacao.concluir();
    } catch (...) {
        if (cache) cache->valida = false;
        ciclo.erroOriginal = std::current_exception();
        if (configuracao.antecipacaoSubmetida)
            drenar_antecipacao_na_falha(auxiliar, ciclo);
        std::rethrow_exception(ciclo.erroOriginal);
    }
    return prefill_grande::medir_HOST_prefill("execucao_nativa_ate_cerca", [&] {
        if (M8B)
            return prefill_grande::executar_prefill_M8B(pedido, configuracao, ligacao.modelo,
                auxiliar, tabela, quente, arena, bytesArena, ciclo);
        return prefill_grande::executar_prefill_grande(pedido, configuracao, ligacao.modelo,
            auxiliar, tabela, quente, arena, bytesArena, ciclo);
    });
}

}  // namespace megakernel::host_win
