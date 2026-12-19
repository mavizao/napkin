/**
 * Ligação HIP do MoE em bloco grande, independente do runtime integrado.
 *
 * Responsabilidades: enfileirar projeção/top-k, CSR, porta/expansão, redução e
 * combinação no mesmo stream, inteiras ou em etapas para o plug NPU E3; expor a conferência explícita do erro GPU;
 * enfileirar as variantes da CSR da candidata 1131 (contagem sem diagnóstico e faixas paralelas); enfileirar a CSR
 * por segmentos de tokens do MoE de N linhas do executor M8B (com e sem combinação); acumular direto na saída nos
 * lançadores que terminavam na cópia do acumulador (candidata K12b) e conferir o acumulador escolhido antes da redução.
 * @package megakernel.native.gfx1151.f4_moe_grande
 * @llmdoc Não aloca memória, não troca o caminho de produção e não sincroniza
 *   implicitamente. O chamador deve concluir antes de consumir/publicar saída.
 *   Observação HOST opt-in envolve as mesmas APIs finais sem alterar cercas.
 *   Subfronteiras emprestadas opt-in notificam CSR/aritmética sem duplicar kernels.
 *   Testemunhos por classe são conferidos somente após a cerca HIP existente;
 *   inconclusão diagnóstica nunca substitui a falha semântica original.
 *   A vista dos logits/entrada é admitida no HOST; seus resumos GPU pós-cauda
 *   não certificam os operandos originais nem excluem corrupção transitória.
 *   HC_camada3 tem dois kernels adicionais, tabela própria e controle maior;
 *   conserva a quantidade de zeragens/D2H/cercas, não o volume ou neutralidade.
 *   norma_HC_camada3 acrescenta duas fronteiras àquelas HC, com tabelas próprias
 *   por token/peso e controle ampliado nessa modalidade.
 *   projecao_QSA_HC_camada3 preserva essas fronteiras e acrescenta um kernel,
 *   tabela por token/escala compartilhada e seu próprio controle ampliado.
 *   Publicação local QSA acrescenta tabela por cabeça/token e controle próprio,
 *   sem novos lançamentos ou cercas, sem equivaler à conclusão global da combinação.
 *   Fontes da combinação amplia somente seu controle/tabela próprios e a mesma
 *   memset/D2H, preservando todos os prefixos. Contrato inválido é inconclusivo
 *   após a cerca, nunca substitui erroMoE existente nem certifica registradores.
 *   Produtores507 admite tabelas/capacidades físicas antes da cadeia, preserva
 *   prefixo499 e usa destinoD2H independente, com fontes novas ausentes fora p0.
 *   O recibo HOST é reinicializado no próprio destino, conservando os valores
 *   padrão de seus membros sem materializar outro payload integral na pilha.
 *   HC da atenção516 transporta controle para ownerHOST externo pré-Engram;
 *   conserva o recibo515 e copia seu prefixo507 somente após a cerca existente.
 *   Publicador535 usa destino5024bytes separado, na mesma retenção516 e cerca;
 *   não altera tamanho/transporte do owner516 ou dos modos históricos.
 *   A projeção do roteador do prefill varre os tokens em macro-blocos residentes no MALL (projetar_roteador) e absorve
 *   o gate do especialista compartilhado e a cópia FP16 permutada (projetar_compartilhado_copia_prefill); a cauda
 *   (fechar_roteador_onda) executa candidato::cauda com uma onda por token só sobre os logits.
 */
#pragma once
#include <algorithm>
#include <memory>
#include <cstring>
#include <exception>
#include <string>
#include "../alvo_gpu.h"  // CUs do produto (tabela runtime/alvo_gpu.py)
#include "../dimensoes_modelo.h"
#include "interface.h"
#include "roteamento.h"
#include "porta_expansao.h"
#include "reducao.h"
#include "variante_down_primeira_parcela.h"
#include "../f3_moe/roteador_f3.h"
#include "../prefill_grande/telemetria_HOST_prefill.h"
#include "../prefill_grande/observacao_subetapas_prefill.h"

namespace moe_grande {
static_assert(PASSO_TRABALHO_ROTEADOR == candidato::BYTES_TRABALHO &&
              DESLOCAMENTO_LOGITS_ROTEADOR == candidato::BYTES_CONTADOR &&
              TOKENS_POR_LADRILHO_ROTEADOR == candidato::M_MAXIMO &&
              ROTEADOS == ::roteador::EXPERTS && OCULTO == ::roteador::OCULTO,
              "Vista e orçamento devem acompanhar o trabalho do roteador F3");

/** DestinoHOST516 estável, pertencente ao Host externo, nunca à pilha do recibo.
 * @llmdoc 64bytes de metadados antecedem275056bytes de payload. Construído uma
 * vez antesEngram; pendência/leitores barram destruição antes dos paisHIP/E3. */
struct DonoHOSTHCAtencao {
    uint64_t capacidadeDestino = sizeof(ControleDiagnosticoHCAtencao), chamada = 0;
    hipStream_t fluxo = nullptr;
    void* donoHOST = nullptr;
    void (*reterDono)(void*) = nullptr;
    uint32_t pendenteFonte = 0, estadoD2H = 0, cercaComprovada = 0, leitores = 0, estado = 0, retornoHIPD2H = 0;
    ControleDiagnosticoHCAtencao dados{};
    /** Vincula o retentor real que conserva Host e sessão antes de liberar membros.
     * @param dono paiHost vivo fora do try e nos catches
     * @param reter callbackfatal existente, sem retorno com pendência
     * @return owner sem submissão pendente
     * @throws std::invalid_argument dono ou callback ausente
     * @llmdoc Não chamaHIP nem constrói payloadtemporário; make_unique inicializa
     * diretamente este objeto noheap antes da primeira cadeia. */
    DonoHOSTHCAtencao(void* dono, void (*reter)(void*)) : donoHOST(dono), reterDono(reter) {
        if (!dono || !reter) throw std::invalid_argument("ownerHOST516 sem pai ou retentor real");
    }
    DonoHOSTHCAtencao(const DonoHOSTHCAtencao&)=delete;
    DonoHOSTHCAtencao& operator=(const DonoHOSTHCAtencao&)=delete;
    /** Barra destruição de payload/pais enquanto fonte ou leitor estiver pendente.
     * @return void somente sem pendência/leitor
     * @throws Nenhuma no protocolo; callbackfatal não retorna.
     * @llmdoc Reusa retençãoHOST, sem sync/retry/free ou recuperação implícita. */
    void reter_se_pendente() const {
        if (pendenteFonte || leitores) { reterDono(donoHOST); std::terminate(); }
    }
    /** Libera destino somente depois de comprovada conclusão e fim dos leitores.
     * @return void
     * @throws Nenhuma; retentor barra a própria entrada na liberação pendente.
     * @llmdoc DestrutorHost chama este gate antes de perfil/E3/hipFree. */
    ~DonoHOSTHCAtencao() { reter_se_pendente(); }
    /** Arma destino e identidade antes da primeira submissão do bloco.
     * @param identidade chamada atual e nunca reutilizada após falha
     * @param fluxoAtual stream da mesma cadeia
     * @return void
     * @throws std::runtime_error reuso pendente, leitor ativo ou chamada inválida
     * @llmdoc Só metadados; não reconstrói owner/payload comHIPpendente. */
    void iniciar(const IdentidadeHCMOE& identidade, hipStream_t fluxoAtual) {
        if (pendenteFonte || leitores || !identidade.chamada || identidade.chamada<=chamada ||
            capacidadeDestino!=sizeof(ControleDiagnosticoHCAtencao))
            throw std::runtime_error("ownerHOST516 indisponível para nova chamada");
        chamada=identidade.chamada; fluxo=fluxoAtual; pendenteFonte=1;
        estadoD2H=0; cercaComprovada=0; estado=1; retornoHIPD2H=0;
    }
};
static_assert(offsetof(DonoHOSTHCAtencao,dados)==64 &&
    offsetof(DonoHOSTHCAtencao,capacidadeDestino)==0 && offsetof(DonoHOSTHCAtencao,chamada)==8 &&
    offsetof(DonoHOSTHCAtencao,fluxo)==16 && offsetof(DonoHOSTHCAtencao,donoHOST)==24 &&
    offsetof(DonoHOSTHCAtencao,reterDono)==32 && offsetof(DonoHOSTHCAtencao,pendenteFonte)==40 &&
    offsetof(DonoHOSTHCAtencao,estadoD2H)==44 && offsetof(DonoHOSTHCAtencao,cercaComprovada)==48 &&
    offsetof(DonoHOSTHCAtencao,leitores)==52 && offsetof(DonoHOSTHCAtencao,estado)==56 &&
    offsetof(DonoHOSTHCAtencao,retornoHIPD2H)==60 && alignof(DonoHOSTHCAtencao)==8,
    "ownerHOST516 externo sem payload automático");
static_assert(dimensoes_modelo::MODELO_ID != 1 || sizeof(DonoHOSTHCAtencao)==275120,
    "extensão ABI64 Qwen3.8 de DonoHOSTHCAtencao");
/** Destino535 pequeno pré-Engram, subordinado à retenção do owner516 externo.
 * @llmdoc Dados5024bytes mais32bytes de metadados; destrói antes do pai516.
 * A pendência516 cobre ambas asD2H até a mesma cerca. EstadoD2H2 significa
 * submissão aceita, não conclusão; leitura exige também cerca516 comprovada. */
struct DonoHOSTPublicacaoHCAtencao {
    DonoHOSTHCAtencao* donoAtencao;
    uint64_t chamada = 0;
    hipStream_t fluxo = nullptr;
    uint32_t estadoD2H = 0, retornoHIPD2H = 0;
    RegistroPublicacaoHCAtencao dados{};
    /** Liga o pai estável já adquirido peloHost externo.
     * @param pai owner516 cuja vida excede a deste destino
     * @return destino sem transporte iniciado
     * @throws std::invalid_argument pai ausente
     * @llmdoc Não submeteHIP ou materializa agregado intermediário. */
    explicit DonoHOSTPublicacaoHCAtencao(DonoHOSTHCAtencao* pai) : donoAtencao(pai) {
        if (!pai) throw std::invalid_argument("owner535 sem pai516 estável");
    }
    DonoHOSTPublicacaoHCAtencao(const DonoHOSTPublicacaoHCAtencao&)=delete;
    DonoHOSTPublicacaoHCAtencao& operator=(const DonoHOSTPublicacaoHCAtencao&)=delete;
    /** Arma os metadados depois do pai e antes de qualquer submissão.
     * @return void
     * @throws std::runtime_error pai não armado, leitor ativo ou chamada repetida
     * @llmdoc Não limpa/reconstrói o payload comHIPpendente. */
    void iniciar() {
        if (!donoAtencao->pendenteFonte || donoAtencao->leitores || donoAtencao->chamada<=chamada)
            throw std::runtime_error("owner535 sem nova chamada516 armada");
        chamada=donoAtencao->chamada; fluxo=donoAtencao->fluxo;
        estadoD2H=0; retornoHIPD2H=0;
    }
    /** Conserva os dois destinos antes da liberação dos paisHIP.
     * @return void somente após conclusão dos consumidores
     * @throws Nenhuma; gatefatal516 não retorna com pendência.
     * @llmdoc Não cria cerca, timeout ou liberação de recuperação. */
    ~DonoHOSTPublicacaoHCAtencao() { donoAtencao->reter_se_pendente(); }
};
static_assert(offsetof(DonoHOSTPublicacaoHCAtencao,dados)==32 &&
    sizeof(DonoHOSTPublicacaoHCAtencao)==5056 && alignof(DonoHOSTPublicacaoHCAtencao)==8,
    "destino535 separado preserva owner516 e recibo515");
/** Guarda de leituraHOST após conclusão, sem possuir o destino ou chamarHIP.
 * @llmdoc Exceções de formatação também encerram o leitor antes da retenção. */
struct LeituraHCAtencao {
    DonoHOSTHCAtencao& dono;
    /** Abre acesso somente ao payload realmente copiado e cercado.
     * @param proprietario destinoHOST estável da chamada atual
     * @return guarda de um leitor
     * @throws std::runtime_error transporte inconclusivo ou leitor já ativo
     * @llmdoc A cadeia é serial; nenhum leitor atravessa reuso ou outra thread. */
    explicit LeituraHCAtencao(DonoHOSTHCAtencao& proprietario) : dono(proprietario) {
        if (dono.pendenteFonte || !dono.cercaComprovada || dono.estadoD2H!=2 || dono.leitores)
            throw std::runtime_error("leituraHOST516 sem cerca e transporte válidos");
        ++dono.leitores;
    }
    LeituraHCAtencao(const LeituraHCAtencao&)=delete;
    LeituraHCAtencao& operator=(const LeituraHCAtencao&)=delete;
    /** Fecha a leitura mesmo quando a emissão lança exceção.
     * @return void
     * @throws Nenhuma.
     * @llmdoc Não altera prova de conclusão ou disponibilidade da sessão. */
    ~LeituraHCAtencao() { --dono.leitores; }
};

/**
 * Converte falha HIP em exceção explícita.
 * @param erro resultado da operação HIP
 * @return void
 * @throws std::runtime_error em qualquer código diferente de hipSuccess
 * @llmdoc Não limpa nem ignora erro de lançamento.
 */
inline void exigir_HIP(hipError_t erro) {
    if(erro != hipSuccess) throw std::runtime_error(std::string("MoE grande: ")+hipGetErrorString(erro));
}

/**
 * Confere endereço e alinhamento da entrada do contrato.
 * @param ponteiro endereço host do ponteiro device, sem desreferência
 * @param alinhamento alinhamento mínimo em bytes, potência de dois
 * @return void
 * @throws std::invalid_argument se o endereço for nulo ou desalinhado
 * @llmdoc O tamanho real da alocação é responsabilidade do executor segundo orcar.
 */
inline void exigir_ponteiro(const void* ponteiro, size_t alinhamento) {
    if(!ponteiro || (reinterpret_cast<uintptr_t>(ponteiro)&(alinhamento-1)))
        throw std::invalid_argument("MoE grande: ponteiro nulo ou desalinhado");
}

/**
 * Produz a interface existente do roteador para um ladrilho de 64 tokens.
 * @param r descritor do roteador
 * @param ladrilho índice do ladrilho
 * @return interface para escores e cauda da F3
 * @llmdoc Áreas de trabalho distintas para todos os ladrilhos; contador não é usado.
 */
__device__ __forceinline__ ::roteador::EntradaRoteador entrada_ladrilho(Roteador r, uint32_t ladrilho) {
    return {r.x+size_t(ladrilho)*64*OCULTO, r.matriz,
            r.indices+size_t(ladrilho)*64*ESCOLHAS, r.pesos+size_t(ladrilho)*64*ESCOLHAS,
            static_cast<unsigned char*>(r.trabalho)+size_t(ladrilho)*candidato::BYTES_TRABALHO};
}

/** Linhas de W_gate por onda na projeção do prefill (a F3 do persistente usa 2 e segue intocada). */
constexpr uint32_t LINHAS_ONDA_PREFILL = 8;
/** Tokens por onda na projeção do prefill: cada desempacote de peso serve a todos eles. */
constexpr uint32_t TOKENS_ONDA_PREFILL = 8;
/** Acumuladores FP32 por lane (um por par linha × token da onda). */
constexpr uint32_t ACUMULADORES_PREFILL = LINHAS_ONDA_PREFILL * TOKENS_ONDA_PREFILL;
/** Ondas da CTA no eixo das linhas; as outras ondas repartem os tokens (2 × 2 com 128 threads). */
constexpr uint32_t ONDAS_LINHAS_PREFILL = 2;
/** Ondas da CTA no eixo dos tokens. */
constexpr uint32_t ONDAS_TOKENS_PREFILL = TAMANHO_BLOCO / 32 / ONDAS_LINHAS_PREFILL;
/** Linhas de W_gate por CTA (grupo de linhas). */
constexpr uint32_t LINHAS_BLOCO_PREFILL = ONDAS_LINHAS_PREFILL * LINHAS_ONDA_PREFILL;
/** Tokens por CTA (grupo de tokens, dentro de um ladrilho de 64). */
constexpr uint32_t TOKENS_BLOCO_PREFILL = ONDAS_TOKENS_PREFILL * TOKENS_ONDA_PREFILL;
/** Grupos de linhas de W_gate. */
constexpr uint32_t GRUPOS_LINHAS_PREFILL = ROTEADOS / LINHAS_BLOCO_PREFILL;
/** Grupos de linhas de W_gate mais 1 grupo extra por bloco de 16 tokens para gate compartilhado + cópia FP16. */
constexpr uint32_t GRUPOS_LINHAS_TOTAIS_PREFILL = GRUPOS_LINHAS_PREFILL + 1;
/** Grupos de tokens por ladrilho de 64 tokens. */
constexpr uint32_t GRUPOS_TOKENS_LADRILHO_PREFILL = 64 / TOKENS_BLOCO_PREFILL;
/** Grupos de tokens de um macro-bloco (128 × 16 = 2.048 tokens, <= 10,5 MB de h residentes nos 32 MB do MALL). */
constexpr uint32_t MACRO_GRUPOS_TOKENS_PREFILL = 128;
/** Grupos de linhas de uma faixa da grade: a faixa de W (128 linhas, 640 KB) fica no L2 enquanto os tokens passam. */
constexpr uint32_t GRUPOS_FAIXA_PREFILL = 8;
/** Palavras de 32 bits (2 BF16) por metade de carga b128: a posição c é lida em duas metades b64. */
constexpr uint32_t PALAVRAS_METADE_PREFILL = 2;
/** Cargas b128 por lane numa linha de 2560 BF16 (10 × 32 lanes × 8 elementos). */
constexpr uint32_t CARGAS_LINHA_PREFILL = OCULTO / (32 * 8);
/** Bytes de uma linha de W_gate ou de um token de h (BF16). */
constexpr uint32_t BYTES_LINHA_PREFILL = OCULTO * 2;
/** Ondas por SIMD pedidas ao alocador na projeção (teto de 1536/8 = 192 VGPRs), a ocupação da base final-10. */
constexpr uint32_t ONDAS_SIMD_ROTEADOR_PREFILL = 8;
static_assert(TAMANHO_BLOCO / 32 == ONDAS_LINHAS_PREFILL * ONDAS_TOKENS_PREFILL && 64 % TOKENS_BLOCO_PREFILL == 0 &&
              MACRO_GRUPOS_TOKENS_PREFILL % GRUPOS_TOKENS_LADRILHO_PREFILL == 0 &&
              ROTEADOS % LINHAS_BLOCO_PREFILL == 0 && GRUPOS_LINHAS_PREFILL % GRUPOS_FAIXA_PREFILL == 0 &&
              ACUMULADORES_PREFILL == 64 && OCULTO % (32 * 8) == 0 && CARGAS_LINHA_PREFILL >= 1,
              "projeção do prefill: ondas 2x2 de 8x8, ladrilho de 64 tokens inteiro em grupos e macro-blocos, faixas inteiras");

/**
 * Grupos de tokens de 16 de todos os ladrilhos (o último ladrilho também conta 4 grupos).
 * @param tokens tokens do bloco
 * @return ladrilhos × GRUPOS_TOKENS_LADRILHO_PREFILL
 * @llmdoc Grupos além de m no último ladrilho existem na grade e saem sem trabalho.
 */
__host__ __device__ constexpr uint32_t grupos_tokens_prefill(uint32_t tokens) {
    return (tokens + 63) / 64 * GRUPOS_TOKENS_LADRILHO_PREFILL;
}

/**
 * CTAs da grade 1D do projetar_roteador (projeção de W_gate + gate compartilhado e cópia FP16).
 * @param tokens tokens do bloco
 * @return GRUPOS_LINHAS_TOTAIS_PREFILL × grupos_tokens_prefill(tokens)
 * @llmdoc Usado pelo enfileirar_roteador; cada grupo de 16 tokens recebe GRUPOS_LINHAS_PREFILL CTAs de W_gate e 1 CTA
 *   de gate compartilhado + cópia FP16 dentro do mesmo macro-bloco de 2.048 tokens.
 */
__host__ __device__ constexpr uint32_t blocos_projecao_prefill(uint32_t tokens) {
    return GRUPOS_LINHAS_TOTAIS_PREFILL * grupos_tokens_prefill(tokens);
}

/**
 * Elemento i (0..3) de uma metade b64 de carga b128 de BF16, estendido a FP32.
 * @param v metade (palavras x, y = elementos 4p..4p+3 da carga)
 * @param i posição na metade, constante depois do desenrolar
 * @return o mesmo operando FP32 de candidato::acumular_b128 (lo << 16 nos pares, hi & 0xffff0000 nos ímpares)
 * @llmdoc A extensão BF16 → FP32 é exata; só muda quantas vezes cada carga é estendida.
 */
__device__ __forceinline__ float elemento_metade(const uint2& v, uint32_t i) {
    const uint32_t palavra = (i >> 1) == 0 ? v.x : v.y;
    return __uint_as_float((i & 1u) ? (palavra & 0xffff0000u) : (palavra << 16));
}

/**
 * Cargas de uma metade da posição c: as 8 linhas de peso e os 8 tokens de h da onda.
 * @llmdoc Um dos dois jogos de registradores do laço de c em escores_prefill.
 */
struct MetadeRoteadorPrefill {
    uint2 peso[LINHAS_ONDA_PREFILL];
    uint2 h[TOKENS_ONDA_PREFILL];
};

/**
 * Inícios (uniformes na onda) das 8 linhas de W_gate e dos 8 tokens de h da onda.
 * @llmdoc Base uniforme + deslocamento de 32 bits da lane: as cargas saem na forma global_load v, v_desl, s[base].
 */
struct BasesRoteadorPrefill {
    const unsigned char* peso[LINHAS_ONDA_PREFILL];
    const unsigned char* h[TOKENS_ONDA_PREFILL];
};

/**
 * Carga b64 da global como leitura atômica relaxada de escopo de onda.
 * @param base início uniforme da linha ou do token
 * @param deslocamento bytes a partir da base (por lane), múltiplo de 16
 * @param parte 0 ou 8: metade do b128 (constante depois do desenrolar)
 * @return as duas palavras (x no endereço menor)
 * @llmdoc No gfx11 a leitura relaxada de escopo de onda é o mesmo global_load_b64, sem bits de cache. Ser atômica
 *   impede o InstCombine de juntar a carga do fim da volta com a do prólogo num load depois do phi (o que trazia o
 *   pedido da metade seguinte para o topo da volta, colado à espera vmcnt(0)). A parte entra como deslocamento à
 *   parte do ponteiro (imediato da instrução), não somada ao deslocamento de 32 bits da lane.
 */
__device__ __forceinline__ uint2 carregar_b64_prefill(const unsigned char* base, uint32_t deslocamento, uint32_t parte) {
    const unsigned char* endereco = base + deslocamento;
    const unsigned long long v = __hip_atomic_load(reinterpret_cast<const unsigned long long*>(endereco + parte),
                                                   __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_WAVEFRONT);
    return make_uint2(uint32_t(v), uint32_t(v >> 32));
}

/**
 * Pede as cargas b64 da metade `metade` (0..19) da linha: elementos 4·metade..4·metade+3 de cada lane.
 * @param destino jogo que recebe as cargas
 * @param bases inícios uniformes das linhas e dos tokens da onda
 * @param deslocamentoLane 16 × lane
 * @param metade índice da metade na linha: posição c = metade / 2, parte = metade % 2
 * @return void
 * @llmdoc Só cargas, sem espera: o consumo fica para depois da outra metade. O b64 da lane na metade (c, p) começa
 *   no byte 16·(32c + lane) + 8p da linha, o mesmo b128 de candidato::escores lido em duas vezes.
 */
__device__ __forceinline__ void pedir_metade_prefill(MetadeRoteadorPrefill& destino, const BasesRoteadorPrefill& bases,
                                                     uint32_t deslocamentoLane, uint32_t metade) {
    const uint32_t deslocamento = deslocamentoLane + (metade >> 1) * 512, parte = (metade & 1u) * 8;
#pragma unroll
    for (uint32_t j = 0; j < LINHAS_ONDA_PREFILL; ++j)
        destino.peso[j] = carregar_b64_prefill(bases.peso[j], deslocamento, parte);
#pragma unroll
    for (uint32_t t = 0; t < TOKENS_ONDA_PREFILL; ++t)
        destino.h[t] = carregar_b64_prefill(bases.h[t], deslocamento, parte);
}

/** Valores estendidos por elemento da metade: as 8 linhas de peso e depois os 8 tokens de h. */
constexpr uint32_t VALORES_ELEMENTO_VAZAO = LINHAS_ONDA_PREFILL + TOKENS_ONDA_PREFILL;
/** Elementos (BF16) de cada lane numa metade b64. */
constexpr uint32_t ELEMENTOS_METADE_VAZAO = 2 * PALAVRAS_METADE_PREFILL;
/** Quadras (2 linhas × 2 tokens) de fmaf por elemento. */
constexpr uint32_t QUADRAS_ELEMENTO_VAZAO = ACUMULADORES_PREFILL / 4;
/** Grupos de ordem no fonte por elemento: cada grupo junta 2 quadras (8 fmaf) e 2 extensões do elemento seguinte. */
constexpr uint32_t GRUPOS_ELEMENTO_VAZAO = 8;
static_assert(QUADRAS_ELEMENTO_VAZAO == 2 * GRUPOS_ELEMENTO_VAZAO && VALORES_ELEMENTO_VAZAO == 2 * GRUPOS_ELEMENTO_VAZAO,
              "roteador-vazao: 2 quadras e 2 extensões por grupo");

/**
 * Valor v (0..15) do elemento i da metade, estendido a FP32: v < 8 é a linha de peso v, v ≥ 8 é o token v − 8.
 * @param cargas jogo da metade
 * @param i elemento na metade (0..3), constante depois do desenrolar
 * @param v índice do valor, constante depois do desenrolar
 * @return o mesmo operando FP32 de elemento_metade
 * @llmdoc Só reorganiza qual extensão sai em qual ponto do escalonamento; a extensão é a de elemento_metade.
 */
__device__ __forceinline__ float valor_elemento_vazao(const MetadeRoteadorPrefill& cargas, uint32_t i, uint32_t v) {
    return v < LINHAS_ONDA_PREFILL ? elemento_metade(cargas.peso[v], i)
                                   : elemento_metade(cargas.h[v - LINHAS_ONDA_PREFILL], i);
}

/**
 * Acumula uma metade nos 64 logits da onda, com a extensão do elemento seguinte intercalada às fmaf do atual.
 * @param s acumuladores [linha][token], atualizados
 * @param cargas jogo da metade
 * @return void
 * @llmdoc Os elementos i = 0..3 da metade entram em ordem; em cada um, as 16 quadras (2 linhas × 2 tokens, em ordem
 *   cruzada: fmaf vizinhas não dividem peso nem x; s[j][t] = fmaf(peso_j[i], h_t[i], s[j][t])) saem na mesma
 *   região de escalonamento que as 16 extensões (v_lshlrev/v_and) do elemento i + 1, com uma barreira só no fim do
 *   elemento (barreira por grupo de 8 fmaf deixa poucas parelhas sem conflito de banco e as fmaf saem simples). As extensões só existem no
 *   slot Y do VOPD; ao lado das fmaf, saem como
 *   v_dual_fmac :: v_dual_lshlrev/and em vez de instruções simples. Por acumulador, os elementos 8c+4p+i entram em
 *   ordem crescente de i, uma fmaf por elemento, e a metade p = 0 antes da 1: a mesma sequência de fmaf de
 *   candidato::acumular_b128. Os valores vivos são os de 2 elementos. Os 64 acumuladores são independentes entre si.
 */
__device__ __forceinline__ void acumular_metade_vazao(float (&s)[LINHAS_ONDA_PREFILL][TOKENS_ONDA_PREFILL],
                                                      const MetadeRoteadorPrefill& cargas) {
    float atual[VALORES_ELEMENTO_VAZAO];
#pragma unroll
    for (uint32_t v = 0; v < VALORES_ELEMENTO_VAZAO; ++v) atual[v] = valor_elemento_vazao(cargas, 0, v);
    __builtin_amdgcn_sched_barrier(0);
#pragma unroll
    for (uint32_t i = 0; i < ELEMENTOS_METADE_VAZAO; ++i) {
        float seguinte[VALORES_ELEMENTO_VAZAO];
        const float* peso = atual;
        const float* x = atual + LINHAS_ONDA_PREFILL;
#pragma unroll
        for (uint32_t g = 0; g < GRUPOS_ELEMENTO_VAZAO; ++g) {
            if (i + 1 < ELEMENTOS_METADE_VAZAO) {
                seguinte[2 * g] = valor_elemento_vazao(cargas, i + 1, 2 * g);
                seguinte[2 * g + 1] = valor_elemento_vazao(cargas, i + 1, 2 * g + 1);
            }
#pragma unroll
            for (uint32_t k = 2 * g; k < 2 * g + 2; ++k) {
                // quadra k na ordem cruzada: t em passos de 2 por fora, j em passos de 2 por dentro
                const uint32_t t = 2 * (k / (LINHAS_ONDA_PREFILL / 2)), j = 2 * (k % (LINHAS_ONDA_PREFILL / 2));
                s[j][t] = fmaf(peso[j], x[t], s[j][t]);
                s[j + 1][t + 1] = fmaf(peso[j + 1], x[t + 1], s[j + 1][t + 1]);
                s[j + 1][t] = fmaf(peso[j + 1], x[t], s[j + 1][t]);
                s[j][t + 1] = fmaf(peso[j], x[t + 1], s[j][t + 1]);
            }
        }
        __builtin_amdgcn_sched_barrier(0);
        if (i + 1 < ELEMENTOS_METADE_VAZAO) {
#pragma unroll
            for (uint32_t v = 0; v < VALORES_ELEMENTO_VAZAO; ++v) atual[v] = seguinte[v];
        }
    }
}

/**
 * Um passo da soma transposta: o par de lanes l, l ^ D junta grupos de D lanes em grupos de 2D.
 * @tparam D distância do par (1, 2, 4, 8, 16, na ordem de f3moe::somar_grupo)
 * @tparam N acumuladores válidos em v antes do passo (64/32/16/8/4)
 * @param v somas parciais da lane; depois do passo, v[0..N/2) válidos
 * @param lane lane da onda
 * @return void
 * @llmdoc A lane com o bit D apagado fica com v[q] e a com o bit aceso com v[q + N/2]; cada uma manda à parceira a
 *   metade que não fica. O nó novo é sempre (parcial do grupo de lanes mais baixo) + (parcial do grupo mais alto),
 *   o mesmo nó, com o mesmo operando à esquerda, que somar_grupo<32> forma na lane 0. A troca é a própria
 *   f3moe::trocar_xor<D> (DPP row_xmask ou v_permlanex16). Molde: a soma transposta da r58 (moe-resto-r1).
 */
template <uint32_t D, uint32_t N>
__device__ __forceinline__ void somar_transposto_passo(float (&v)[ACUMULADORES_PREFILL], uint32_t lane) {
    const bool alto = (lane & D) != 0;
#pragma unroll
    for (uint32_t q = 0; q < N / 2; ++q) {
        const float baixo = v[q], cima = v[q + N / 2];
        const float recebido = f3moe::trocar_xor<D>(alto ? baixo : cima);
        const float primeiro = alto ? recebido : baixo, segundo = alto ? cima : recebido;
        v[q] = primeiro + segundo;
    }
}

/**
 * Escores de 8 linhas × 8 tokens de uma onda, com reúso de h e do peso.
 * @param e entrada do ladrilho (h BF16 [m][2560], W_gate, trabalho com logits)
 * @param m tokens do ladrilho (1..64)
 * @param t0 primeiro token da onda no ladrilho (< m)
 * @param r0 primeira linha de W_gate da onda
 * @return void
 * @llmdoc Só o prefill chama: candidato::escores (roteador_f3.h) continua intacto para o persistente do decode.
 *   As 20 metades da linha (posição c = metade / 2) andam em dois jogos de registradores: a metade seguinte é pedida
 *   antes de acumular a atual (laço c = 0..8; a posição 9 fica fora dele e só pede a metade 19, sem reler nada).
 *   Por (linha, token) o acumulador começa em 0, recebe c = 0..9 em ordem e, em cada c,
 *   fmaf(peso, x, s) nos elementos 8c..8c+7 da lane na ordem de acumular_b128; depois a soma entre lanes forma os
 *   mesmos nós de f3moe::somar_grupo<32> (somar_transposto_passo, D = 1..16), e a lane l fica com os logits
 *   k = 2·inverso5(l) + {0, 1}, k = linha·8 + token: a mesma sequência de operações FP32 da F3, logo os mesmos bits.
 *   Tokens além de m leem o token m − 1 (endereço válido) e não gravam. Sem LDS e sem barreira. O acumulador de cada
 *   metade é acumular_metade_vazao.
 */
__device__ __forceinline__ void escores_prefill(const ::roteador::EntradaRoteador& e, uint32_t m, uint32_t t0,
                                                uint32_t r0) {
    const uint32_t lane = threadIdx.x % 32, deslocamentoLane = 16 * lane;
    float* lg = candidato::logits(e);
    BasesRoteadorPrefill bases;
#pragma unroll
    for (uint32_t j = 0; j < LINHAS_ONDA_PREFILL; ++j)
        // o min (sempre r0 + j, pois r0 ≤ ROTEADOS − 8) impede o compilador de juntar as 8 linhas numa base só com
        // deslocamentos constantes de 5 120 B, fora do alcance do imediato, o que montava endereços de 64 bits em VGPR
        bases.peso[j] = reinterpret_cast<const unsigned char*>(e.w_gate) +
                        size_t(min(r0 + j, ROTEADOS - 1)) * BYTES_LINHA_PREFILL;
#pragma unroll
    for (uint32_t t = 0; t < TOKENS_ONDA_PREFILL; ++t)
        bases.h[t] = reinterpret_cast<const unsigned char*>(e.h) + size_t(min(t0 + t, m - 1)) * BYTES_LINHA_PREFILL;
    float s[LINHAS_ONDA_PREFILL][TOKENS_ONDA_PREFILL];
#pragma unroll
    for (uint32_t j = 0; j < LINHAS_ONDA_PREFILL; ++j)
#pragma unroll
        for (uint32_t t = 0; t < TOKENS_ONDA_PREFILL; ++t) s[j][t] = 0.f;
    MetadeRoteadorPrefill primeira, segunda;
    pedir_metade_prefill(primeira, bases, deslocamentoLane, 0);
#pragma unroll 1
    for (uint32_t c = 0; c + 1 < CARGAS_LINHA_PREFILL; ++c) {
        pedir_metade_prefill(segunda, bases, deslocamentoLane, 2 * c + 1);
        // barreira de escalonamento: o pedido fica antes das fmaf da outra metade (o escalonador o descia até a
        // espera para poupar registradores)
        __builtin_amdgcn_sched_barrier(0);
        acumular_metade_vazao(s,primeira);
        pedir_metade_prefill(primeira, bases, deslocamentoLane, 2 * c + 2);
        __builtin_amdgcn_sched_barrier(0);
        acumular_metade_vazao(s,segunda);
    }
    // última posição (c = 9) fora do laço: só a metade 19 a pedir, sem reler nenhuma metade
    pedir_metade_prefill(segunda, bases, deslocamentoLane, 2 * CARGAS_LINHA_PREFILL - 1);
    __builtin_amdgcn_sched_barrier(0);
    acumular_metade_vazao(s,primeira);
    __builtin_amdgcn_sched_barrier(0);
    acumular_metade_vazao(s,segunda);
    float v[ACUMULADORES_PREFILL];
#pragma unroll
    for (uint32_t i = 0; i < ACUMULADORES_PREFILL; ++i) v[i] = s[i / TOKENS_ONDA_PREFILL][i % TOKENS_ONDA_PREFILL];
    somar_transposto_passo<1, 64>(v, lane);
    somar_transposto_passo<2, 32>(v, lane);
    somar_transposto_passo<4, 16>(v, lane);
    somar_transposto_passo<8, 8>(v, lane);
    somar_transposto_passo<16, 4>(v, lane);
    const uint32_t base = 2 * (__builtin_bitreverse32(lane) >> 27);
#pragma unroll
    for (uint32_t q = 0; q < 2; ++q) {
        const uint32_t k = base + q, linha = k / TOKENS_ONDA_PREFILL, token = t0 + k % TOKENS_ONDA_PREFILL;
        if (token < m) lg[size_t(token) * ROTEADOS + r0 + linha] = v[q];
    }
}

/**
 * Início da cópia FP16 permutada da entrada, gravada para a porta de expansão MoE.
 * @param r descritor do roteador
 * @return r.trabalho − bytes_ativacao_FP16(r.tokens): o fim da área de parcelas
 * @throws Não lança; exige a área de parcelas reservada imediatamente antes do trabalho do roteador.
 * @llmdoc ligar_MoE reserva parcelas e logo depois o trabalho do roteador e confere no HOST que o fim das parcelas
 *   é o começo do trabalho (o tamanho das parcelas, PARCELAS*M*OCULTO*4, é múltiplo do alinhamento do cursor).
 *   Assim este endereço é o mesmo de ativacao_porta (parcelas + deslocamento_ativacao_FP16), sem campo novo nos
 *   descritores dos kernels.
 */
__device__ __forceinline__ uint16_t* copia_ativacao_FP16(const Roteador& r) {
    return reinterpret_cast<uint16_t*>(static_cast<unsigned char*>(r.trabalho) - bytes_ativacao_FP16(r.tokens));
}

/**
 * Calcula a sigmoid do especialista compartilhado e grava a cópia FP16 permutada para até 16 tokens de um grupo.
 * @param r descritor do roteador
 * @param token0 índice global do primeiro token do grupo (< r.tokens, múltiplo de TOKENS_BLOCO_PREFILL)
 * @param m tokens válidos do grupo (1..TOKENS_BLOCO_PREFILL)
 * @return void
 * @llmdoc Executado pelo grupo de linha extra de projetar_roteador enquanto o macro-bloco de 2.048 tokens de h está
 *   quente no MALL. A linha de r.matriz_compartilhada é carregada uma vez nos registradores da onda e reutilizada nos
 *   até 4 tokens atribuídos à onda (j = onda, onda + 4, ...). Por token, a cadeia de CARGAS_LINHA_PREFILL cargas b128,
 *   candidato::acumular_b128, converter_bloco, f3moe::somar_grupo<32> e 1/(1+expf(-acumulado)) é idêntica (δ = 0).
 */
__device__ __forceinline__ void projetar_compartilhado_copia_prefill(const Roteador& r, uint32_t token0, uint32_t m) {
    const uint32_t onda = threadIdx.x / 32, lane = threadIdx.x % 32;
    const uint4* __restrict__ const pesos = reinterpret_cast<const uint4*>(r.matriz_compartilhada);
    const uint16_t* __restrict__ const base_x = r.x;
    uint16_t* __restrict__ const base_copia = copia_ativacao_FP16(r);
    float* __restrict__ const base_comp = r.compartilhado;
    uint4 pesos_reg[CARGAS_LINHA_PREFILL];
#pragma unroll
    for (uint32_t c = 0; c < CARGAS_LINHA_PREFILL; ++c) pesos_reg[c] = pesos[c * 32 + lane];
    for (uint32_t j = onda; j < m; j += TAMANHO_BLOCO / 32) {
        const uint4* __restrict__ const x = reinterpret_cast<const uint4*>(base_x + size_t(token0 + j) * OCULTO);
        uint4* __restrict__ const copia = reinterpret_cast<uint4*>(base_copia + size_t(token0 + j) * OCULTO);
        uint4 blocos[CARGAS_LINHA_PREFILL];
#pragma unroll
        for (uint32_t c = 0; c < CARGAS_LINHA_PREFILL; ++c) blocos[c] = x[c * 32 + lane];
        float acumulado = 0.f;
#pragma unroll
        for (uint32_t c = 0; c < CARGAS_LINHA_PREFILL; ++c) {
            candidato::acumular_b128(pesos_reg[c], blocos[c], acumulado);
            copia[c * 32 + lane] = converter_bloco(blocos[c]);
        }
        acumulado = f3moe::somar_grupo<32>(acumulado);
        if (lane == 0) base_comp[token0 + j] = 1.f / (1.f + expf(-acumulado));
    }
}

/**
 * Projeta todos os ladrilhos de tokens em macro-blocos de 2.048 tokens, absorvendo gate compartilhado e cópia FP16.
 * @param r roteador com trabalho reservado
 * @return void
 * @llmdoc Grade blocos_projecao_prefill(tokens). Os grupos de 16 tokens são particionados em macro-blocos de até
 *   MACRO_GRUPOS_TOKENS_PREFILL (2.048 tokens, <= 10,5 MB de h residentes nos 32 MB do MALL). Dentro de cada
 *   macro-bloco, varrem-se primeiro as faixas de GRUPOS_FAIXA_PREFILL grupos de linhas de W_gate (128 linhas no L2
 *   enquanto os tokens do macro-bloco passam) e, em seguida, 1 CTA por grupo de 16 tokens que executa
 *   projetar_compartilhado_copia_prefill reutilizando h quente no MALL. Mesma cadeia FP32 por logit (escores_prefill)
 *   e por gate compartilhado (δ = 0), eliminando 3 releituras DRAM de h nas faixas de W_gate e a 5ª leitura na cauda.
 */
static __global__ __launch_bounds__(TAMANHO_BLOCO, ONDAS_SIMD_ROTEADOR_PREFILL) void projetar_roteador(Roteador r) {
    const uint32_t totalGruposTokens = grupos_tokens_prefill(r.tokens);
    const uint32_t ctasMacroCheio = MACRO_GRUPOS_TOKENS_PREFILL * GRUPOS_LINHAS_TOTAIS_PREFILL;
    const uint32_t macro = blockIdx.x / ctasMacroCheio;
    const uint32_t idxNoMacro = blockIdx.x % ctasMacroCheio;
    const uint32_t gtBase = macro * MACRO_GRUPOS_TOKENS_PREFILL;
    const uint32_t gtMacro = min(MACRO_GRUPOS_TOKENS_PREFILL, totalGruposTokens - gtBase);
    const uint32_t ctasProjecaoMacro = gtMacro * GRUPOS_LINHAS_PREFILL;
    if (idxNoMacro >= ctasProjecaoMacro) {
        const uint32_t grupoTokens = gtBase + (idxNoMacro - ctasProjecaoMacro);
        const uint32_t token0 = grupoTokens * TOKENS_BLOCO_PREFILL;
        if (token0 >= r.tokens) return;
        const uint32_t mGrupo = min(TOKENS_BLOCO_PREFILL, r.tokens - token0);
        projetar_compartilhado_copia_prefill(r, token0, mGrupo);
        return;
    }
    const uint32_t porFaixa = GRUPOS_FAIXA_PREFILL * gtMacro;
    const uint32_t faixa = idxNoMacro / porFaixa, resto = idxNoMacro % porFaixa;
    const uint32_t grupoTokens = gtBase + resto / GRUPOS_FAIXA_PREFILL;
    const uint32_t grupoLinhas = faixa * GRUPOS_FAIXA_PREFILL + resto % GRUPOS_FAIXA_PREFILL;
    const uint32_t ladrilho = grupoTokens / GRUPOS_TOKENS_LADRILHO_PREFILL;
    const uint32_t m = min(64u, r.tokens - ladrilho * 64);
    const uint32_t onda = __builtin_amdgcn_readfirstlane(threadIdx.x / 32);
    const uint32_t t0 = grupoTokens % GRUPOS_TOKENS_LADRILHO_PREFILL * TOKENS_BLOCO_PREFILL +
                        onda / ONDAS_LINHAS_PREFILL * TOKENS_ONDA_PREFILL;
    if (t0 >= m) return;
    const uint32_t r0 = grupoLinhas * LINHAS_BLOCO_PREFILL + onda % ONDAS_LINHAS_PREFILL * LINHAS_ONDA_PREFILL;
    escores_prefill(entrada_ladrilho(r, ladrilho), m, t0, r0);
}

/** Tokens por CTA da cauda por onda: um por onda; divide 64, então o grupo nunca cruza ladrilhos. */
constexpr uint32_t TOKENS_GRUPO_CAUDA = TAMANHO_BLOCO / 32;
static_assert(TOKENS_GRUPO_CAUDA == candidato::ONDAS && 64 % TOKENS_GRUPO_CAUDA == 0,
              "cauda por onda: um token por onda da CTA, grupos inteiros dentro do ladrilho");

/**
 * Interface F3 de um grupo de tokens que começa no token global `token0`, dentro de um ladrilho.
 * @param r descritor do roteador
 * @param token0 primeiro token do grupo (múltiplo de TOKENS_GRUPO_CAUDA)
 * @return entrada cujo token 0 é `token0`: logits(e) aponta para a linha do token na área do seu ladrilho
 * @llmdoc Só aritmética de ponteiros sobre entrada_ladrilho: trabalho avança mm0 linhas de logits, de modo que
 *   candidato::logits (trabalho + BYTES_CONTADOR) cai na linha mm0 do ladrilho. O contador do ladrilho não é lido
 *   nem gravado pela cauda. h, ids e pesos avançam mm0 tokens.
 */
__device__ __forceinline__ ::roteador::EntradaRoteador entrada_grupo_cauda(const Roteador& r, uint32_t token0) {
    const uint32_t ladrilho = token0 / 64, mm0 = token0 % 64;
    const auto e = entrada_ladrilho(r,ladrilho);
    return {e.h+size_t(mm0)*OCULTO, e.w_gate, e.ids+size_t(mm0)*ESCOLHAS, e.pesos+size_t(mm0)*ESCOLHAS,
            static_cast<unsigned char*>(e.trabalho)+size_t(mm0)*ROTEADOS*sizeof(float)};
}

/**
 * Fecha top-k e renormalização dos logits com uma onda por token (sem reler h).
 * @param r roteador com escores completos
 * @return void
 * @llmdoc Grade (tokens + 3) / 4: a CTA g trata os tokens 4g..4g + 3, a onda w o token 4g + w em candidato::cauda;
 *   o gate compartilhado e a cópia FP16 já foram gravados por projetar_roteador.
 */
static __global__ __launch_bounds__(TAMANHO_BLOCO) void fechar_roteador_onda(Roteador r) {
    const uint32_t token0 = blockIdx.x*TOKENS_GRUPO_CAUDA;
    const uint32_t m = min(TOKENS_GRUPO_CAUDA,r.tokens-token0);
    candidato::cauda(entrada_grupo_cauda(r,token0),m);
}

/**
 * Enfileira roteamento de todos os tokens, sem bloquear o host.
 * @param r matrizes BF16, saídas e trabalho
 * @param fluxo stream único do executor
 * @return void
 * @throws std::invalid_argument em descritor incompleto ou capacidade insuficiente
 * @throws std::runtime_error em falha HIP de lançamento
 * @llmdoc O chamador usa indices/pesos/compartilhado resultantes na Entrada de
 *   enfileirar; pode reutilizar trabalho entre camadas depois da cauda.
 */

inline void enfileirar_roteador(Roteador r, hipStream_t fluxo) {
    const Orcamento o = orcar(r.tokens);
    exigir_ponteiro(r.x,16); exigir_ponteiro(r.matriz,16); exigir_ponteiro(r.matriz_compartilhada,16);
    exigir_ponteiro(r.indices,4); exigir_ponteiro(r.pesos,4); exigir_ponteiro(r.compartilhado,4);
    exigir_ponteiro(r.trabalho,16);
    if(r.bytes_trabalho < o.trabalho_roteador) throw std::invalid_argument("MoE grande: trabalho do roteador insuficiente");
    hipLaunchKernelGGL(projetar_roteador,dim3(blocos_projecao_prefill(r.tokens)),dim3(TAMANHO_BLOCO),0,fluxo,r);
    exigir_HIP(hipGetLastError());
    const uint32_t grupos = (r.tokens+TOKENS_GRUPO_CAUDA-1)/TOKENS_GRUPO_CAUDA;
    hipLaunchKernelGGL(fechar_roteador_onda,dim3(grupos),dim3(TAMANHO_BLOCO),0,fluxo,r);
    exigir_HIP(hipGetLastError());
}

/** Confere limites e identidade de uma vista HC antes de qualquer acesso GPU.
 * @param vista reserva real e identidade da chamada, ou vista inteiramente vazia
 * @param diagnostico controle histórico selecionado para o latch
 * @param tokens quantidade da chamada ativa, não capacidade presumida
 * @return void
 * @throws std::invalid_argument vista parcial, overflow, alias ou identidade inválida
 * @llmdoc Nenhuma leitura device. Tabela e controle exigem bases alinhadas256,
 * capacidades reais, independência e identidade não nula limitada à camada3.
 * A norma exige também tabela por token e peso compartilhado, ambos disjuntos
 * entre si e do controle/tabela HC; vista parcial é recusada em qualquer modo.
 * Projeção exige também tabela por token, escala compartilhada e prefixo norma
 * no mesmo endereço, sem ampliar o controle dos modos anteriores. Publicação535
 * exige280320bytes no mesmo banco, com payload5024 integral e prefixo516 intacto.
 */
inline void conferir_vista_HC(const VistaHCMOE& vista, const ControleDiagnosticoMOE* diagnostico, uint32_t tokens) {
    if (vista.publicacaoHCAtencao) {
        const auto base=reinterpret_cast<uintptr_t>(vista.controleHCAtencao);
        if (!base || vista.bytesControle!=BYTES_CONTROLE_PUBLICACAO_HC_ATENCAO_RESERVADOS ||
            BYTES_CONTROLE_PUBLICACAO_HC_ATENCAO_RESERVADOS>UINTPTR_MAX-base ||
            reinterpret_cast<uintptr_t>(vista.publicacaoHCAtencao)!=base+DESLOCAMENTO_PUBLICACAO_HC_ATENCAO)
            throw std::invalid_argument("vista535 fora dos5024bytes contratados do controle516");
        exigir_ponteiro(vista.publicacaoHCAtencao,8);
    }
    if (!vista.controleHCAtencao && (vista.registrosHCAtencao || vista.bytesRegistrosHCAtencao ||
        vista.capacidadesPesosHCAtencao.norma || vista.capacidadesPesosHCAtencao.escalaBaixo ||
        vista.capacidadesPesosHCAtencao.escalaCima || vista.capacidadesPesosHCAtencao.bytesNorma ||
        vista.capacidadesPesosHCAtencao.bytesEscalaBaixo || vista.capacidadesPesosHCAtencao.bytesEscalaCima))
        throw std::invalid_argument("vista516 parcial sem modo explícito");
    if (vista.controleHCAtencao) {
        const uintptr_t base=reinterpret_cast<uintptr_t>(vista.registrosProjecaoEntradaQSA);
        if (!vista.controleProdutoresQSA || &vista.controleHCAtencao->produtores!=vista.controleProdutoresQSA ||
            tokens!=2048 || vista.capacidade!=2048 || vista.bytesControle!=(vista.publicacaoHCAtencao ?
                BYTES_CONTROLE_PUBLICACAO_HC_ATENCAO_RESERVADOS : BYTES_CONTROLE_HC_ATENCAO_RESERVADOS) ||
            vista.bytesProjecaoEntradaQSA!=BYTES_FAIXA_P0_HC_ATENCAO ||
            vista.bytesRegistrosHCAtencao!=BYTES_TABELA_HC_ATENCAO ||
            BYTES_FAIXA_P0_HC_ATENCAO>UINTPTR_MAX-base ||
            reinterpret_cast<uintptr_t>(vista.registrosHCAtencao)!=base+DESLOCAMENTO_TABELA_HC_ATENCAO)
            throw std::invalid_argument("vista516 sem prefixo507 ou tail integral contido na faixaP0");
        exigir_ponteiro(vista.controleHCAtencao,256); exigir_ponteiro(vista.registrosHCAtencao,256);
    }
    if (!vista.controleProdutoresQSA && (vista.registrosProjecaoEntradaQSA || vista.registrosEntradaParcialQSA ||
        vista.registrosSaidaParcialQSA || vista.bytesProjecaoEntradaQSA || vista.bytesEntradaParcialQSA || vista.bytesSaidaParcialQSA ||
        vista.capacidadesFisicasQSA.cacheK || vista.capacidadesFisicasQSA.cacheV || vista.capacidadesFisicasQSA.tabela ||
        vista.capacidadesFisicasQSA.bytesCacheK || vista.capacidadesFisicasQSA.bytesCacheV || vista.capacidadesFisicasQSA.bytesTabela))
        throw std::invalid_argument("vista507 parcial sem modo produtores explícito");
    if (vista.controleProdutoresQSA) {
        if (!vista.controleFontesCombinarQSA || &vista.controleProdutoresQSA->fontes != vista.controleFontesCombinarQSA || tokens != 2048 ||
            vista.bytesControle < sizeof(ControleDiagnosticoProdutoresQSA) ||
            vista.bytesProjecaoEntradaQSA < size_t(2048) * sizeof(RegistroProjecaoEntradaQSA) ||
            vista.bytesEntradaParcialQSA < size_t(2048) * sizeof(RegistroEntradaParcialQSA) ||
            vista.bytesSaidaParcialQSA < size_t(2048) * sizeof(RegistroSaidaParcialQSA))
            throw std::invalid_argument("produtores507 sem prefixo499 ou tabelas integrais");
        exigir_ponteiro(vista.registrosProjecaoEntradaQSA,256);
        exigir_ponteiro(vista.registrosEntradaParcialQSA,256);
        exigir_ponteiro(vista.registrosSaidaParcialQSA,256);
    }
    if (!vista.controleFontesCombinarQSA && (vista.registrosFontesCombinarQSA || vista.bytesRegistrosFontesCombinarQSA))
        throw std::invalid_argument("vista das fontes da combinação QSA parcial sem modo explícito");
    if (vista.controleFontesCombinarQSA && (!vista.controlePublicacaoLocalQSA ||
        &vista.controleFontesCombinarQSA->publicacao != vista.controlePublicacaoLocalQSA || tokens != 2048))
        throw std::invalid_argument("fontes da combinação QSA exigem prefixo local completo e M2048");
    if (!vista.controlePublicacaoLocalQSA && (vista.registrosPublicacaoLocalQSA || vista.bytesRegistrosPublicacaoLocalQSA))
        throw std::invalid_argument("vista da publicação local QSA parcial sem modo explícito");
    if (vista.controlePublicacaoLocalQSA && (!vista.controleProjecaoQSA ||
        &vista.controlePublicacaoLocalQSA->projecao != vista.controleProjecaoQSA))
        throw std::invalid_argument("controle da publicação local QSA sem prefixo projeção correspondente");
    if (!vista.controleProjecaoQSA && (vista.registrosProjecaoQSA || vista.escalaProjecaoQSA ||
        vista.bytesRegistrosProjecaoQSA || vista.bytesEscalaProjecaoQSA))
        throw std::invalid_argument("vista da projeção QSA parcial sem modo explícito");
    if (vista.controleProjecaoQSA && (!vista.controleNorma || &vista.controleProjecaoQSA->norma != vista.controleNorma))
        throw std::invalid_argument("controle da projeção QSA sem prefixo norma correspondente");
    if (!vista.controleNorma && (vista.registrosNorma || vista.pesoNorma ||
        vista.bytesRegistrosNorma || vista.bytesPesoNorma))
        throw std::invalid_argument("vista da norma parcial sem modo explícito");
    if (vista.controleNorma && (!vista.controle || &vista.controleNorma->HC != vista.controle))
        throw std::invalid_argument("controle da norma não contém o prefixo HC contratado");
    if (!vista.controle) {
        const auto& id = vista.identidade;
        if (vista.registros || vista.bytesRegistros || vista.bytesControle || vista.capacidade ||
            id.chamada || id.requisicao || id.posicao || id.contextoAnterior || id.contextoUltimo || id.tokens || id.camada)
            throw std::invalid_argument("vista HC parcial sem controle explícito");
        return;
    }
    exigir_ponteiro(vista.controle,256); exigir_ponteiro(vista.registros,256);
    if (!diagnostico || diagnostico != &vista.controle->rotas || !tokens || tokens > vista.capacidade ||
        vista.capacidade > TOKENS_MAXIMOS_HC_MOE || !vista.identidade.chamada ||
        vista.identidade.tokens != tokens || vista.identidade.camada != CAMADA_HC_MOE ||
        vista.identidade.posicao < 0 || vista.identidade.posicao > 32768 - int64_t(tokens) ||
        vista.bytesRegistros < size_t(vista.capacidade) * sizeof(RegistroHCMOE) ||
        vista.bytesControle < sizeof(ControleDiagnosticoHCMOE))
        throw std::invalid_argument("vista HC sem capacidade ou identidade da chamada");
    if (vista.controleNorma) {
        exigir_ponteiro(vista.registrosNorma,256); exigir_ponteiro(vista.pesoNorma,256);
        if (vista.bytesRegistrosNorma < size_t(vista.capacidade) * sizeof(RegistroNormaHCMOE) ||
            vista.bytesPesoNorma < sizeof(RegistroPesoNormaHCMOE) ||
            vista.bytesControle < sizeof(ControleDiagnosticoNormaHCMOE))
            throw std::invalid_argument("vista da norma sem capacidade integral contratada");
    }
    if (vista.controleProjecaoQSA) {
        exigir_ponteiro(vista.registrosProjecaoQSA,256); exigir_ponteiro(vista.escalaProjecaoQSA,256);
        if (vista.bytesRegistrosProjecaoQSA < size_t(vista.capacidade) * sizeof(RegistroProjecaoQSAHCMOE) ||
            vista.bytesEscalaProjecaoQSA < sizeof(RegistroEscalaProjecaoQSAHCMOE) ||
            vista.bytesControle < sizeof(ControleDiagnosticoProjecaoQSAHCMOE))
            throw std::invalid_argument("vista da projeção QSA sem capacidade integral contratada");
    }
    if (vista.controlePublicacaoLocalQSA) {
        exigir_ponteiro(vista.registrosPublicacaoLocalQSA,256);
        if (vista.bytesRegistrosPublicacaoLocalQSA < size_t(vista.capacidade) * CABECAS_PROJECAO_QSA_MOE * sizeof(RegistroPublicacaoLocalQSAHCMOE) ||
            vista.bytesControle < sizeof(ControleDiagnosticoPublicacaoLocalQSAHCMOE))
            throw std::invalid_argument("vista da publicação local QSA sem capacidade integral contratada");
    }
    if (vista.controleFontesCombinarQSA) {
        exigir_ponteiro(vista.registrosFontesCombinarQSA,256);
        if (vista.bytesRegistrosFontesCombinarQSA < size_t(vista.capacidade) * CABECAS_PROJECAO_QSA_MOE * sizeof(RegistroFontesCombinarQSAHCMOE) ||
            vista.bytesControle < sizeof(ControleDiagnosticoFontesCombinarQSAHCMOE))
            throw std::invalid_argument("vista das fontes da combinação QSA sem capacidade integral");
    }
    struct Faixa { const void* ponteiro; size_t bytes; };
    const Faixa faixas[]{{vista.registros,vista.bytesRegistros}, {vista.controle,vista.bytesControle},
        {vista.registrosNorma,vista.bytesRegistrosNorma}, {vista.pesoNorma,vista.bytesPesoNorma},
        {vista.registrosProjecaoQSA,vista.bytesRegistrosProjecaoQSA}, {vista.escalaProjecaoQSA,vista.bytesEscalaProjecaoQSA},
        {vista.registrosPublicacaoLocalQSA,vista.bytesRegistrosPublicacaoLocalQSA},
        {vista.registrosFontesCombinarQSA,vista.bytesRegistrosFontesCombinarQSA},
        {vista.registrosProjecaoEntradaQSA,vista.bytesProjecaoEntradaQSA},
        {vista.registrosEntradaParcialQSA,vista.bytesEntradaParcialQSA},
        {vista.registrosSaidaParcialQSA,vista.bytesSaidaParcialQSA}};
    const uint32_t quantidade = vista.controleProdutoresQSA ? 11u : vista.controleFontesCombinarQSA ? 8u : vista.controlePublicacaoLocalQSA ? 7u : vista.controleProjecaoQSA ? 6u : vista.controleNorma ? 4u : 2u;
    for (uint32_t indice = 0; indice < quantidade; ++indice) {
        const uintptr_t inicio = reinterpret_cast<uintptr_t>(faixas[indice].ponteiro);
        if (faixas[indice].bytes > UINTPTR_MAX - inicio)
            throw std::invalid_argument("reserva diagnóstica HC/norma excede endereço representável");
        for (uint32_t anterior = 0; anterior < indice; ++anterior) {
            const uintptr_t outro = reinterpret_cast<uintptr_t>(faixas[anterior].ponteiro);
            if (inicio < outro + faixas[anterior].bytes && outro < inicio + faixas[indice].bytes)
                throw std::invalid_argument("reservas diagnósticas HC/norma sobrepostas");
        }
    }
}

/** Recusa sobreposição da reserva HC com um banco vivo do produto.
 * @param vista reserva previamente admitida, ou vista vazia no modo anterior
 * @param ponteiro banco externo ou da arena por fases
 * @param bytes capacidade efetiva que deve permanecer independente
 * @return void
 * @throws std::invalid_argument banco vazio, overflow ou sobreposição
 * @llmdoc Confere os intervalos completos reservados, não só os tokens ativos.
 * Não impõe novas exigências nem toca memória quando os modos HC/norma estão desligados.
 */
inline void conferir_disjuncao_HC(const VistaHCMOE& vista, const void* ponteiro, size_t bytes) {
    if (!vista.controle) return;
    const uintptr_t inicio = reinterpret_cast<uintptr_t>(ponteiro);
    if (!inicio || !bytes || bytes > UINTPTR_MAX - inicio)
        throw std::invalid_argument("intervalo do produto inválido para bracket HC");
    struct Faixa { const void* ponteiro; size_t bytes; };
    const Faixa faixas[]{{vista.registros,vista.bytesRegistros}, {vista.controle,vista.bytesControle},
        {vista.registrosNorma,vista.bytesRegistrosNorma}, {vista.pesoNorma,vista.bytesPesoNorma},
        {vista.registrosProjecaoQSA,vista.bytesRegistrosProjecaoQSA}, {vista.escalaProjecaoQSA,vista.bytesEscalaProjecaoQSA},
        {vista.registrosPublicacaoLocalQSA,vista.bytesRegistrosPublicacaoLocalQSA},
        {vista.registrosFontesCombinarQSA,vista.bytesRegistrosFontesCombinarQSA},
        {vista.registrosProjecaoEntradaQSA,vista.bytesProjecaoEntradaQSA},
        {vista.registrosEntradaParcialQSA,vista.bytesEntradaParcialQSA},
        {vista.registrosSaidaParcialQSA,vista.bytesSaidaParcialQSA}};
    const uint32_t quantidade = vista.controleProdutoresQSA ? 11u : vista.controleFontesCombinarQSA ? 8u : vista.controlePublicacaoLocalQSA ? 7u : vista.controleProjecaoQSA ? 6u : vista.controleNorma ? 4u : 2u;
    for (uint32_t indice = 0; indice < quantidade; ++indice) {
        const uintptr_t outro = reinterpret_cast<uintptr_t>(faixas[indice].ponteiro);
        if (inicio < outro + faixas[indice].bytes && outro < inicio + bytes)
            throw std::invalid_argument("reserva HC/norma sobrepõe banco do produto");
    }
}

/** Admite capacidades físicas e reservas507 antes do primeiro lançamento.
 * @param vista reservas independentes e vínculos reais do manifesto
 * @param capacidades bytes efetivos dos bancos da arena/cursor
 * @return void
 * @throws std::invalid_argument capacidade, alinhamento ou extensão inválidos
 * @llmdoc Não lê device nem presume páginas válidas; checks indiretos ficam na
 * GPU. A ausência do modo exige capacidades vazias, sem mudar contratos antigos. */
inline void conferir_capacidades_produtores_QSA(const VistaHCMOE& vista, const CapacidadesArenaProdutoresQSA& capacidades) {
    const uint64_t valores[]{capacidades.entrada,capacidades.escala,capacidades.projecao,capacidades.Q,
        capacidades.IDs,capacidades.contagens,capacidades.parciaisO,capacidades.parciaisML};
    if (!vista.controleProdutoresQSA) {
        for (auto bytes : valores) if (bytes) throw std::invalid_argument("capacidades507 sem modo explícito");
        return;
    }
    conferir_vista_HC(vista,&vista.controle->rotas,vista.identidade.tokens);
    const uint64_t minimos[]{2048ull*dimensoes_modelo::OCULTO*2,uint64_t(dimensoes_modelo::ATENCAO_LINHAS_ENTRADA)*4,
        2048ull*dimensoes_modelo::ATENCAO_LINHAS_ENTRADA*4,2048ull*dimensoes_modelo::ATENCAO_DIM*2,
        64ull*2051*4,64ull*4,
        64ull*dimensoes_modelo::ATENCAO_CABECAS_KV*9*dimensoes_modelo::ATENCAO_Q_POR_KV*dimensoes_modelo::ATENCAO_DIM_CABECA*4,
        64ull*dimensoes_modelo::ATENCAO_CABECAS_KV*9*dimensoes_modelo::ATENCAO_Q_POR_KV*2*4};
    for (uint32_t indice=0;indice<8;++indice)
        if (valores[indice]<minimos[indice] || valores[indice]>SIZE_MAX)
            throw std::invalid_argument("capacidade507 da arena insuficiente ou não representável");
    const auto& fisicas = vista.capacidadesFisicasQSA;
    exigir_ponteiro(fisicas.cacheK,16); exigir_ponteiro(fisicas.cacheV,16); exigir_ponteiro(fisicas.tabela,4);
    const void* ponteiros[]{fisicas.cacheK,fisicas.cacheV,fisicas.tabela};
    const uint64_t bytes[]{fisicas.bytesCacheK,fisicas.bytesCacheV,fisicas.bytesTabela};
    if (bytes[0]%2 || bytes[1]%2 || bytes[2]%4 || bytes[0]<1024 || bytes[1]<1024 || bytes[2]<4)
        throw std::invalid_argument("capacidades físicas507 sem tipos/extensões reais");
    for (uint32_t indice=0;indice<3;++indice) {
        const auto inicio=reinterpret_cast<uintptr_t>(ponteiros[indice]);
        if (bytes[indice]>SIZE_MAX || bytes[indice]>UINTPTR_MAX-inicio)
            throw std::invalid_argument("intervalo físico507 excede endereço representável");
        conferir_disjuncao_HC(vista,ponteiros[indice],size_t(bytes[indice]));
        for (uint32_t anterior=0;anterior<indice;++anterior) {
            const auto outro=reinterpret_cast<uintptr_t>(ponteiros[anterior]);
            if (inicio<outro+bytes[anterior] && outro<inicio+bytes[indice])
                throw std::invalid_argument("fontes físicas507 sobrepostas");
        }
    }
}

/**
 * Inicializa o latch antes de uma sequência inteira de camadas.
 * @param a controle com palavra de erro alocada
 * @param fluxo stream único da sequência
 * @return void
 * @throws std::invalid_argument se o ponteiro do latch não estiver alinhado
 * @throws std::runtime_error em falha HIP
 * @llmdoc Chamar uma vez antes da primeira camada, nunca entre camadas sem
 *   concluir a sequência anterior; falhas permanecem visíveis até concluir.
 *   Diagnóstico opt-in amplia somente esta mesma zeragem ao controle próprio;
 *   não usa padding do banco legado e não acrescenta chamada HIP ou cerca.
 */
inline void iniciar(Agrupamento a, hipStream_t fluxo) {
    exigir_ponteiro(a.erro,4);
    if (a.diagnostico && a.erro != &a.diagnostico->erro)
        throw std::invalid_argument("controle diagnóstico MoE não contém o latch selecionado");
    conferir_vista_HC(a.fronteiraHC, a.diagnostico, a.fronteiraHC.identidade.tokens);
    const size_t bytesControle = a.fronteiraHC.publicacaoHCAtencao ? BYTES_CONTROLE_PUBLICACAO_HC_ATENCAO :
        a.fronteiraHC.controleHCAtencao ? sizeof(ControleDiagnosticoHCAtencao) :
        a.fronteiraHC.controleProdutoresQSA ? sizeof(ControleDiagnosticoProdutoresQSA) : a.fronteiraHC.controleFontesCombinarQSA ? sizeof(ControleDiagnosticoFontesCombinarQSAHCMOE) :
        a.fronteiraHC.controlePublicacaoLocalQSA ? sizeof(ControleDiagnosticoPublicacaoLocalQSAHCMOE) :
        a.fronteiraHC.controleProjecaoQSA ? sizeof(ControleDiagnosticoProjecaoQSAHCMOE) :
        a.fronteiraHC.controleNorma ? sizeof(ControleDiagnosticoNormaHCMOE) :
        a.fronteiraHC.controle ? sizeof(ControleDiagnosticoHCMOE) :
        a.diagnostico ? sizeof(ControleDiagnosticoMOE) : sizeof(uint32_t);
    exigir_HIP(hipMemsetAsync(a.erro,0,bytesControle,fluxo));
}

/**
 * Admite a vista diagnóstica do roteador sem ler conteúdo do device.
 * @param e entradas da CSR, posteriores à projeção e à cauda no mesmo stream
 * @param a agrupamento com identidade e capacidades transmitidas pelo executor
 * @return void
 * @throws std::invalid_argument vista parcial, curta, identidade divergente ou alias
 * @llmdoc A vista permanece viva até contar_rotas terminar. Logits não são
 *   modificados pela cauda; CSR e aritmética só reutilizam seus bancos depois.
 *   Ausência é aceita somente sem diagnóstico; não se inventa capacidade.
 */
inline void conferir_fronteira_roteador(const Entrada& e, const Agrupamento& a) {
    const auto& vista = a.fronteiraRoteador;
    conferir_vista_HC(a.fronteiraHC, a.diagnostico, e.tokens);
    if (!a.diagnostico) {
        if (vista.entrada || vista.trabalho || vista.bytesEntrada || vista.bytesTrabalho || vista.tokens || vista.camada)
            throw std::invalid_argument("vista do roteador exige diagnóstico MoE explícito");
        return;
    }
    const auto o = orcar(e.tokens);
    exigir_ponteiro(vista.entrada,16); exigir_ponteiro(vista.trabalho,16);
    if (vista.entrada != e.x || vista.tokens != e.tokens || vista.camada != a.camadaDiagnostico ||
        vista.camada >= dimensoes_modelo::CAMADAS || vista.bytesEntrada < o.x || vista.bytesTrabalho < o.trabalho_roteador ||
        a.erro != &a.diagnostico->erro)
        throw std::invalid_argument("vista do roteador sem capacidade ou identidade correspondente à CSR");
    const uintptr_t inicio = reinterpret_cast<uintptr_t>(vista.trabalho);
    if (vista.bytesTrabalho > UINTPTR_MAX - inicio ||
        vista.bytesEntrada > UINTPTR_MAX - reinterpret_cast<uintptr_t>(vista.entrada))
        throw std::invalid_argument("intervalo da vista do roteador excede endereço representável");
    struct Faixa { const void* ponteiro; size_t bytes; };
    const Faixa faixas[]{
        {e.x,o.x}, {e.indices,o.indices}, {e.pesos,o.pesos}, {e.compartilhado,o.compartilhado},
        {a.contagens,o.contagens}, {a.prefixos,o.prefixos}, {a.totais,o.totais}, {a.deslocamentos,o.deslocamentos}, {a.tokens,o.tokens}, {a.coeficientes,o.coeficientes},
        {a.linhas,o.linhas}, {a.faixas,o.faixas}, {a.numero_faixas,o.numero_faixas},
        {a.diagnostico,a.fronteiraHC.publicacaoHCAtencao ? BYTES_CONTROLE_PUBLICACAO_HC_ATENCAO :
        a.fronteiraHC.controleHCAtencao ? sizeof(ControleDiagnosticoHCAtencao) : a.fronteiraHC.controleProdutoresQSA ? sizeof(ControleDiagnosticoProdutoresQSA) : a.fronteiraHC.controleFontesCombinarQSA ? sizeof(ControleDiagnosticoFontesCombinarQSAHCMOE) :
        a.fronteiraHC.controlePublicacaoLocalQSA ? sizeof(ControleDiagnosticoPublicacaoLocalQSAHCMOE) :
        a.fronteiraHC.controleProjecaoQSA ? sizeof(ControleDiagnosticoProjecaoQSAHCMOE) :
        a.fronteiraHC.controleNorma ? sizeof(ControleDiagnosticoNormaHCMOE) :
        a.fronteiraHC.controle ? sizeof(ControleDiagnosticoHCMOE) : sizeof(ControleDiagnosticoMOE)}};
    const uintptr_t fim = inicio + o.trabalho_roteador;
    conferir_disjuncao_HC(a.fronteiraHC, vista.trabalho, vista.bytesTrabalho);
    for (const auto& faixa : faixas) {
        if (faixa.ponteiro != a.diagnostico) conferir_disjuncao_HC(a.fronteiraHC, faixa.ponteiro, faixa.bytes);
        const uintptr_t outro = reinterpret_cast<uintptr_t>(faixa.ponteiro);
        if (!outro || faixa.bytes > UINTPTR_MAX - outro || (inicio < outro + faixa.bytes && outro < fim))
            throw std::invalid_argument("logits diagnósticos sobrepõem entrada, controle ou escrita CSR");
    }
}

/**
 * Confere entradas e áreas do agrupamento CSR.
 * @param e entradas de top-k
 * @param a buffers do agrupamento dimensionados por orcar
 * @return Dimensoes dimensões do bloco
 * @throws std::invalid_argument em ponteiro ou capacidade de faixas fora do contrato
 * @llmdoc Só metadados host; não desreferencia ponteiros device.
 */
inline Dimensoes exigir_agrupamento(const Entrada& e, const Agrupamento& a) {
    const Dimensoes d = dimensionar(e.tokens);
    if(a.capacidade_faixas < d.capacidade_faixas)
        throw std::invalid_argument("MoE grande: grade ou capacidade de faixas invalida");
    exigir_ponteiro(e.x,16); exigir_ponteiro(e.indices,4); exigir_ponteiro(e.pesos,4); exigir_ponteiro(e.compartilhado,4);
    exigir_ponteiro(a.contagens,4); exigir_ponteiro(a.prefixos,4); exigir_ponteiro(a.totais,4);
    exigir_ponteiro(a.deslocamentos,4); exigir_ponteiro(a.tokens,4); exigir_ponteiro(a.coeficientes,4);
    exigir_ponteiro(a.linhas,4); exigir_ponteiro(a.faixas,4); exigir_ponteiro(a.numero_faixas,4); exigir_ponteiro(a.erro,4);
    conferir_fronteira_roteador(e,a);
    return d;
}

/**
 * Confere bancos, saídas aritméticas e grade.
 * @param b bancos da camada
 * @param s saídas dimensionadas por orcar
 * @param blocos CTAs da grade aritmética
 * @return void
 * @throws std::invalid_argument em ponteiro ou grade fora do contrato
 * @llmdoc Cobre porta/expansão, redução e combinação.
 */
inline void exigir_aritmetica(const Bancos& b, const Saidas& s, uint32_t blocos) {
    if(blocos == 0) throw std::invalid_argument("MoE grande: grade ou capacidade de faixas invalida");
    const uint32_t alin_esc = b.escala_delta_e8m0 ? 16u : 1u;
    exigir_ponteiro(b.porta,16); exigir_ponteiro(b.escala_porta,alin_esc); exigir_ponteiro(b.expansao,16);
    exigir_ponteiro(b.escala_expansao,alin_esc); exigir_ponteiro(b.reducao,16); exigir_ponteiro(b.escala_reducao,alin_esc);
    exigir_ponteiro(s.intermediario,16);
    exigir_ponteiro(s.parcelas, propriedades_modelo::MOE_M2_F3 ? 16 : 4);
    exigir_ponteiro(s.saida, propriedades_modelo::MOE_M2_F3 ? 16 : 4);
}

/**
 * Confere o acumulador da redução escolhido pelo lançador (candidata K12b).
 * @param e entradas do bloco (quantidade de tokens)
 * @param a CSR lida pela redução
 * @param s saídas; acumulador tem de ser parcelas ou saida
 * @return void
 * @throws std::invalid_argument acumulador nulo, desalinhado, fora das duas áreas admitidas ou, na saída, sobreposto
 *   a uma área que a redução lê ou grava
 * @llmdoc Com o acumulador na saída, a redução grava a saída enquanto lê o intermediário, a CSR e o controle nas
 *   parcelas; a cópia substituída só gravava a saída depois da redução. Por isso a saída F32 [M][OCULTO] tem de ser
 *   disjunta de cada uma dessas áreas, nos tamanhos de orcar(M) (a lista de faixas pela capacidade da CSR). O
 *   acumulador nas parcelas é o de hoje e não pede conferência nova.
 */
inline void exigir_acumulador_reducao(const Entrada& e, const Agrupamento& a, const Saidas& s) {
    exigir_ponteiro(s.acumulador, 4);
    if(s.acumulador == s.parcelas) return;
    if(s.acumulador != s.saida)
        throw std::invalid_argument("MoE grande: acumulador da redução fora das parcelas e da saída");
    const Orcamento o = orcar(e.tokens);
    const uintptr_t inicio = reinterpret_cast<uintptr_t>(s.saida), fim = inicio + o.saida;
    const struct { const void* ponteiro; size_t bytes; } lidas[] = {
        {s.intermediario, o.intermediario}, {s.parcelas, o.parcelas}, {a.deslocamentos, o.deslocamentos},
        {a.tokens, o.tokens}, {a.coeficientes, o.coeficientes}, {a.linhas, o.linhas},
        {a.faixas, size_t(a.capacidade_faixas) * sizeof(FaixaEspecialista)}, {a.numero_faixas, o.numero_faixas},
        {a.erro, o.erro}};
    for(const auto& area : lidas) {
        const uintptr_t outro = reinterpret_cast<uintptr_t>(area.ponteiro);
        if(inicio < outro + area.bytes && outro < fim)
            throw std::invalid_argument("MoE grande: acumulador na saída sobrepõe uma área da redução");
    }
}

/**
 * Enfileira somente a CSR: contagem, prefixos, faixas e dispersão.
 * @param e entradas de top-k completas ou enfileiradas antes no mesmo stream
 * @param a buffers disjuntos dimensionados por orcar
 * @param fluxo stream único do executor
 * @return void
 * @throws std::invalid_argument em ponteiro/capacidade fora do contrato
 * @throws std::runtime_error em falha HIP de lançamento
 * @llmdoc Produtor da CSR consumida pela aritmética GPU ou pelo owner NPU E3.
 *   Candidata 1131: lança contar_rotas_sem_diagnostico quando Agrupamento::diagnostico é nulo
 *   (contar_rotas com diagnóstico presente) e prefixa ladrilhos e emite as faixas no lançamento único
 *   prefixar_grupos_preparar_faixas (3 kernels na CSR).
 *   Mesmos valores inteiros em todas as áreas da CSR e no latch.
 */
inline void enfileirar_agrupamento(Entrada e, Agrupamento a, hipStream_t fluxo) {
    const Dimensoes d = exigir_agrupamento(e,a);
    if (a.diagnostico) hipLaunchKernelGGL(contar_rotas,dim3(d.grupos),dim3(TAMANHO_BLOCO),0,fluxo,e,a);
    else hipLaunchKernelGGL(contar_rotas_sem_diagnostico,dim3(d.grupos),dim3(TAMANHO_BLOCO),0,fluxo,e,a);
    exigir_HIP(hipGetLastError());
    hipLaunchKernelGGL(prefixar_grupos_preparar_faixas,dim3(1),dim3(TAMANHO_BLOCO_FAIXAS),0,fluxo,e,a); exigir_HIP(hipGetLastError());
    hipLaunchKernelGGL(dispersar_rotas,dim3(d.grupos),dim3(TAMANHO_BLOCO),0,fluxo,e,a); exigir_HIP(hipGetLastError());
}

/**
 * Enfileira a CSR com as faixas calculadas por segmento de tokens (MoE de N linhas do executor M8B).
 * @param e entradas de top-k completas ou enfileiradas antes no mesmo stream
 * @param a buffers disjuntos, com faixas de capacidade capacidade_faixas_segmentos(e.tokens, tokensSegmento)
 * @param fluxo stream único do executor
 * @param tokensSegmento tokens de cada segmento (2048 no executor M8B), múltiplo de TOKENS_POR_GRUPO
 * @return void
 * @throws std::invalid_argument segmento fora do contrato, capacidade de faixas menor que capacidade_faixas_segmentos
 *   ou ponteiro fora do contrato
 * @throws std::runtime_error em falha HIP de lançamento
 * @llmdoc Mesma sequência de enfileirar_agrupamento (contagem, prefixos+faixas, dispersão), com
 *   prefixar_grupos_preparar_faixas_segmentos no lugar de prefixar_grupos_preparar_faixas. Contagem e dispersão são
 *   os kernels de produção, sem mudança.
 */
inline void enfileirar_agrupamento_segmentos(Entrada e, Agrupamento a, hipStream_t fluxo, uint32_t tokensSegmento) {
    const Dimensoes d = exigir_agrupamento(e,a);
    if(a.capacidade_faixas < capacidade_faixas_segmentos(e.tokens, tokensSegmento))
        throw std::invalid_argument("MoE grande: capacidade de faixas menor que a da CSR por segmentos");
    if (a.diagnostico) hipLaunchKernelGGL(contar_rotas,dim3(d.grupos),dim3(TAMANHO_BLOCO),0,fluxo,e,a);
    else hipLaunchKernelGGL(contar_rotas_sem_diagnostico,dim3(d.grupos),dim3(TAMANHO_BLOCO),0,fluxo,e,a);
    exigir_HIP(hipGetLastError());
    hipLaunchKernelGGL(prefixar_grupos_preparar_faixas_segmentos,dim3(1),dim3(TAMANHO_BLOCO_FAIXAS),0,fluxo,e,a,
        tokensSegmento / TOKENS_POR_GRUPO);
    exigir_HIP(hipGetLastError());
    hipLaunchKernelGGL(dispersar_rotas,dim3(d.grupos),dim3(TAMANHO_BLOCO),0,fluxo,e,a); exigir_HIP(hipGetLastError());
}

/** CUs por WGP do gfx1151 em modo WGP (o runtime HIP relata os WGPs como multiprocessadores). */
constexpr uint32_t CUS_POR_WGP = 2;
/** WGPs do produto: 40 CUs da tabela do alvo. */
constexpr uint32_t WGPS = MK_ALVO_CUS_PRODUTO / CUS_POR_WGP;
/** SIMD32 por WGP (dois por CU). */
constexpr uint32_t SIMDS_POR_WGP = 4;
/** Teto de ondas residentes por SIMD no RDNA3.5. */
constexpr uint32_t ONDAS_MAXIMAS_POR_SIMD = 16;
/** VGPRs por lane no arquivo de um SIMD em wave32 (tabela do alvo). */
constexpr uint32_t VGPRS_POR_SIMD = 1536;
/** Grânulo de alocação de VGPR em wave32 (tabela do alvo). */
constexpr uint32_t GRANULO_VGPR = 24;
/** VGPRs arquiteturais máximos por onda. */
constexpr uint32_t VGPRS_MAXIMOS_POR_ONDA = 256;
/** LDS de um WGP em modo WGP: 64 KiB por CU. */
constexpr uint32_t BYTES_LDS_POR_WGP = CUS_POR_WGP * 64 * 1024;
static_assert(MK_ALVO_CUS_PRODUTO % CUS_POR_WGP == 0, "CUs do produto em WGPs inteiros");
static_assert(TAMANHO_BLOCO % 32 == 0 && TAMANHO_BLOCO_REDUCAO % 32 == 0 && TAMANHO_BLOCO_PORTA % 32 == 0 &&
    TAMANHO_BLOCO_PORTA / 32 <= SIMDS_POR_WGP * ONDAS_MAXIMAS_POR_SIMD &&
    TAMANHO_BLOCO_REDUCAO / 32 <= SIMDS_POR_WGP * ONDAS_MAXIMAS_POR_SIMD, "CTA de ondas wave32 inteiras");

/**
 * CTAs de um kernel que cabem ao mesmo tempo num WGP.
 * @param VGPRs VGPRs por lane do código objeto carregado
 * @param bytesLDS LDS estática por CTA do código objeto carregado
 * @param ondasPorCTA ondas wave32 da CTA do lançamento
 * @return mínimo entre o limite de VGPR e o de LDS, não nulo
 * @throws std::runtime_error se os recursos estiverem fora do alvo ou nenhuma CTA couber
 * @llmdoc Dedução pelas regras do alvo, sem medição: VGPRs arredondados ao
 *   grânulo dão as ondas por SIMD (teto 16); as ondas dos quatro SIMDs do WGP
 *   divididas pelas ondas da CTA dão o limite por VGPR; a LDS do WGP dividida
 *   pela LDS da CTA dá o limite por LDS. Supõe as ondas de cada CTA repartidas
 *   pelos SIMDs do WGP.
 */
inline uint32_t blocos_residentes_por_WGP(uint32_t VGPRs, uint32_t bytesLDS, uint32_t ondasPorCTA) {
    if(VGPRs == 0 || VGPRs > VGPRS_MAXIMOS_POR_ONDA || bytesLDS > BYTES_LDS_POR_WGP || ondasPorCTA == 0)
        throw std::runtime_error("MoE grande: recursos do kernel fora do alvo gfx1151");
    const uint32_t alocados = (VGPRs + GRANULO_VGPR - 1) / GRANULO_VGPR * GRANULO_VGPR;
    const uint32_t ondasPorSIMD = std::min(ONDAS_MAXIMAS_POR_SIMD, VGPRS_POR_SIMD / alocados);
    const uint32_t porVGPR = SIMDS_POR_WGP * ondasPorSIMD / ondasPorCTA;
    const uint32_t porLDS = bytesLDS ? BYTES_LDS_POR_WGP / bytesLDS : porVGPR;
    const uint32_t blocos = std::min(porVGPR, porLDS);
    if(blocos == 0) throw std::runtime_error("MoE grande: nenhuma CTA residente por WGP");
    return blocos;
}

/**
 * Grade residente de um kernel, a partir dos atributos do código objeto carregado.
 * @param kernel ponteiro do kernel HIP
 * @param threads threads da CTA com que o kernel é lançado
 * @return WGPS vezes as CTAs residentes por WGP
 * @throws std::runtime_error em falha HIP ou recursos fora do alvo
 * @llmdoc hipFuncGetAttributes só lê os metadados do código objeto (VGPRs e LDS
 *   estática); não lança, não sincroniza e não consulta ocupação do runtime.
 */
template <typename Kernel>
inline uint32_t grade_residente(Kernel kernel, uint32_t threads) {
    hipFuncAttributes atributos{};
    exigir_HIP(hipFuncGetAttributes(&atributos, reinterpret_cast<const void*>(kernel)));
    if(atributos.numRegs <= 0 || atributos.maxThreadsPerBlock < int(threads))
        throw std::runtime_error("MoE grande: atributos do kernel fora do contrato");
    return WGPS * blocos_residentes_por_WGP(uint32_t(atributos.numRegs), uint32_t(atributos.sharedSizeBytes),
        threads / 32);
}

/**
 * Grades próprias da porta/expansão e da redução.
 * @llmdoc Cada kernel recebe exatamente as CTAs que cabem residentes ao mesmo
 *   tempo: nenhuma CTA espera outra terminar para começar, e cada uma anda com
 *   passo gridDim.x na sua lista de itens.
 */
struct GradeAritmetica {
    uint32_t portaExpansao;
    uint32_t reducao;
};

/**
 * Grades da aritmética, calculadas uma vez por processo.
 * @return grade residente de cada kernel
 * @throws std::runtime_error em falha HIP ou recursos fora do alvo
 * @llmdoc Inicialização estática local: os atributos são lidos na primeira
 *   chamada e reaproveitados; falha na leitura relança e tenta de novo na chamada
 *   seguinte. O código objeto já foi carregado pela reserva do prefill grande.
 *   A porta tem CTA de TAMANHO_BLOCO_PORTA threads; a redução, de TAMANHO_BLOCO_REDUCAO.
 */
inline GradeAritmetica obter_grade_aritmetica() {
    static const GradeAritmetica grade{grade_residente(calcular_porta_expansao,TAMANHO_BLOCO_PORTA),
                                       grade_residente(calcular_reducao,TAMANHO_BLOCO_REDUCAO)};
    return grade;
}

/**
 * Grades da aritmética Delta-E8M0 lossless, calculadas uma vez por processo.
 * @return grade residente de cada kernel Delta-E8M0
 * @throws std::runtime_error em falha HIP ou recursos fora do alvo
 * @llmdoc Usa os atributos de código objeto de `calcular_porta_expansao_delta_e8m0` e `calcular_reducao_delta_e8m0`.
 */
inline GradeAritmetica obter_grade_aritmetica_delta_e8m0() {
    static const GradeAritmetica grade{grade_residente(calcular_porta_expansao_delta_e8m0,TAMANHO_BLOCO_PORTA),
                                       grade_residente(calcular_reducao_delta_e8m0,TAMANHO_BLOCO_REDUCAO)};
    return grade;
}

/**
 * Enfileira porta/expansão e redução GPU sobre a CSR já enfileirada.
 * @param e entradas do bloco
 * @param a CSR produzida por enfileirar_agrupamento
 * @param b bancos imutáveis da camada
 * @param s saídas intermediario/parcelas
 * @param fluxo stream único do executor
 * @param observacao vista HOST não possuidora, vazia no caminho padrão
 * @param reducaoVOPD usa a escala pareada na redução WMMA do recorte produtivo
 * @param ordemZeroDireta omite a consulta ao contador da primeira parcela na redução VOPD
 * @return void
 * @throws std::invalid_argument em ponteiro fora do contrato
 * @throws std::runtime_error em falha HIP de lançamento ou de leitura dos atributos
 * @llmdoc Etapa substituída pelo owner E3 quando a receita cede o MoE à NPU.
 *   O observador apenas delimita os mesmos dois lançamentos, sem cerca adicional.
 *   A redução VOPD mantém a grade da redução original, como no ensaio que a qualificou.
 *   Porta e redução calculam K completo numa CTA por item, sem mudar a ordem das somas.
 *   Confere antes de lançar o acumulador que o lançador escolheu (exigir_acumulador_reducao, candidata K12b).
 */
inline void enfileirar_aritmetica(Entrada e, Agrupamento a, Bancos b, Saidas s, hipStream_t fluxo,
    megakernel::prefill_grande::ObservacaoSubetapasPrefill observacao = {}, bool reducaoVOPD = false,
    [[maybe_unused]] bool ordemZeroDireta = false) {
    const GradeAritmetica grade = b.escala_delta_e8m0 ? obter_grade_aritmetica_delta_e8m0() : obter_grade_aritmetica();
    exigir_aritmetica(b,s,std::min(grade.portaExpansao,grade.reducao));
    exigir_acumulador_reducao(e,a,s);
    if (!a.bilhete_porta) {
        uint32_t* const bilhete_porta = reinterpret_cast<uint32_t*>(
            s.parcelas + deslocamento_contadores_acumulador(e.tokens)) + size_t(e.tokens) * BLOCOS_ACUMULADOR + 1u;
        exigir_HIP(hipMemsetAsync(bilhete_porta, 0, sizeof(uint32_t), fluxo));
    }
    if (b.escala_delta_e8m0) {
        hipLaunchKernelGGL(calcular_porta_expansao_delta_e8m0,dim3(grade.portaExpansao),dim3(TAMANHO_BLOCO_PORTA),0,fluxo,e,a,b,s);
    } else {
        hipLaunchKernelGGL(calcular_porta_expansao,dim3(grade.portaExpansao),dim3(TAMANHO_BLOCO_PORTA),0,fluxo,e,a,b,s);
    }
    exigir_HIP(hipGetLastError());
    observacao.marcar("MOE_porta_expansao_concluida");
    if (b.escala_delta_e8m0) {
        if (reducaoVOPD && ordemZeroDireta)
            hipLaunchKernelGGL(calcular_reducao_VOPD_primeira_parcela_delta_e8m0,dim3(grade.reducao),dim3(TAMANHO_BLOCO_REDUCAO),0,fluxo,a,b,s);
        else if (reducaoVOPD)
            hipLaunchKernelGGL(calcular_reducao_VOPD_delta_e8m0,dim3(grade.reducao),dim3(TAMANHO_BLOCO_REDUCAO),0,fluxo,a,b,s);
        else
            hipLaunchKernelGGL(calcular_reducao_delta_e8m0,dim3(grade.reducao),dim3(TAMANHO_BLOCO_REDUCAO),0,fluxo,a,b,s);
    } else {
        if (reducaoVOPD && ordemZeroDireta)
            hipLaunchKernelGGL(calcular_reducao_VOPD_primeira_parcela,dim3(grade.reducao),dim3(TAMANHO_BLOCO_REDUCAO),0,fluxo,a,b,s);
        else if (reducaoVOPD)
            hipLaunchKernelGGL(calcular_reducao_VOPD,dim3(grade.reducao),dim3(TAMANHO_BLOCO_REDUCAO),0,fluxo,a,b,s);
        else
            hipLaunchKernelGGL(calcular_reducao,dim3(grade.reducao),dim3(TAMANHO_BLOCO_REDUCAO),0,fluxo,a,b,s);
    }
    exigir_HIP(hipGetLastError());
    observacao.marcar("MOE_reducao_concluida");
}

/**
 * Enfileira a soma final das onze parcelas por token.
 * @param e entradas do bloco
 * @param a mapa token→linha compacta
 * @param s parcelas já completas e saída
 * @param fluxo stream único do executor
 * @param blocos CTAs da grade
 * @return void
 * @throws std::invalid_argument em ponteiro/grade fora do contrato
 * @throws std::runtime_error em falha HIP de lançamento
 * @llmdoc Comum aos caminhos GPU e NPU E3; ordem de soma inalterada.
 */
inline void enfileirar_combinacao_parcelas(Entrada e, Agrupamento a, Saidas s, hipStream_t fluxo, uint32_t blocos) {
    if(blocos == 0) throw std::invalid_argument("MoE grande: grade ou capacidade de faixas invalida");
    exigir_ponteiro(a.linhas,4); exigir_ponteiro(a.erro,4); exigir_ponteiro(s.parcelas,4); exigir_ponteiro(s.saida,4);
    hipLaunchKernelGGL(combinar_parcelas,dim3(blocos),dim3(TAMANHO_BLOCO),0,fluxo,e,a,s); exigir_HIP(hipGetLastError());
}

/**
 * Enfileira CSR e aritmética do bloco, deixando as onze parcelas por token prontas e sem somá-las.
 * @param e entradas de top-k completas ou enfileiradas antes no mesmo stream
 * @param a buffers disjuntos dimensionados por orcar
 * @param b bancos imutáveis da camada, com escalas admitidas pela F3
 * @param s saídas dimensionadas por orcar
 * @param fluxo stream único do executor
 * @param blocos número não nulo de CTAs da combinação das parcelas (validado aqui mesmo sem lançá-la)
 * @param observacao vista HOST não possuidora das subfronteiras, vazia no default
 * @param reducaoVOPD seleciona somente o kernel de redução, sem mudar CSR ou porta/expansão
 * @param ordemZeroDireta omite a consulta ao contador da primeira parcela na redução VOPD
 * @return void
 * @throws std::invalid_argument em ponteiro/capacidade/grade fora do contrato
 * @throws std::runtime_error em falha HIP de lançamento ou de leitura dos atributos
 * @llmdoc Mesmas validações e mesmos lançamentos de enfileirar, menos a soma das
 *   parcelas: quem chama soma as parcelas no mesmo stream antes de outro operador
 *   reusar a arena do MoE (o prefill grande as soma na combinação HC fundida,
 *   prefill_grande::enfileirar_combinacao_parcelas_normar_HC).
 *   Usa o s.acumulador recebido (candidata K12b): o dono da arena (ligar_MoE e
 *   ligar_MoE_segmentos do prefill grande) o aponta para as parcelas, que a combinação fundida lê; só enfileirar e
 *   enfileirar_segmentos o trocam pela saída na própria cópia de s.
 */
inline void enfileirar_sem_combinacao(Entrada e, Agrupamento a, Bancos b, Saidas s, hipStream_t fluxo,
    uint32_t blocos, megakernel::prefill_grande::ObservacaoSubetapasPrefill observacao = {}, bool reducaoVOPD = false,
    bool ordemZeroDireta = false) {
    (void)exigir_agrupamento(e,a);
    exigir_aritmetica(b,s,blocos);
    (void)(b.escala_delta_e8m0 ? obter_grade_aritmetica_delta_e8m0() : obter_grade_aritmetica());
    a.bilhete_porta = reinterpret_cast<uint32_t*>(
        s.parcelas + deslocamento_contadores_acumulador(e.tokens)) + size_t(e.tokens) * BLOCOS_ACUMULADOR + 1u;
    enfileirar_agrupamento(e,a,fluxo);
    observacao.marcar("MOE_CSR_concluida");
    enfileirar_aritmetica(e,a,b,s,fluxo,observacao,reducaoVOPD,ordemZeroDireta);
}

/**
 * Enfileira CSR e aritmética do bloco com uma grade limitada.
 * @param e entradas de top-k completas ou enfileiradas antes no mesmo stream
 * @param a buffers disjuntos dimensionados por orcar
 * @param b bancos imutáveis da camada, com escalas admitidas pela F3
 * @param s saídas dimensionadas por orcar
 * @param fluxo stream único do executor
 * @param blocos número não nulo de CTAs da combinação das parcelas
 * @param observacao vista HOST não possuidora das subfronteiras, vazia no default
 * @param reducaoVOPD seleciona calcular_reducao_VOPD no lugar de calcular_reducao, sem mudar CSR nem porta/expansão
 * @return void
 * @throws std::invalid_argument em ponteiro/capacidade/grade fora do contrato
 * @throws std::runtime_error em falha HIP de lançamento ou de leitura dos atributos
 * @llmdoc Não aceita sobreposição de buffers. Chamar iniciar antes da primeira
 *   camada e concluir depois da última; este lançamento não limpa falhas anteriores.
 *   Erro de dado impede kernels seguintes de escrever saída. Valida tudo, inclusive
 *   as grades residentes da aritmética, antes do primeiro lançamento: os seis kernels de
 *   enfileirar_sem_combinacao. A soma das parcelas sai da própria redução, que acumula direto em s.saida
 *   (acumulador apontado para a saída nesta cópia local de s, candidata K12b), sem a cópia do acumulador que vinha
 *   depois como sétimo kernel. reducaoVOPD troca o kernel da redução para calcular_reducao_VOPD_primeira_parcela
 *   (omitindo a leitura do contador na ordem 0, já que a ordem 0 sobrescreve s.acumulador = s.saida antes de publicar).
 */
inline void enfileirar(Entrada e, Agrupamento a, Bancos b, Saidas s, hipStream_t fluxo, uint32_t blocos,
    megakernel::prefill_grande::ObservacaoSubetapasPrefill observacao = {}, bool reducaoVOPD = false) {
    s.acumulador = s.saida;
    enfileirar_sem_combinacao(e,a,b,s,fluxo,blocos,observacao,reducaoVOPD,reducaoVOPD);
}

/**
 * Enfileira a CSR por segmentos e a aritmética de produção, sem somar as parcelas (MoE de N linhas do executor M8B).
 * @param e entradas de top-k completas ou enfileiradas antes no mesmo stream
 * @param a buffers disjuntos, com faixas de capacidade capacidade_faixas_segmentos(e.tokens, tokensSegmento)
 * @param b bancos imutáveis da camada
 * @param s saídas dimensionadas por orcar
 * @param fluxo stream único do executor
 * @param blocos número não nulo de CTAs da combinação das parcelas (só validado)
 * @param reducaoVOPD seleciona somente o kernel de redução, como em enfileirar_sem_combinacao
 * @param ordemZeroDireta omite a consulta ao contador da primeira parcela na redução VOPD
 * @param tokensSegmento tokens de cada segmento (2048 no executor M8B)
 * @return void
 * @throws std::invalid_argument em ponteiro/capacidade/grade/segmento fora do contrato
 * @throws std::runtime_error em falha HIP de lançamento ou de leitura dos atributos
 * @llmdoc Igual a enfileirar_sem_combinacao, só com enfileirar_agrupamento_segmentos no lugar de
 *   enfileirar_agrupamento: porta/expansão e redução são os kernels de produção, que só leem da faixa o bit pequeno,
 *   a quantidade, a primeira linha e o especialista. Sem observação de subetapas (o executor M8B não tem perfil).
 */
inline void enfileirar_sem_combinacao_segmentos(Entrada e, Agrupamento a, Bancos b, Saidas s, hipStream_t fluxo,
    uint32_t blocos, bool reducaoVOPD, bool ordemZeroDireta, uint32_t tokensSegmento) {
    (void)exigir_agrupamento(e,a);
    exigir_aritmetica(b,s,blocos);
    (void)(b.escala_delta_e8m0 ? obter_grade_aritmetica_delta_e8m0() : obter_grade_aritmetica());
    a.bilhete_porta = reinterpret_cast<uint32_t*>(
        s.parcelas + deslocamento_contadores_acumulador(e.tokens)) + size_t(e.tokens) * BLOCOS_ACUMULADOR + 1u;
    enfileirar_agrupamento_segmentos(e,a,fluxo,tokensSegmento);
    enfileirar_aritmetica(e,a,b,s,fluxo,{},reducaoVOPD,ordemZeroDireta);
}

/**
 * Enfileira a CSR por segmentos e a aritmética com o acumulador na saída (camada anterior à PLE no M8B).
 * @param e entradas de top-k completas ou enfileiradas antes no mesmo stream
 * @param a buffers disjuntos, com faixas de capacidade capacidade_faixas_segmentos(e.tokens, tokensSegmento)
 * @param b bancos imutáveis da camada
 * @param s saídas dimensionadas por orcar, com a saída F32 [M][OCULTO]
 * @param fluxo stream único do executor
 * @param blocos número não nulo de CTAs da combinação das parcelas (só validado)
 * @param reducaoVOPD seleciona somente o kernel de redução, como em enfileirar
 * @param tokensSegmento tokens de cada segmento (2048 no executor M8B)
 * @return void
 * @throws std::invalid_argument em ponteiro/capacidade/grade/segmento fora do contrato
 * @throws std::runtime_error em falha HIP de lançamento ou de leitura dos atributos
 * @llmdoc Igual a enfileirar (redução no acumulador), só com a CSR por segmentos:
 *   a camada 0 do prefill não funde a combinação e precisa da saída F32 do MoE para a combinação HC simples ou para a
 *   combinação dentro da PLE. Com reducaoVOPD ativo, omite a consulta ao contador na ordem 0 e acumula direto em
 *   s.saida (candidata K12b + Onda 9B P9.4).
 */
inline void enfileirar_segmentos(Entrada e, Agrupamento a, Bancos b, Saidas s, hipStream_t fluxo, uint32_t blocos,
    bool reducaoVOPD, uint32_t tokensSegmento) {
    s.acumulador = s.saida;
    enfileirar_sem_combinacao_segmentos(e,a,b,s,fluxo,blocos,reducaoVOPD,reducaoVOPD,tokensSegmento);
}

/** Recibo opcional da conclusão real, separado da validação do latch.
 * @llmdoc API nula significa não chamada, não hipSuccess medido. A conclusão
 *   só fica verdadeira depois da cerca do mesmo fluxo retornar hipSuccess;
 *   erroDados permanece erro semântico e nunca converte falha em sucesso. */
struct ReciboConclusaoMOE {
    const char* API = nullptr;
    hipError_t retornoHIP = hipSuccess;
    hipStream_t fluxo = nullptr;
    bool cercaConcluida = false;
    uint32_t erroDados = 0;
    bool diagnosticoSolicitado = false;
    bool diagnosticoConferido = false;  ///< metadados dos dois testemunhos lidos após cerca HIP bem-sucedida
    uint32_t bitsTestemunhosIncompletos = 0;  ///< classes ausentes ou inconsistentes, não novos bits do latch
    ControleDiagnosticoMOE diagnostico{};
    bool HCSolicitado = false;
    uint32_t bitsHCIncompletos = 0;  ///< inconclusão HC separada, sem mudar o latch do produto
    IdentidadeHCMOE identidadeHC{};
    ControleDiagnosticoHCMOE diagnosticoHC{};  ///< destino protegido da mesma D2H somente nos modos HC
    bool normaSolicitada = false;
    uint32_t bitsNormaIncompletos = 0;  ///< associação da norma, sem novos bits no latch do produto
    ControleDiagnosticoNormaHCMOE diagnosticoNorma{};  ///< destino protegido do prefixo norma após D2H
    bool projecaoQSASolicitada = false;
    uint32_t bitsProjecaoQSAIncompletos = 0;  ///< associação separada, sem alterar latch do produto
    ControleDiagnosticoProjecaoQSAHCMOE diagnosticoProjecaoQSA{};  ///< destino protegido do prefixo projeção
    bool publicacaoLocalQSASolicitada = false;
    uint32_t bitsPublicacaoLocalQSAIncompletos = 0;  ///< associação integral das24cabeças, separada do latch
    ControleDiagnosticoPublicacaoLocalQSAHCMOE diagnosticoPublicacaoLocalQSA{};  ///< D2H própria do modo local
    bool fontesCombinarQSASolicitadas = false;
    uint32_t bitsFontesCombinarQSAIncompletos = 0;
    ControleDiagnosticoFontesCombinarQSAHCMOE diagnosticoFontesCombinarQSA{};  ///< destino protegido da D2H exclusiva do modo fontes
    bool produtoresQSASolicitados = false;
    uint32_t bitsProdutoresQSAIncompletos = 0;
    ControleDiagnosticoProdutoresQSA diagnosticoProdutoresQSA{};  ///< destino independente274176B; prefixos só copiados após cerca
};
static_assert(dimensoes_modelo::MODELO_ID != 1 ||
    offsetof(ReciboConclusaoMOE,diagnosticoProdutoresQSA)==50464 && sizeof(ReciboConclusaoMOE)==324640,
    "destino HOST507 independente e extensão total explícita no ABI64");

/**
 * Confere os metadados inteiros de um resumo produzido na GPU.
 * @param resumo payload relido depois da cerca HIP
 * @param elementos extensão contratada do vetor
 * @param BF16 verdadeiro para bits crus de16bits, falso para F32
 * @return bool presença e metadados consistentes, sem revalidar valores no HOST
 * @throws Nenhuma; ausência nunca é convertida em vetor finito.
 * @llmdoc Só verifica contagens, limites e representação do testemunho. Não
 *   recompõe o vetor nem certifica os operandos originalmente usados.
 */
inline bool conferir_resumo_nao_finitos(const ResumoNaoFinitosMOE& resumo, uint32_t elementos, bool BF16) noexcept {
    if (resumo.presente != 1 || resumo.elementos != elementos || resumo.naoFinitos > elementos) return false;
    if (!resumo.naoFinitos) return resumo.primeiroIndice == elementos && !resumo.primeirosBits;
    const uint32_t mascara = BF16 ? 0x7f80u : 0x7f800000u;
    return resumo.primeiroIndice < elementos && (!BF16 || !(resumo.primeirosBits & 0xffff0000u)) &&
        (resumo.primeirosBits & mascara) == mascara;
}

/**
 * Confere a presença e os metadados de um testemunho da classe solicitada.
 * @param registro dados crus relidos da GPU depois da cerca HIP
 * @param erroDados latch acumulado da mesma D2H e do mesmo bloco
 * @param classe bit ID_REPETIDO ou PESO_INVALIDO do registro correspondente
 * @return bool verdadeiro somente se ausência ou presença cumprir o latch e a classe
 * @throws Nenhuma; confere somente inteiros, sem revalidar pesos F32 no HOST.
 * @llmdoc Bit ausente exige estado0; bit presente exige estado2 e slot ofensivo
 *   da classe, com os bits observados pela GPU e os dois resumos presentes e
 *   estruturalmente completos. Não identifica causa física,
 *   ordem entre tokens ou relação causal entre os dois testemunhos.
 */
inline bool conferir_testemunho_roteamento(const RegistroRoteamentoInvalidoMOE& registro,
    uint32_t erroDados, uint32_t classe) noexcept {
    if (!(erroDados & classe)) return registro.estado == 0;
    if (registro.estado != 2 || !(registro.bits & classe) || !(registro.bitsSlot & classe) ||
        !conferir_resumo_nao_finitos(registro.entradaBF16, OCULTO, true) ||
        !conferir_resumo_nao_finitos(registro.logitsF32, ROTEADOS, false)) return false;
    if (classe == ID_REPETIDO)
        return registro.slot < ESCOLHAS && registro.slotAnterior < registro.slot;
    if (classe == PESO_INVALIDO)
        return registro.slot < ESCOLHAS || (registro.slot == ESCOLHAS && (registro.bitsPorta & PESO_INVALIDO));
    return false;
}

/** Confere somente a associação e os metadados dos três resumos HC de um vencedor.
 * @param HC cópia preservada pelo vencedorCAS existente
 * @param rota testemunho histórico da mesma classe e cópia D2H
 * @param esperada identidade integral armada no HOST para a chamada
 * @return bool payload completo da mesma camada/token/chamada, sem ler ativações
 * @throws Nenhuma; ausência ou divergência significa inconclusão.
 * @llmdoc Nenhuma classificação causal ou recomputação de finitude na CPU.
 */
inline bool conferir_testemunho_HC(const RegistroHCMOE& HC, const RegistroRoteamentoInvalidoMOE& rota,
    const IdentidadeHCMOE& esperada) noexcept {
    return rota.estado == 2 && rota.camada == CAMADA_HC_MOE && rota.token < esperada.tokens &&
        HC.estado == 2 && HC.token == rota.token && mesma_identidade_HC(HC.identidade, esperada) &&
        conferir_resumo_nao_finitos(HC.normadoBF16,dimensoes_modelo::HC_LARGURA,true) &&
        conferir_resumo_nao_finitos(HC.baixoBF16,dimensoes_modelo::HC_POSTO,true) &&
        conferir_resumo_nao_finitos(HC.entradaBF16,OCULTO,true);
}

/** Confere as duas fronteiras da norma e seu peso contra o mesmo vencedor HC/rota.
 * @param norma payload da norma e peso copiados pela GPU no vencedorCAS
 * @param HC payload das fronteiras HC já associado ao mesmo token
 * @param rota testemunho histórico da classe
 * @param esperada identidade completa da chamada armada no HOST
 * @return bool estados, identidades, formas e metadados inteiros completos
 * @throws Nenhuma; fonte ausente ou inconsistente não significa finitude.
 * @llmdoc Não lê floats, converte bits para valores ou classifica causalidade.
 */
inline bool conferir_testemunho_norma(const TestemunhoNormaHCMOE& norma, const RegistroHCMOE& HC,
    const RegistroRoteamentoInvalidoMOE& rota, const IdentidadeHCMOE& esperada) noexcept {
    if (!conferir_testemunho_HC(HC,rota,esperada) || norma.token.estado != 2 || norma.peso.estado != 2 ||
        norma.token.token != rota.token || !mesma_identidade_HC(norma.token.identidade,esperada) ||
        !mesma_identidade_HC(norma.peso.identidade,esperada) ||
        !conferir_resumo_nao_finitos(norma.token.saidaQSAF32,OCULTO,false)) return false;
    for (uint32_t ramo = 0; ramo < dimensoes_modelo::HC_RAMOS; ++ramo) {
        if (!conferir_resumo_nao_finitos(norma.token.residuoAntesF32[ramo],OCULTO,false) ||
            !conferir_resumo_nao_finitos(norma.token.injecaoAntesF32[ramo],1,false) ||
            !conferir_resumo_nao_finitos(norma.token.residuoDepoisF32[ramo],OCULTO,false) ||
            !conferir_resumo_nao_finitos(norma.token.normadoDepoisBF16[ramo],OCULTO,true) ||
            !conferir_resumo_nao_finitos(norma.peso.ramosF32[ramo],OCULTO,false)) return false;
    }
    return true;
}

/** Confere entrada/escala da projeção e todas as fronteiras do mesmo vencedorCAS.
 * @param projecao payload da entrada por cabeça e escala compartilhada
 * @param norma fronteiras da norma já associadas ao mesmo token
 * @param HC fronteiras do misturador preservadas no controle histórico
 * @param rota testemunho histórico da classe
 * @param esperada identidade integral da chamada armada pelo executor
 * @return bool estados, identidades e metadados inteiros completos
 * @throws Nenhuma; ausência não representa finitude.
 * @llmdoc Só confere inteiros após a cerca existente, sem reler vetores do modelo.
 * Não classifica causa nem interpreta finitude como integridade de pesoINT8.
 */
inline bool conferir_testemunho_projecao_QSA(const TestemunhoProjecaoQSAHCMOE& projecao,
    const TestemunhoNormaHCMOE& norma, const RegistroHCMOE& HC,
    const RegistroRoteamentoInvalidoMOE& rota, const IdentidadeHCMOE& esperada) noexcept {
    if (!conferir_testemunho_norma(norma,HC,rota,esperada) || projecao.token.estado != 2 || projecao.escala.estado != 2 ||
        projecao.token.token != rota.token || !mesma_identidade_HC(projecao.token.identidade,esperada) ||
        !mesma_identidade_HC(projecao.escala.identidade,esperada) ||
        !conferir_resumo_nao_finitos(projecao.escala.escalaF32,OCULTO,false)) return false;
    for (uint32_t cabeca = 0; cabeca < CABECAS_PROJECAO_QSA_MOE; ++cabeca)
        if (!conferir_resumo_nao_finitos(projecao.token.cabecasBF16[cabeca],ELEMENTOS_CABECA_PROJECAO_QSA_MOE,true)) return false;
    return true;
}

/** Confere todas as24publicações locais e a leitura tardia do mesmo vencedorCAS.
 * @param publicacao testemunho local com estado independente por cabeça
 * @param projecao leitura tardia por cabeça e escala compartilhada
 * @param norma fronteiras da norma associadas ao vencedor
 * @param HC fronteiras do misturador histórico
 * @param rota testemunho histórico da classe
 * @param esperada identidade integral da chamada ativa
 * @return bool associação integral e resumos completos das24cabeças
 * @throws Nenhuma; ausência ou divergência significa inconclusão.
 * @llmdoc Só inteiros após a cerca existente; não compara floats nem classifica
 * causas. Uma publicação local não prova conclusão de outras CTAs ou do kernel.
 */
inline bool conferir_testemunho_publicacao_local_QSA(const TestemunhoPublicacaoLocalQSAHCMOE& publicacao,
    const TestemunhoProjecaoQSAHCMOE& projecao, const TestemunhoNormaHCMOE& norma, const RegistroHCMOE& HC,
    const RegistroRoteamentoInvalidoMOE& rota, const IdentidadeHCMOE& esperada) noexcept {
    if (!conferir_testemunho_projecao_QSA(projecao,norma,HC,rota,esperada)) return false;
    for (uint32_t cabeca = 0; cabeca < CABECAS_PROJECAO_QSA_MOE; ++cabeca) {
        const auto& registro = publicacao.cabecas[cabeca];
        if (!mesma_publicacao_local_QSA(registro,esperada,rota.token,cabeca) ||
            !conferir_resumo_nao_finitos(registro.publicacaoBF16,ELEMENTOS_CABECA_PROJECAO_QSA_MOE,true)) return false;
    }
    return true;
}

/** Confere somente os metadados inteiros das classes observadas pela GPU.
 * @param resumo contagens e primeiro padrão NF, sem converter F32
 * @return bool vetor presente de256elementos e contagens consistentes
 * @throws Nenhuma; ausência não equivale a vetor finito.
 * @llmdoc Não reconstrói valores, soma floats ou infere causa de NaN/overflow. */
inline bool conferir_classes_fontes_QSA(const ResumoClassesF32QSAHCMOE& resumo) noexcept {
    if (resumo.presente != 1 || resumo.elementos != ELEMENTOS_CABECA_PROJECAO_QSA_MOE ||
        resumo.quantidadeNaN > ELEMENTOS_CABECA_PROJECAO_QSA_MOE ||
        resumo.infinitosPositivos > ELEMENTOS_CABECA_PROJECAO_QSA_MOE ||
        resumo.infinitosNegativos > ELEMENTOS_CABECA_PROJECAO_QSA_MOE) return false;
    const uint32_t total = resumo.quantidadeNaN + resumo.infinitosPositivos + resumo.infinitosNegativos;
    if (total > ELEMENTOS_CABECA_PROJECAO_QSA_MOE) return false;
    if (!total) return resumo.primeiroIndice == ELEMENTOS_CABECA_PROJECAO_QSA_MOE && !resumo.primeirosBits;
    const uint32_t classe = classificar_bits_fonte_QSA(resumo.primeirosBits);
    return resumo.primeiroIndice < ELEMENTOS_CABECA_PROJECAO_QSA_MOE && ((classe == FONTE_NAN_QSA && resumo.quantidadeNaN) ||
        (classe == FONTE_INFINITO_POSITIVO_QSA && resumo.infinitosPositivos) ||
        (classe == FONTE_INFINITO_NEGATIVO_QSA && resumo.infinitosNegativos));
}

/** Confere os24brackets e a cadeia histórica do mesmo vencedorCAS após cerca.
 * @param fontes brackets anteriores/posteriores por cabeça
 * @param publicacao publicação local preservada no prefixo histórico
 * @param projecao leitura tardia e escala antes da projeção
 * @param norma fronteiras da norma do mesmo token
 * @param HC fronteiras do misturador do mesmo token
 * @param rota vencedorCAS original da classe
 * @param esperada identidade integral armada pelo HOST
 * @return bool payload inteiro, bounds e associação conferidos por inteiros
 * @throws Nenhuma; incompletude não representa finitude ou causa resolvida.
 * @llmdoc Confere bits/metadados, sem recalcular máximo, pesos, denfinal ou num.
 * A semântica numérica pertence ao registro GPU, não a uma simulação CPU. */
inline bool conferir_testemunho_fontes_combinar_QSA(const TestemunhoFontesCombinarQSAHCMOE& fontes,
    const TestemunhoPublicacaoLocalQSAHCMOE& publicacao, const TestemunhoProjecaoQSAHCMOE& projecao,
    const TestemunhoNormaHCMOE& norma, const RegistroHCMOE& HC, const RegistroRoteamentoInvalidoMOE& rota,
    const IdentidadeHCMOE& esperada) noexcept {
    if (!conferir_testemunho_publicacao_local_QSA(publicacao,projecao,norma,HC,rota,esperada)) return false;
    for (uint32_t cabeca = 0; cabeca < CABECAS_PROJECAO_QSA_MOE; ++cabeca) {
        const auto& registro = fontes.cabecas[cabeca];
        if (registro.estadoAnterior != 2 || registro.estadoPosterior != 2 || registro.erroContrato ||
            !mesma_publicacao_local_QSA(registro.publicacao,esperada,rota.token,cabeca) ||
            registro.contagem <= 0 || registro.contagem > 2051 ||
            uint64_t(registro.contagem) > uint64_t(esperada.posicao) + rota.token + 1 ||
            registro.partes != PARTES_FONTES_COMBINAR_QSA_MOE || registro.tilesPorParte != 16 ||
            registro.tiles != (uint32_t(registro.contagem) + 15) / 16 ||
            registro.partesAtivas != (registro.tiles + 15) / 16 || !registro.partesAtivas ||
            registro.partesAtivas > registro.partes || !conferir_classes_fontes_QSA(registro.gateF32)) return false;
        const auto& local = registro.publicacao.publicacaoBF16;
        const auto& prefixo = publicacao.cabecas[cabeca].publicacaoBF16;
        if (local.presente != prefixo.presente || local.elementos != prefixo.elementos ||
            local.naoFinitos != prefixo.naoFinitos || local.primeiroIndice != prefixo.primeiroIndice ||
            local.primeirosBits != prefixo.primeirosBits) return false;
        for (uint32_t parte = 0; parte < registro.partesAtivas; ++parte) {
            const auto& fonte = registro.fontes[parte];
            if (fonte.classeMaximo != classificar_bits_fonte_QSA(fonte.maximoBits) ||
                fonte.classeDenominador != classificar_bits_fonte_QSA(fonte.denominadorBits) ||
                !conferir_classes_fontes_QSA(fonte.numeradoresF32)) return false;
        }
    }
    return true;
}

/** Confere quatro fronteiras507 associadas ao mesmo vencedor histórico.
 * @param produtor registros preservados pelo CAS da classe
 * @param controle compartilhados da mesma D2H, sem duplicar observações
 * @param rota vencedor histórico, não um token fixado
 * @param identidade identidade integral do pedido atual
 * @return bool metadados completos no escopo507
 * @throws Nenhuma; foraescopo e ausência são inconclusivos.
 * @llmdoc Só inteiros após cerca; não simula aritmética nem confunde mudança de
 * bits entre A1/499 com autoria. Fontes KV são observação compartilhada. */
inline bool conferir_testemunho_produtores_QSA(const TestemunhoProdutoresQSA& produtor,
    const ControleDiagnosticoProdutoresQSA& controle, const RegistroRoteamentoInvalidoMOE& rota,
    const IdentidadeHCMOE& identidade) noexcept {
    if (identidade.posicao || identidade.tokens!=2048 || identidade.camada!=3 || controle.escopo!=1 || controle.errosContrato ||
        rota.estado!=2 || rota.camada!=3 || rota.token>=2048 || controle.escalas.estado!=2 || controle.KV.estado!=2 || controle.KV.erroContrato ||
        !mesma_identidade_HC(controle.escalas.identidade,identidade) || !mesma_identidade_HC(controle.KV.identidade,identidade)) return false;
    const auto& projecao=produtor.projecao;
    const auto& entrada=produtor.entrada;
    const auto& saida=produtor.saida;
    if (projecao.token!=rota.token || entrada.token!=rota.token || saida.token!=rota.token ||
        !mesma_identidade_HC(projecao.identidade,identidade) || !mesma_identidade_HC(entrada.identidade,identidade) ||
        !mesma_identidade_HC(saida.identidade,identidade) || projecao.estadoP0!=2 || projecao.estadoP1!=2 ||
        entrada.estadoQ!=2 || entrada.estadoIDs!=2 || saida.estado!=2 || projecao.erroContrato || entrada.erroContrato || saida.erroContrato ||
        entrada.contagem!=int32_t(rota.token+1) ||
        !conferir_resumo_nao_finitos(projecao.entradaBF16,dimensoes_modelo::OCULTO,true)) return false;
    for (uint32_t vetor=0;vetor<VETORES_PROJECAO_ENTRADA_QSA_MOE;++vetor)
        if (!conferir_classes_fontes_QSA(projecao.vetores[vetor]) || !conferir_classes_fontes_QSA(controle.escalas.vetores[vetor])) return false;
    for (uint32_t posicao=0;posicao<=rota.token;++posicao) {
        const auto& fonte=controle.KV.fontes[posicao];
        if (fonte.estado!=2 || fonte.erroContrato || fonte.pagina<0 || fonte.slot%16!=posicao%16 || fonte.slot/16!=uint32_t(fonte.pagina)) return false;
        for (uint32_t vetor=0;vetor<(2*dimensoes_modelo::ATENCAO_CABECAS_KV);++vetor)
            if (!conferir_resumo_nao_finitos(fonte.vetores[vetor],ELEMENTOS_CABECA_PROJECAO_QSA_MOE,true)) return false;
    }
    for (uint32_t cabeca=0;cabeca<CABECAS_PROJECAO_QSA_MOE;++cabeca) {
        if (!conferir_resumo_nao_finitos(entrada.QBF16[cabeca],ELEMENTOS_CABECA_PROJECAO_QSA_MOE,true)) return false;
        for (uint32_t parte=0;parte<9;++parte) {
            const auto& IDs=entrada.partes[parte];
            const auto& parcial=saida.cabecas[cabeca][parte];
            const uint32_t inicio=parte*256, tamanho=rota.token+1;
            if (inicio>=tamanho) { if (IDs.estado || parcial.estado) return false; continue; }
            const uint32_t fim=inicio+256<tamanho ? inicio+256 : tamanho;
            const uint32_t padding=fim==tamanho ? (16-tamanho%16)%16 : 0;
            if (IDs.estado!=2 || IDs.erroContrato || IDs.inicio!=inicio || IDs.fim!=fim || IDs.conferidos!=fim-inicio ||
                IDs.padding!=padding || parcial.estado!=2 || !conferir_classes_fontes_QSA(parcial.numeradoresF32)) return false;
        }
    }
    return true;
}

/** Confere as sete fontes compartilhadas da atenção após a cerca existente.
 * @param pesos registro readonly observado uma vez no novo kernel
 * @param identidade chamada real esperada
 * @return bool presença, origem, estados e metadados completos
 * @throws Nenhuma; ausência não representa finitude.
 * @llmdoc Não lê floats nem converte bits em valores. */
inline bool conferir_pesos_HC_atencao(const RegistroPesosHCAtencao& pesos, const IdentidadeHCMOE& identidade) noexcept {
    if (pesos.estado!=2 || pesos.erroContrato || !mesma_identidade_HC_atencao(pesos.identidade,identidade) ||
        !conferir_resumo_nao_finitos(pesos.escalaBaixoF32,dimensoes_modelo::HC_POSTO,false) ||
        !conferir_resumo_nao_finitos(pesos.escalaInjecaoF32,dimensoes_modelo::HC_RAMOS,false) ||
        !conferir_resumo_nao_finitos(pesos.escalaCimaF32,dimensoes_modelo::HC_LARGURA,false)) return false;
    for (uint32_t ramo=0;ramo<dimensoes_modelo::HC_RAMOS;++ramo)
        if (!conferir_resumo_nao_finitos(pesos.pesoNormaF32[ramo],dimensoes_modelo::OCULTO,false)) return false;
    return true;
}
/** Associa o snapshot de atenção ao P0 e ao vencedorCAS da mesma classe.
 * @param registro fontes516 preservadas pelo CAS histórico
 * @param projecao fonteP0 histórica, nunca reconstruída de outro token
 * @param rota vencedor dinâmico da classe
 * @param identidade identidade integral atual
 * @return bool payload completo, sem classificação causal
 * @throws Nenhuma; inconclusão não altera latchMoE.
 * @llmdoc Todos os treze resumos eP0 devem estar presentes e associados. */
inline bool conferir_token_HC_atencao(const RegistroHCAtencao& registro, const RegistroProjecaoEntradaQSA& projecao,
    const RegistroRoteamentoInvalidoMOE& rota, const IdentidadeHCMOE& identidade) noexcept {
    if (identidade.posicao || identidade.tokens!=2048 || identidade.camada!=3 || rota.estado!=2 ||
        rota.camada!=3 || rota.token>=2048 || registro.estado!=2 || registro.erroContrato || registro.reservado ||
        registro.token!=rota.token || !mesma_identidade_HC_atencao(registro.identidade,identidade) ||
        projecao.token!=rota.token || projecao.estadoP0!=2 || projecao.erroContrato ||
        !mesma_identidade_HC(projecao.identidade,identidade) ||
        !conferir_resumo_nao_finitos(projecao.entradaBF16,dimensoes_modelo::OCULTO,true) ||
        !conferir_resumo_nao_finitos(registro.baixoBF16,dimensoes_modelo::HC_POSTO,true)) return false;
    for (uint32_t ramo=0;ramo<dimensoes_modelo::HC_RAMOS;++ramo)
        if (!conferir_resumo_nao_finitos(registro.residuoF32[ramo],dimensoes_modelo::OCULTO,false) ||
            !conferir_resumo_nao_finitos(registro.normadoBF16[ramo],dimensoes_modelo::OCULTO,true) ||
            !conferir_resumo_nao_finitos(registro.injecaoF32[ramo],1,false)) return false;
    return true;
}

/**
 * Confere o erro de dados e encerra explicitamente o bloco antes de publicar saída.
 * @param a controle do agrupamento enfileirado
 * @param fluxo stream do mesmo bloco
 * @param recibo saída opcional armada antes das APIs, nula no caminho habitual
 * @param donoHCAtencao destinoHOST externo516, nulo em todos os modos anteriores
 * @param donoPublicacao destino5024bytes535, cuja retenção depende do mesmo pai516
 * @return void
 * @throws std::runtime_error em erro HIP, código de dado não nulo ou diagnóstico inconclusivo
 * @llmdoc Ponto de sincronização explícito após a última camada. O latch é
 *   persistente entre chamadas de enfileirar e somente iniciar pode limpá-lo.
 *   Recibo confirma apenas a cerca HIP já existente, antes da validação semântica;
 *   nenhuma cerca nova é criada e a falha do latch continua lançando a mesma causa.
 *   Com recibo, o destino HOST do latch pertence ao chamador e deve permanecer
 *   vivo até a cerca, inclusive em erro; sem recibo mantém o caminho habitual.
 *   O controle diagnóstico opt-in usa a mesma D2H/fence com extensão contratada;
 *   dados dos dois primeiros escritores não são interpretados antes de hipSuccess.
 *   Cada bit2/4 exige seu testemunho preenchido; ausência/inconsistência fica no
 *   recibo como inconclusiva. Erro semântico original tem precedência sobre essa
 *   inconclusão; sem erro de dados, diagnóstico inconsistente lança erro próprio.
 *   Antes das APIs, destrói e reconstrói o recibo no mesmo endereço por
 *   inicialização de valor, aplicando também padrões não nulos dos membros.
 *   Não cria recibo temporário, não zera bytes indiscriminadamente e conserva
 *   o endereço e a vida do destino HOST durante toda a D2H e sua cerca.
 *   No modo516 a D2H única275056B usa ownerheap; após cerca, memcpyHOST274176B
 *   alimenta o prefixo507 do recibo existente, sem agregado temporário.
 */
inline void concluir(Agrupamento a, hipStream_t fluxo, ReciboConclusaoMOE* recibo = nullptr,
    DonoHOSTHCAtencao* donoHCAtencao = nullptr, DonoHOSTPublicacaoHCAtencao* donoPublicacao = nullptr) {
    uint32_t erro = 0;
    if (bool(a.fronteiraHC.publicacaoHCAtencao)!=bool(donoPublicacao) ||
        (donoPublicacao && (!donoHCAtencao || donoPublicacao->donoAtencao!=donoHCAtencao ||
            donoPublicacao->chamada!=a.fronteiraHC.identidade.chamada || donoPublicacao->fluxo!=fluxo ||
            donoPublicacao->estadoD2H)))
        throw std::invalid_argument("conclusão535 sem destino separado da mesma chamada516");
    if (bool(a.fronteiraHC.controleHCAtencao)!=bool(donoHCAtencao) ||
        (donoHCAtencao && (!recibo || !donoHCAtencao->pendenteFonte || donoHCAtencao->leitores ||
            donoHCAtencao->chamada!=a.fronteiraHC.identidade.chamada || donoHCAtencao->fluxo!=fluxo ||
            donoHCAtencao->capacidadeDestino!=sizeof(ControleDiagnosticoHCAtencao))))
        throw std::invalid_argument("conclusão516 sem destinoHOST estável da mesma chamada/fluxo");
    if (a.diagnostico && (!recibo || a.erro != &a.diagnostico->erro))
        throw std::invalid_argument("diagnóstico MoE exige recibo HOST protegido e latch correspondente");
    conferir_vista_HC(a.fronteiraHC, a.diagnostico, a.fronteiraHC.identidade.tokens);
    if (recibo) {
        std::destroy_at(recibo);
        std::construct_at(recibo);
        recibo->fluxo = fluxo; recibo->API = "hipMemcpyAsync";
        recibo->diagnosticoSolicitado = a.diagnostico != nullptr;
        recibo->HCSolicitado = a.fronteiraHC.controle != nullptr;
        recibo->normaSolicitada = a.fronteiraHC.controleNorma != nullptr;
        recibo->projecaoQSASolicitada = a.fronteiraHC.controleProjecaoQSA != nullptr;
        recibo->produtoresQSASolicitados = a.fronteiraHC.controleProdutoresQSA != nullptr;
        recibo->fontesCombinarQSASolicitadas = a.fronteiraHC.controleFontesCombinarQSA != nullptr;
        recibo->publicacaoLocalQSASolicitada = a.fronteiraHC.controlePublicacaoLocalQSA != nullptr;
        recibo->identidadeHC = a.fronteiraHC.identidade;
    }
    const size_t bytesCopia = donoHCAtencao ? sizeof(ControleDiagnosticoHCAtencao) :
        a.fronteiraHC.controleProdutoresQSA ? sizeof(ControleDiagnosticoProdutoresQSA) : a.fronteiraHC.controleFontesCombinarQSA ? sizeof(ControleDiagnosticoFontesCombinarQSAHCMOE) :
        a.fronteiraHC.controlePublicacaoLocalQSA ? sizeof(ControleDiagnosticoPublicacaoLocalQSAHCMOE) :
        a.fronteiraHC.controleProjecaoQSA ? sizeof(ControleDiagnosticoProjecaoQSAHCMOE) :
        a.fronteiraHC.controleNorma ? sizeof(ControleDiagnosticoNormaHCMOE) :
        a.fronteiraHC.controle ? sizeof(ControleDiagnosticoHCMOE) :
        a.diagnostico ? sizeof(ControleDiagnosticoMOE) : sizeof(erro);
    void* destinoErro = donoHCAtencao ? static_cast<void*>(&donoHCAtencao->dados) :
        a.fronteiraHC.controleProdutoresQSA ? static_cast<void*>(&recibo->diagnosticoProdutoresQSA) :
        a.fronteiraHC.controleFontesCombinarQSA ? static_cast<void*>(&recibo->diagnosticoFontesCombinarQSA) :
        a.fronteiraHC.controlePublicacaoLocalQSA ? static_cast<void*>(&recibo->diagnosticoPublicacaoLocalQSA) :
        a.fronteiraHC.controleProjecaoQSA ? static_cast<void*>(&recibo->diagnosticoProjecaoQSA) :
        a.fronteiraHC.controleNorma ? static_cast<void*>(&recibo->diagnosticoNorma) :
        a.fronteiraHC.controle ? static_cast<void*>(&recibo->diagnosticoHC) :
        a.diagnostico ? static_cast<void*>(&recibo->diagnostico) :
        recibo ? static_cast<void*>(&recibo->erroDados) : static_cast<void*>(&erro);
    if (donoHCAtencao) donoHCAtencao->estadoD2H=1;
    const auto copia = megakernel::prefill_grande::medir_HOST_prefill("latch_MOE_D2H_submissao", [&] {
        return hipMemcpyAsync(destinoErro,a.erro,bytesCopia,hipMemcpyDeviceToHost,fluxo);
    }, bytesCopia, "HIP_D2H_assincrono");
    if (donoHCAtencao) {
        donoHCAtencao->retornoHIPD2H=uint32_t(copia);
        donoHCAtencao->estadoD2H=copia==hipSuccess ? 2u : 3u;
    }
    if (recibo) recibo->retornoHIP = copia;
    exigir_HIP(copia);
    if (donoPublicacao) {
        donoPublicacao->estadoD2H=1;
        const auto copiaPublicacao=hipMemcpyAsync(&donoPublicacao->dados,a.fronteiraHC.publicacaoHCAtencao,
            sizeof(RegistroPublicacaoHCAtencao),hipMemcpyDeviceToHost,fluxo);
        donoPublicacao->retornoHIPD2H=uint32_t(copiaPublicacao);
        donoPublicacao->estadoD2H=copiaPublicacao==hipSuccess ? 2u : 3u;
        if (recibo) recibo->retornoHIP=copiaPublicacao;
        exigir_HIP(copiaPublicacao);
    }
    if (recibo) recibo->API = "hipStreamSynchronize";
    const auto cerca = megakernel::prefill_grande::medir_HOST_prefill("cerca_MOE_existente", [&] {
        return hipStreamSynchronize(fluxo);
    });
    if (recibo) recibo->retornoHIP = cerca;
    exigir_HIP(cerca);
    if (donoHCAtencao) {
        donoHCAtencao->pendenteFonte=0; donoHCAtencao->cercaComprovada=1; donoHCAtencao->estado=2;
        LeituraHCAtencao leitura(*donoHCAtencao);
        std::memcpy(&recibo->diagnosticoProdutoresQSA,&donoHCAtencao->dados.produtores,
            sizeof(ControleDiagnosticoProdutoresQSA));
    }
    if (recibo) {
        recibo->cercaConcluida = true;
        if (recibo->produtoresQSASolicitados) recibo->diagnosticoFontesCombinarQSA = recibo->diagnosticoProdutoresQSA.fontes;
        if (recibo->fontesCombinarQSASolicitadas) recibo->diagnosticoPublicacaoLocalQSA = recibo->diagnosticoFontesCombinarQSA.publicacao;
        if (recibo->publicacaoLocalQSASolicitada) recibo->diagnosticoProjecaoQSA = recibo->diagnosticoPublicacaoLocalQSA.projecao;
        if (recibo->projecaoQSASolicitada) recibo->diagnosticoNorma = recibo->diagnosticoProjecaoQSA.norma;
        if (recibo->normaSolicitada) recibo->diagnosticoHC = recibo->diagnosticoNorma.HC;
        if (recibo->HCSolicitado) recibo->diagnostico = recibo->diagnosticoHC.rotas;
        if (a.diagnostico) recibo->erroDados = recibo->diagnostico.erro;
        erro = recibo->erroDados;
        if (a.diagnostico) {
            if (!conferir_testemunho_roteamento(recibo->diagnostico.primeiroIDRepetido, erro, ID_REPETIDO))
                recibo->bitsTestemunhosIncompletos |= ID_REPETIDO;
            if (!conferir_testemunho_roteamento(recibo->diagnostico.primeiroPesoInvalido, erro, PESO_INVALIDO))
                recibo->bitsTestemunhosIncompletos |= PESO_INVALIDO;
            recibo->diagnosticoConferido = true;
            if (recibo->HCSolicitado) {
                if ((erro & ID_REPETIDO) && !conferir_testemunho_HC(recibo->diagnosticoHC.primeiroIDRepetido,
                    recibo->diagnostico.primeiroIDRepetido, recibo->identidadeHC))
                    recibo->bitsHCIncompletos |= ID_REPETIDO;
                if ((erro & PESO_INVALIDO) && !conferir_testemunho_HC(recibo->diagnosticoHC.primeiroPesoInvalido,
                    recibo->diagnostico.primeiroPesoInvalido, recibo->identidadeHC))
                    recibo->bitsHCIncompletos |= PESO_INVALIDO;
            }
            if (recibo->normaSolicitada) {
                if ((erro & ID_REPETIDO) && !conferir_testemunho_norma(recibo->diagnosticoNorma.primeiroIDRepetido,
                    recibo->diagnosticoHC.primeiroIDRepetido, recibo->diagnostico.primeiroIDRepetido, recibo->identidadeHC))
                    recibo->bitsNormaIncompletos |= ID_REPETIDO;
                if ((erro & PESO_INVALIDO) && !conferir_testemunho_norma(recibo->diagnosticoNorma.primeiroPesoInvalido,
                    recibo->diagnosticoHC.primeiroPesoInvalido, recibo->diagnostico.primeiroPesoInvalido, recibo->identidadeHC))
                    recibo->bitsNormaIncompletos |= PESO_INVALIDO;
            }
            if (recibo->projecaoQSASolicitada) {
                if ((erro & ID_REPETIDO) && !conferir_testemunho_projecao_QSA(recibo->diagnosticoProjecaoQSA.primeiroIDRepetido,
                    recibo->diagnosticoNorma.primeiroIDRepetido, recibo->diagnosticoHC.primeiroIDRepetido,
                    recibo->diagnostico.primeiroIDRepetido, recibo->identidadeHC))
                    recibo->bitsProjecaoQSAIncompletos |= ID_REPETIDO;
                if ((erro & PESO_INVALIDO) && !conferir_testemunho_projecao_QSA(recibo->diagnosticoProjecaoQSA.primeiroPesoInvalido,
                    recibo->diagnosticoNorma.primeiroPesoInvalido, recibo->diagnosticoHC.primeiroPesoInvalido,
                    recibo->diagnostico.primeiroPesoInvalido, recibo->identidadeHC))
                    recibo->bitsProjecaoQSAIncompletos |= PESO_INVALIDO;
            }
            if (recibo->produtoresQSASolicitados && recibo->identidadeHC.posicao==0) {
                if ((erro & ID_REPETIDO) && !conferir_testemunho_produtores_QSA(recibo->diagnosticoProdutoresQSA.primeiroIDRepetido,
                    recibo->diagnosticoProdutoresQSA,recibo->diagnostico.primeiroIDRepetido,recibo->identidadeHC))
                    recibo->bitsProdutoresQSAIncompletos |= ID_REPETIDO;
                if ((erro & PESO_INVALIDO) && !conferir_testemunho_produtores_QSA(recibo->diagnosticoProdutoresQSA.primeiroPesoInvalido,
                    recibo->diagnosticoProdutoresQSA,recibo->diagnostico.primeiroPesoInvalido,recibo->identidadeHC))
                    recibo->bitsProdutoresQSAIncompletos |= PESO_INVALIDO;
            }
            if (recibo->fontesCombinarQSASolicitadas) {
                if ((erro & ID_REPETIDO) && !conferir_testemunho_fontes_combinar_QSA(recibo->diagnosticoFontesCombinarQSA.primeiroIDRepetido,
                    recibo->diagnosticoPublicacaoLocalQSA.primeiroIDRepetido,recibo->diagnosticoProjecaoQSA.primeiroIDRepetido,
                    recibo->diagnosticoNorma.primeiroIDRepetido,recibo->diagnosticoHC.primeiroIDRepetido,
                    recibo->diagnostico.primeiroIDRepetido,recibo->identidadeHC)) recibo->bitsFontesCombinarQSAIncompletos |= ID_REPETIDO;
                if ((erro & PESO_INVALIDO) && !conferir_testemunho_fontes_combinar_QSA(recibo->diagnosticoFontesCombinarQSA.primeiroPesoInvalido,
                    recibo->diagnosticoPublicacaoLocalQSA.primeiroPesoInvalido,recibo->diagnosticoProjecaoQSA.primeiroPesoInvalido,
                    recibo->diagnosticoNorma.primeiroPesoInvalido,recibo->diagnosticoHC.primeiroPesoInvalido,
                    recibo->diagnostico.primeiroPesoInvalido,recibo->identidadeHC)) recibo->bitsFontesCombinarQSAIncompletos |= PESO_INVALIDO;
            }
            if (recibo->publicacaoLocalQSASolicitada) {
                if ((erro & ID_REPETIDO) && !conferir_testemunho_publicacao_local_QSA(recibo->diagnosticoPublicacaoLocalQSA.primeiroIDRepetido,
                    recibo->diagnosticoProjecaoQSA.primeiroIDRepetido, recibo->diagnosticoNorma.primeiroIDRepetido,
                    recibo->diagnosticoHC.primeiroIDRepetido, recibo->diagnostico.primeiroIDRepetido, recibo->identidadeHC))
                    recibo->bitsPublicacaoLocalQSAIncompletos |= ID_REPETIDO;
                if ((erro & PESO_INVALIDO) && !conferir_testemunho_publicacao_local_QSA(recibo->diagnosticoPublicacaoLocalQSA.primeiroPesoInvalido,
                    recibo->diagnosticoProjecaoQSA.primeiroPesoInvalido, recibo->diagnosticoNorma.primeiroPesoInvalido,
                    recibo->diagnosticoHC.primeiroPesoInvalido, recibo->diagnostico.primeiroPesoInvalido, recibo->identidadeHC))
                    recibo->bitsPublicacaoLocalQSAIncompletos |= PESO_INVALIDO;
            }
        }
    }
    if(erro) throw std::runtime_error("MoE grande: dados invalidos, codigo "+std::to_string(erro));
    if (recibo && recibo->produtoresQSASolicitados && recibo->identidadeHC.posicao==0 &&
        (recibo->diagnosticoProdutoresQSA.errosContrato || recibo->bitsProdutoresQSAIncompletos))
        throw std::runtime_error("produtores QSA inconclusivos: contrato inválido ou payload incompleto");
    if (recibo && recibo->fontesCombinarQSASolicitadas &&
        (recibo->diagnosticoFontesCombinarQSA.errosContrato || recibo->bitsFontesCombinarQSAIncompletos))
        throw std::runtime_error("fontes da combinação QSA inconclusivas: contrato inválido ou payload incompleto");
    if (a.diagnostico && recibo->bitsTestemunhosIncompletos)
        throw std::runtime_error("diagnóstico MoE inconclusivo: testemunhos ausentes ou inconsistentes, classes "+
            std::to_string(recibo->bitsTestemunhosIncompletos));
}
} // namespace moe_grande
