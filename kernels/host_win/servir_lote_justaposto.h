/**
 * Serve MTP em lote de N vagas (serve_lote=<1..4>) sobre o HIP.
 *
 * Responsabilidades:
 * - sintetizar em memória as formas B1 (decode M1, verify M4, draft M1, publicação, drafts unidos podados e as formas do
 *   re-draft) e alocar os bancos de cada vaga, com os caches da QSA num pool de páginas comum;
 * - ligar cada buffer dos conjuntos de vagas (todas as vagas; no B4 também cada par e cada trinca) ao banco da vaga dona,
 *   pela vista do B1 (vista_por_b1);
 * - montar por vaga os executores dedicados hipGraph_t (verify, drafts, re-draft, publicação, adaptativo T = 8 e, com
 *   uma vaga, DFlash2), o prefill grande com M8B, o draft-prefill de bloco, os procuradores do coordenador e o laço
 *   LacoServeMTP; um lote real do decode serve a todas;
 * - reservar antes do nível quente do Engram a arena do prefill grande, o banco do prefixo guardado de cada vaga, o banco
 *   do draft-prefill estacionado, a arena do draft-prefill de bloco e, com imagens, a torre e a entrada multimodal;
 * - com a NPU (prefill_NPU_diretorio), criar uma sessão E3 única, em sessão aberta, com uma fachada por vaga
 *   (PlugPrefillE3Vaga), e conferir a sessão consumida antes do fechamento;
 * - capturar tudo antes do pronto, publicar a prontidão com ` lote=<N> prefixo=vaga` e atender o protocolo LOTE-MUX v1.
 *
 * @package megakernel.host_win
 * @llmdoc Fragmento incluído DENTRO do namespace anônimo do mk395_host.cpp (usa Host, Opcoes, Plano, ExecutorHIP,
 *   ReservaPrefillGrandeHIP, LoteDecodeMTPHIP e os auxiliares do arquivo); não é um cabeçalho autônomo. Com duas vagas ou
 *   mais, o re-draft vai avulso, para os drafts unidos das vagas convergirem num lançamento só, e a base da cabeça podada
 *   é comum: a vaga 0 guarda base e cauda, as outras só a cauda de 4224 linhas. Com uma vaga, o re-draft vai fundido nos
 *   drafts unidos (draft-passo-m1x3-r<k>) e não há conjunto nem espera de drafts. A comparação de bits vale dentro da
 *   mesma cardinalidade/rota aritmética (com VERIFY_DENSAS_WMMA ativo, V >= 3 usa WMMA cooperativo nas densas INT8/HC e
 *   V <= 2 usa VALU); a rota GPU também não implica igualdade com a rota NPU.
 */
#pragma once
#include "pool_host_unificado.h"

/** @llmdoc Sessão E3 única do lote (sessao_NPU_lote.h) sobre o coordenador E3 real da DLL. */
using SessaoNPULote=SessaoNPULoteT<prefill_grande::npu::CoordenadorPrefillE3>;
/** @llmdoc Fachada do plug E3 por vaga (sessao_NPU_lote.h) sobre o coordenador E3 real da DLL. */
using PlugPrefillE3Vaga=PlugPrefillE3VagaT<prefill_grande::npu::CoordenadorPrefillE3>;

/** Forma B1 sintetizada em memória uma vez para todas as sequências. */
struct FormaLoteHIP {
    std::string stem;                ///< nome da forma no coordenador
    std::vector<Ligacao> ls;
};

/** Vínculos de uma forma numa sequência (ou de um programa justaposto). */
struct VinculosLoteHIP {
    std::vector<uint64_t> end;
};

/** Bancos de uma sequência do lote (alocados antes do nível quente). */
struct SequenciaLoteHIP {
    uint32_t seq=0;
    std::map<std::string,VinculosLoteHIP> v;                         ///< por stem da forma
    std::function<void(const std::vector<int32_t>&)> cabecaTexto;
};

/**
 * Executores de uma sequência do lote (criados depois do nível quente).
 * @llmdoc Separados dos bancos para a destruição seguir a ordem: laços, coordenador, executores e só então o nível
 *   quente, a tabela e a reserva do prefill grande que eles usam.
 */
struct ExecucaoSequenciaLoteHIP {
    std::map<std::string,std::unique_ptr<ExecutorHIP>> ex;           ///< decode-m1, verify-m4 e draft-passo-m1
    std::map<std::string,std::unique_ptr<ExecutorServe>> dedicados;  ///< executores dedicados hipGraph_t, por stem da forma
    std::vector<std::function<void()>> capturar_dedicados;           ///< capturas antecipadas dos executores dedicados
    std::map<uint32_t,std::unique_ptr<AdaptadorRedraftMTP<ExecutorServe>>> adaptadoresRedraft;
    std::unique_ptr<ExecutorPrefillGrandeHIP> grande;
    std::unique_ptr<ExecutorDraftPrefillBlocoHIP> draftBloco;
    std::unique_ptr<ExecutorAdaptativoB1Serve> adaptativoB1;   ///< verify T = 8, drafts K = {1, 7} e re-draft R = 1..7
    std::unique_ptr<ExecutorDFlash2Serve> dflash2;             ///< proponente DFlash2 (com dflash2_pesos, vaga 0)
    uint16_t* dflash2TapsBrutos = nullptr;                     ///< buffer GPU `[8, 5*H]` para 5 taps HC no verify
    uint16_t* dflash2TapsPrefill = nullptr;                    ///< buffer GPU de taps HC do prefill grande
    std::function<void(uint16_t*)> configurarTapsVerifyM16B1;  ///< liga os 5 taps HC no verify M16 B1
};

/**
 * Liga cada buffer de um programa conjunto aos bancos das vagas das partes dele, pela vista B1 de cada parte.
 * @param ls ligações do programa conjunto (ordem dos ids)
 * @param b1 ligações do B1 da forma (todas as partes na mesma forma)
 * @param stem forma B1
 * @param vagas vaga de cada parte, em ordem crescente (a parte k é a sequência k do programa conjunto)
 * @param seqs bancos das vagas do lote
 * @param N vagas do lote (no B4, pesos e escala comum têm de apontar ao mesmo banco em todas as vistas)
 * @param vistas recebe uma vista por parte, com a sequência trocada pela vaga dela
 * @return VinculosLoteHIP vínculos do programa conjunto (o nível quente é ligado depois, como no J4)
 * @throws std::runtime_error: manifesto fora da ordem dos ids, os de conferir_lote_por_b1, ligação com bancos
 *   divergentes ou buffer sem banco
 * @llmdoc A parte k recebe os bancos da vaga vagas[k] e a vista sai com sequencia = vagas[k], que é a chave do
 *   coordenador.
 */
inline VinculosLoteHIP ligar_conjunto_lote(const std::vector<Ligacao>& ls,const std::vector<Ligacao>& b1,
    const std::string& stem,const std::vector<uint32_t>& vagas,const std::vector<SequenciaLoteHIP>& seqs,uint32_t N,
    std::vector<VistaB1>& vistas) {
    VinculosLoteHIP v{std::vector<uint64_t>(ls.size(),0)};
    for(size_t i=0;i<ls.size();++i)
        if(ls[i].buffer!=i) throw std::runtime_error("juxtaposed manifest out of id order: "+ls[i].nome);
    vistas=vistas_do_subconjunto(ls,b1,vagas);
    for(size_t k=0;k<vagas.size();++k) for(size_t i=0;i<b1.size();++i) {
        const auto& l=ls.at(vistas[k].b1_para_lote[i]);
        if(l.nome=="global.engram.nivel_quente") continue;
        const uint64_t e=seqs.at(vagas[k]).v.at(stem).end.at(i);
        if(v.end[l.buffer] && v.end[l.buffer]!=e && (N==4 || !ligacao_comum_ao_lote(l)))
            throw std::runtime_error("juxtaposed binding with mismatched banks: "+l.nome);
        v.end[l.buffer]=e;
    }
    for(const auto& l:ls)
        if(!v.end[l.buffer] && l.nome!="global.engram.nivel_quente")
            throw std::runtime_error("juxtaposed buffer without a bank: "+l.nome);
    return v;
}

/**
 * Rótulo de um subconjunto de vagas para o stderr (`0,2,3`).
 * @param vagas vagas em ordem crescente
 * @return std::string vagas separadas por vírgula
 * @llmdoc Só registro: é o campo `vagas=` das linhas de conjunto e subconjunto.
 */
inline std::string rotulo_vagas(const std::vector<uint32_t>& vagas) {
    std::string rotulo;
    for(const auto vaga:vagas) rotulo+=(rotulo.empty() ? "" : ",")+std::to_string(vaga);
    return rotulo;
}

/** Linhas da base da cabeça podada do draft: a seleção fixa do pacote. */
constexpr uint64_t BASE_CABECA_PODADA=dimensoes_modelo::DRAFT_PODADA_BASE;
/** Linhas da cauda da cabeça podada, refeitas por requisição a partir do prompt. */
constexpr uint64_t CAUDA_TEXTO_PODADA=dimensoes_modelo::DRAFT_PODADA_CAUDA;
/** Slots de estado recorrente pré-alocados na árvore Radix do prefixo compartilhado. */
constexpr size_t SLOTS_RADIX=6;
/** Tamanho mínimo do n-grama do Prompt Lookup com uma vaga. */
constexpr int32_t LOOKUP_NGRAMA_MINIMO=7;

/**
 * Extrai a cota pós-pesos de memória GPU (`orcamento_gpu_mb`) atribuída a esta `SessaoTroca` em modo co-residente,
 * ou `0` quando nenhum limite explícito foi configurado.
 *
 * @tparam Opt tipo da estrutura `Opcoes`
 * @param o opções lidas do `argv`
 * @return uint64_t orçamento pós-pesos da sessão em bytes (`0` = usar toda a folga física reportada pelo host)
 * @llmdoc `orcamento_ram_gb` governa exclusivamente o degrau de BOs XRT em RAM do host (`calcular_orcamento_bo_E3`)
 *   via `EscopoOrcamentoRamE3`, enquanto `orcamento_gpu_mb` limita o consumo de VRAM/UMA desta sessão acima dos pesos
 *   residentes já carregados.
 */
template<class Opt>
inline uint64_t orcamento_sessao_gpu_lote_bytes(const Opt& o) noexcept {
    if constexpr (requires { o.orcamento_gpu_mb; }) {
        if(o.orcamento_gpu_mb>0u) return uint64_t(o.orcamento_gpu_mb)<<20;
    }
    return 0ull;
}

/**
 * Aloca e zera um banco próprio da sessão no Pool Host Unificado (`UMA = 2 GB` + `90%` WDDM/GTT).
 * @param h host proprietário das alocações da sessão
 * @param bytes tamanho lógico em bytes
 * @param nome nome do banco para a mensagem de erro fail-loud
 * @param total soma acumulada dos bytes próprios da abertura
 * @return uint64_t endereço device alinhado a `256 B`
 * @throws std::runtime_error tamanho inválido ou falha de alocação/zeragem HIP
 * @llmdoc Alinha a alocação pelo contrato do prefill grande, roteia por `Host::alocar_sessao` (`alocar_pool_host_unificado`
 *   + `registrar_faixa_externa`) e acumula em `total` para o orçamento da sessão.
 */
inline uint64_t alocar_banco_lote(Host& h,uint64_t bytes,const std::string& nome,uint64_t& total) {
    const uint64_t alinhados=prefill_grande::alinhar_bytes(bytes);
    const uint64_t soma=prefill_grande::somar_bytes(total,alinhados);
    if(!alinhados || alinhados>SIZE_MAX) throw std::runtime_error("invalid batch bank size: "+nome);
    const std::string rotulo="batch allocation "+nome;
    const uint64_t endereco=h.alocar_sessao(alinhados,rotulo.c_str());
    HIPW(hipMemsetAsync(reinterpret_cast<void*>(endereco),0,size_t(alinhados),nullptr));
    total=soma;
    return endereco;
}

/** Fotografia da topologia UMA (`Segment 0` / VRAM dedicada) e da RAM física livre do sistema operacional. */
struct EstadoMemoriaHostUMA {
    bool umaCompacta = false;     ///< verdadeiro quando `Segment 0` / VRAM dedicada `<= 8 GiB` (`Segment 3` / `GTT` compete com o page cache do SO)
    uint64_t ramFisicaTotal = 0;  ///< RAM física total do host em bytes
    uint64_t ramFisicaLivre = 0;  ///< RAM física disponível (`ullAvailPhys` / `MemAvailable`, que inclui Standby / page cache)
};

/**
 * Consulta se o adaptador opera em modo Unified Host Memory (`UMA <= 8 GiB`, ex.: `UMA = 2 GB` + `90%` `Seg 3`/GTT)
 * e quantos bytes de RAM física o sistema operacional dispõe neste instante (`Free + Standby` / `MemAvailable`).
 *
 * @return EstadoMemoriaHostUMA topologia UMA e disponibilidade física do host
 * @llmdoc No Windows NT, `ullAvailPhys` soma páginas `Free + Zeroed + Standby` (onde o `MapViewOfFile` dos `51,20 GB`
 *   da `TabelaPLE` reside). Proteger uma reserva saudável de `ullAvailPhys` ao dimensionar `NivelQuente` e
 *   `ArvorePrefixoRadixHIP` impede que buffers GPU fixados em `Segment 3` expulsem o page cache do arquivo Engram e
 *   acionem compressão/trimming de memória do kernel durante o prefill.
 */
inline EstadoMemoriaHostUMA consultar_estado_ram_e_uma_lote() noexcept {
    EstadoMemoriaHostUMA est{};
#if !defined(__HIP_DEVICE_COMPILE__)
#if defined(_WIN32)
    MEMORYSTATUSEX ms{};
    ms.dwLength = sizeof(ms);
    if (GlobalMemoryStatusEx(&ms) != 0) {
        est.ramFisicaTotal = uint64_t(ms.ullTotalPhys);
        est.ramFisicaLivre = uint64_t(ms.ullAvailPhys);
    }
    try {
        const auto m = megakernel::host_win::medir_memoria_processo(megakernel::host_win::luid_do_dispositivo());
#if defined(MK395_MOTOR_DLL)
        if (m.dxcore_orcamento_local > 0ull && m.dxcore_orcamento_local <= (8ull << 30)) {
            est.umaCompacta = true;
        }
#else
        if (m.total_GPU > 0ull && m.total_GPU <= (8ull << 30)) {
            est.umaCompacta = true;
        }
#endif
    } catch (...) {
    }
#else
    {
        std::ifstream meminfo("/proc/meminfo");
        std::string chave, resto;
        uint64_t kib = 0ull;
        while (meminfo >> chave >> kib) {
            std::getline(meminfo, resto);
            if (chave == "MemTotal:") est.ramFisicaTotal = kib * 1024ull;
            else if (chave == "MemAvailable:") est.ramFisicaLivre = kib * 1024ull;
        }
    }
    size_t vramLivre = 0u, vramTotal = 0u;
    if (hipMemGetInfo(&vramLivre, &vramTotal) == hipSuccess && vramTotal > 0u && vramTotal <= (8ull << 30)) {
        est.umaCompacta = true;
    }
#endif
#endif
    return est;
}

/**
 * Calcula o piso alvo de RAM física livre / Standby List (`ullAvailPhys` / `MemAvailable`) após a abertura completa
 * da sessão em modo `UMA <= 8 GiB`, escalonado pela RAM total instalada (`128 GB`, `64 GB`, `48 GB`).
 *
 * @param ramTotalBytes RAM física total do host em bytes
 * @return uint64_t reserva alvo em bytes para manter o Standby List / page cache livre de thrashing
 * @llmdoc Nunca provoca recusa de abertura: é usado apenas para modular `quenteLinhasAlvo` (acima de `minimo_engram`)
 *   e `slotsRadixAlvo` (acima de `max(2, N)`).
 */
inline uint64_t piso_standby_pos_sessao_uma_bytes(uint64_t ramTotalBytes) noexcept {
    if (ramTotalBytes >= (96ull << 30)) return 10ull << 30;
    if (ramTotalBytes >= (56ull << 30)) return 5ull << 30;
    return 3ull << 30;
}

/**
 * KV preguiçoso: reserva um banco do pool sem memória física; o pool dá memória às páginas que entrega (`mk_comprometer`).
 * @param h host da sessão
 * @param bytes tamanho do banco
 * @return uint64_t endereço base, ou 0 sem memória virtual HIP (quem chama aloca o pool inteiro)
 */
inline uint64_t reservar_banco_lote(Host& h,uint64_t bytes) {
    const uint64_t alinhados=prefill_grande::alinhar_bytes(bytes);
    if(!alinhados || alinhados>SIZE_MAX) return 0;
    return mk_reservar(h.s,alinhados);
}

/** Endereços da lm_head INT8 completa do alvo, de onde saem a base e a cauda da cabeça podada do draft. */
struct CabecaCompletaDraft {
    uint64_t peso=0,escala=0;
};

/**
 * Confere a lm_head completa do alvo no contrato INT8 por canal que a cabeça podada do draft lê.
 * @param plano pesos carregados
 * @return CabecaCompletaDraft endereços do peso e das escalas
 * @throws std::runtime_error: dtype, forma, tamanho ou alinhamento fora do contrato
 * @llmdoc Exige alinhamento de 16 B em `global.lm_head.peso` para as cópias `uint4` da cauda privada.
 */
inline CabecaCompletaDraft conferir_cabeca_completa_draft(const Plano& plano) {
    const auto& peso=plano.bancos.at(plano.exigir("global.lm_head.peso"));
    const auto& escala=plano.bancos.at(plano.exigir("global.lm_head.escala"));
    if(peso.dtype!="I8" || peso.forma!=forma_texto({dimensoes_modelo::VOCABULARIO,dimensoes_modelo::OCULTO}) ||
       peso.bytes<uint64_t(dimensoes_modelo::VOCABULARIO)*dimensoes_modelo::OCULTO ||
       escala.dtype!="F32_ESCALA" || escala.forma!=forma_texto({dimensoes_modelo::VOCABULARIO}) ||
       escala.bytes<uint64_t(dimensoes_modelo::VOCABULARIO)*4)
        throw std::runtime_error("full draft head banks outside the per-channel INT8 contract");
    if(peso.endereco%16!=0) throw std::runtime_error("16 B alignment required for the uint4 copy of the pruned head");
    return {peso.endereco,escala.endereco};
}

/**
 * Prepara a cauda da cabeça podada dos drafts unidos de uma vaga e devolve a função que a refaz a cada prompt.
 * @param cabeca lm_head completa do alvo
 * @param selecao seleção fixa da base, comum às vagas
 * @param pd3 forma dos drafts unidos
 * @param v vínculos da vaga nessa forma
 * @param vocabLogico limite exclusivo dos tokens aceitos no prompt pela cauda (vocab_size do checkpoint)
 * @return std::function<void(const std::vector<int32_t>&)> cauda guiada pelo texto
 * @throws std::runtime_error: bancos fora do contrato ou falha HIP
 * @llmdoc Cópia bit a bit das linhas e escalas da lm_head completa. Cada vaga tem a própria cauda, porque ela depende do
 *   prompt; antes do primeiro prompt, a cauda repete o último ID da seleção.
 */
inline std::function<void(const std::vector<int32_t>&)> preparar_cauda_podada_lote(const CabecaCompletaDraft& cabeca,
    const std::vector<int32_t>& selecao,const FormaLoteHIP& pd3,const VinculosLoteHIP& v,int64_t vocabLogico) {
    const auto endereco=[&](const char* nome)->uint64_t {
        const auto it=std::find_if(pd3.ls.begin(),pd3.ls.end(),[&](const Ligacao& l){return l.nome==nome;});
        if(it==pd3.ls.end()) throw std::runtime_error(std::string("joined drafts without the pruned head bank ")+nome);
        return v.end.at(it->buffer);
    };
    const DestinoCabecaPodada destino{cabeca.peso,cabeca.escala,endereco("global.draft.cabeca_podada.peso"),
                                      endereco("global.draft.cabeca_podada.escala"),
                                      endereco("global.draft.cabeca_podada.mapa")};
    const std::vector<int32_t> mapa(size_t(CAUDA_TEXTO_PODADA),selecao.back());
    HIPW(hipMemcpy(reinterpret_cast<void*>(destino.mapaDestino),mapa.data(),mapa.size()*sizeof(int32_t),hipMemcpyHostToDevice));
    HIPW(hipDeviceSynchronize());
    compactar_cauda_cabeca_podada(destino,uint32_t(CAUDA_TEXTO_PODADA));
    std::printf("draft head=podada3 selection=%zu tail_text=%llu target_head=full%s\n",
        selecao.size(),(unsigned long long)CAUDA_TEXTO_PODADA,marca_sequencia_stderr());
    std::fflush(stdout);
    return montar_cauda_texto_podada(destino,selecao,CAUDA_TEXTO_PODADA,vocabLogico);
}

/**
 * Serve MTP em lote (serve_lote=<N>).
 *
 * @param h host
 * @param o opções lidas
 * @param plano pesos carregados
 * @param cfg configuração do checkpoint
 * @param protocolo transporte das respostas
 * @return int zero depois do EOF e de todos os lotes concluídos
 * @throws std::runtime_error: binding fora do contrato, memória, captura, protocolo ou dispositivo
 * @throws std::exception: montagem, requisição ou fechamento da sessão E3 (só com a NPU)
 * @llmdoc Ordem: bancos de todas as formas de todas as vagas, conjuntos, origem zerada, reserva do prefill grande,
 *   sessão E3 com as fachadas das vagas (só com a NPU), cabeças podadas, bancos do prefixo guardado, banco do
 *   draft-prefill estacionado, arena do draft-prefill de bloco, torre de visão e entrada multimodal e só então o nível
 *   quente (único, dimensionado depois de todos os bancos). Executores, laços e capturas vêm depois dele, e a árvore
 *   Radix por último.
 *   Os bancos do prefixo, a sessão NPU e as fachadas são declarados antes dos executores e dos laços, que os usam, e por
 *   isso são destruídos depois deles. No EOF, com a NPU, conferir_sessao_consumida precede concluir_E3_HOST. A
 *   FronteiraLotePrefill é declarada depois de executores, laços, lote do decode e reserva do prefill grande: numa
 *   exceção ela espera o dono E3 antes de qualquer um deles ser destruído. Uma exceção do protocolo (ou da conclusão de
 *   todas as vagas) sai antes na linha `FALHA-SERVE-HOST origem=lote`, fica registrada na fronteira e só então
 *   desenrola; se o dono E3 continuar impedido no fim do prazo, a fronteira publica `FALHA-FRONTEIRA-E3` com ela e
 *   encerra o processo com o código próprio.
 */
inline int servir_mtp_lote(Host& h,const Opcoes& o,const Plano& plano,const json::Valor& cfg,std::FILE* protocolo) {
    GuardaSessaoPreaquecedorEngramM8B guardaPreaquecedorSessaoM8B;
    const uint32_t N=o.serve_lote;
    // Formas B1 sintetizadas em memória a partir de dimensoes_modelo.h e do Plano.
    std::map<std::string,FormaLoteHIP> formas;
    std::string s1,s4,sd,sp,sd3;
    std::map<uint32_t,std::string> sr;  // r<k>
    std::array<std::string,REDRAFT_LINHAS_MAXIMAS+1> sm;  // redraft-m<M>, M = 1..3
    const auto cabecaCompleta=conferir_cabeca_completa_draft(plano);
    const auto selecaoCabeca=carregar_selecao_cabeca_draft(o.draft_selecao,BASE_CABECA_PODADA);
    auto registrarSint = [&](const std::string& stem, std::vector<Ligacao> ls) -> const std::string {
        FormaLoteHIP f;
        f.stem = stem;
        f.ls = std::move(ls);
        if(!formas.emplace(stem, std::move(f)).second)
            throw std::runtime_error("repeated synthesized shape in the batch: " + stem);
        return stem;
    };
    s1 = registrarSint("decode-m1", sintetizar_forma_alvo_qwen(plano, 1u, o.contexto, CAP_GDN));
    s4 = registrarSint("verify-m4", sintetizar_forma_alvo_qwen(plano, 4u, o.contexto, CAP_GDN));
    sd = registrarSint("draft-passo-m1", sintetizar_forma_draft_m1_qwen(plano, o.contexto));
    sp = registrarSint("publicar-m4", sintetizar_forma_publicar_qwen(plano));
    sd3 = registrarSint("draft-passo-m1x3-podada",
                        sintetizar_forma_draft_unido_qwen(plano, o.contexto, CAUDA_TEXTO_PODADA, 0u));
    // Com duas vagas ou mais, o re-draft vai avulso.
    const bool variasVagas = N >= 2u;
    if(!variasVagas) for(uint32_t k = 1u; k <= 3u; ++k)
        sr[k] = registrarSint("draft-passo-m1x3-r" + std::to_string(k),
                              sintetizar_forma_draft_unido_qwen(plano, o.contexto, CAUDA_TEXTO_PODADA, k));
    for(uint32_t m = 1u; m <= REDRAFT_LINHAS_MAXIMAS; ++m)
        sm[m] = registrarSint("redraft-m" + std::to_string(m), sintetizar_forma_redraft_qwen(plano, o.contexto, m));
    std::printf("serve lote native_shapes=%zu contexto=%u cap=%d vocab_podado=%llu\n",
                formas.size(), o.contexto, CAP_GDN, (unsigned long long)(BASE_CABECA_PODADA+CAUDA_TEXTO_PODADA));
    const auto& F1=formas.at(s1);const auto& F4=formas.at(s4);const auto& Fd=formas.at(sd);
    const auto& Fp=formas.at(sp);const auto& Fd3=formas.at(sd3);
    // Conjuntos: um lançamento para todas as vagas e, no B4, também para cada par e cada trinca.
    std::map<std::string,FormaLoteHIP> programasJ4;
    std::map<std::pair<uint32_t,std::string>,FormaLoteHIP> programasSub;
    const bool kvFp8 = o.kv_fp8;
    if(variasVagas) {
        for(const auto& nome : {s4, sp, sd3}) {
            FormaLoteHIP progN;
            progN.stem = nome + "-j" + std::to_string(N);
            progN.ls = sintetizar_juxtaposta_de_b1(formas.at(nome).ls, N);
            programasJ4.emplace(nome, std::move(progN));
            if(N == 4u) for(const uint32_t n : {2u, 3u}) {
                FormaLoteHIP progSub;
                progSub.stem = nome + "-j" + std::to_string(n);
                progSub.ls = sintetizar_juxtaposta_de_b1(formas.at(nome).ls, n);
                programasSub.emplace(std::make_pair(n, nome), std::move(progSub));
            }
        }
    }
    const auto b1=achar_buffers_serve(F1.ls,1),b4=achar_buffers_serve(F4.ls,4);
    if(!b1.engram() || !b4.engram()) throw std::runtime_error("MTP requires a complete Engram in both target shapes");
    // Linhas de que o nível quente precisa: as do maior bloco do prefill e as das tabelas de todas as vagas num passo.
    constexpr uint64_t RESERVA_ENGRAM=2ull<<30;
    constexpr uint64_t TOKENS_PASSO_VAGA=8;  // âncora e sete propostas, o maior passo do decode
    const uint64_t minimo_engram=uint64_t(ENGRAM_CABECAS)*(uint64_t(o.prefill_pedaco_M8B)+uint64_t(N)*TOKENS_PASSO_VAGA);
    const auto estadoPar=[](const std::vector<Ligacao>& ls,const Ligacao& l)->const Ligacao* {
        const auto par=std::find_if(ls.begin(),ls.end(),[&](const Ligacao& d){return d.nome==l.nome;});
        if(par==ls.end() || par->categoria!="estado" || par->tipo!=l.tipo || par->elementos!=l.elementos ||
           par->bytes!=l.bytes || par->imutavel!=l.imutavel)
            return nullptr;
        return &*par;
    };
    const size_t estadosDraft=size_t(std::count_if(Fd.ls.begin(),Fd.ls.end(),[](const Ligacao& l){return l.categoria=="estado";}));
    // Os `temporario` das formas que os executores dedicados substituem ficam num rascunho único; os estados, as
    // entradas, as saídas e os ponteiros de ponte entre fases continuam em bancos próprios.
    const auto ehTemporarioReciclavel = [&](const std::string& stemNome, const Ligacao& l) -> bool {
        if(std::find(sm.begin(), sm.end(), stemNome) != sm.end()) return false;
        if(!l.proprio || l.categoria != "temporario" || l.bytes < 256u) return false;
        if(l.nome == "global.hyper_connection_mixer.hyper_input" || l.nome == "L01.ple.conv.entrada" ||
           l.nome == "global.argmax" || l.nome == "mtp.tokens" || l.nome == "mtp.num_bonus" ||
           l.nome == "mtp.proximo_token" || l.nome == "global.draft.d1" || l.nome == "global.draft.d2" ||
           l.nome == "global.draft.d3")
            return false;
        return true;
    };
    uint64_t maxBytesTempInativo = 0u;
    uint64_t bytesTempInativoPoupados = 0u;
    for(const auto& [stemNome, fForma] : formas) {
        for(const auto& l : fForma.ls) {
            if(ehTemporarioReciclavel(stemNome, l)) {
                maxBytesTempInativo = std::max(maxBytesTempInativo, l.bytes);
                bytesTempInativoPoupados += uint64_t(N) * prefill_grande::alinhar_bytes(l.bytes);
            }
        }
    }
    const uint64_t tetoOrcamentoBytes = orcamento_sessao_gpu_lote_bytes(o);
    uint64_t usadoGpuBaseSessao = 0ull;
    uint64_t livrePoolBaseSessao = 0ull;
    bool temBaseGpuSessao = false;
    bool temBasePoolSessao = false;
    if(tetoOrcamentoBytes > 0ull) {
        uint64_t livreBase = 0ull, totalBase = 0ull;
        bool viaDXBase = false;
        if(engram::consultar_folga_gpu_real(livreBase, totalBase, viaDXBase) && totalBase >= livreBase) {
#if defined(_WIN32)
            usadoGpuBaseSessao = totalBase - livreBase;
            temBaseGpuSessao = true;
#else
            if(totalBase > (2ull << 30)) {
                usadoGpuBaseSessao = totalBase - livreBase;
                temBaseGpuSessao = true;
            }
#endif
        }
        livrePoolBaseSessao = consultar_livre_pool_host_unificado();
        temBasePoolSessao = true;
    }
    uint64_t bytes_proprios=0,escalaEngramLote=0;
    uint64_t scratchTempInativo = 0u;
    if(maxBytesTempInativo > 0u) {
        scratchTempInativo = alocar_banco_lote(h, maxBytesTempInativo, "scratch.temporario_inativo", bytes_proprios);
        const uint64_t alocadoAlinhado = prefill_grande::alinhar_bytes(maxBytesTempInativo);
        const uint64_t liquidoPoupado = (bytesTempInativoPoupados > alocadoAlinhado)
            ? (bytesTempInativoPoupados - alocadoAlinhado)
            : 0u;
        std::printf("serve lote scratch_temporario_inativo_mb=%.2f vram_poupada_mb=%.2f\n",
                    double(alocadoAlinhado) / (1024.0 * 1024.0), double(liquidoPoupado) / (1024.0 * 1024.0));
    }
    // Reserva a arena M8B e instancia a sessão NPU E3 (BOs XRT) ANTES do dimensionamento do pool KV da QSA e do Engram,
    // garantindo que os BOs XRT já estejam descontados da folga real em hosts de 48/64/96 GiB.
    ReservaPrefillGrandeHIP reservaGrande(h,o);
    const auto plugE3=criar_plug_prefill_E3(h,o,plano,reservaGrande);
    std::unique_ptr<SessaoNPULote> sessaoNPU;
    std::vector<std::unique_ptr<PlugPrefillE3Vaga>> fachadasNPU;
    if(plugE3) {
        sessaoNPU=std::make_unique<SessaoNPULote>(*plugE3);
        for(uint32_t k=0;k<N;++k) fachadasNPU.push_back(std::make_unique<PlugPrefillE3Vaga>(*sessaoNPU,k));
        std::printf("serve lote NPU session=open_single vagas=%u\n",N);
    }
    // Reancora a linha de base de `orcamento_gpu_mb` APÓS `criar_plug_prefill_E3` para que os BOs XRT `host_only` da NPU
    // (governados separadamente por `orcamento_ram_gb`) descontem da RAM física livre sem jamais serem cobrados como
    // memória GPU da sessão quando `consultar_folga_gpu_real` / `consultar_livre_pool_host_unificado` batem em `ullAvailPhys`/`MemAvailable`.
    const uint64_t bytesGpuAtePosNPU = bytes_proprios + uint64_t(reservaGrande.bytes);
    if (tetoOrcamentoBytes > 0ull) {
        uint64_t livrePosNPU = 0, totalPosNPU = 0;
        bool viaDXPosNPU = false;
        temBaseGpuSessao = false;
        if (engram::consultar_folga_gpu_real(livrePosNPU, totalPosNPU, viaDXPosNPU) && totalPosNPU >= livrePosNPU) {
#if defined(_WIN32)
            if (viaDXPosNPU) {
                usadoGpuBaseSessao = totalPosNPU - livrePosNPU;
                temBaseGpuSessao = true;
            }
#else
            if (totalPosNPU > (2ull << 30)) {
                usadoGpuBaseSessao = totalPosNPU - livrePosNPU;
                temBaseGpuSessao = true;
            }
#endif
        }
        livrePoolBaseSessao = consultar_livre_pool_host_unificado();
        temBasePoolSessao = true;
    }
    // Bancos físicos do pool paginado de KV da QSA, comum às vagas.
    const auto ehKvPoolQSA = [](const std::string& nome) -> bool {
        return termina_com(nome, ".k_cache") || termina_com(nome, ".v_cache") ||
               termina_com(nome, ".compressed_key_cache");
    };
    const auto bytesBancoPoolQSA = [&](const std::string& nome, uint32_t paginas) -> uint64_t {
        if (termina_com(nome, ".k_cache") || termina_com(nome, ".v_cache")) {
            return kvFp8
                ? f3_qsahc::kv_fp8_bytes_totais_banco(paginas)
                : (uint64_t(paginas) * 16ull * uint64_t(dimensoes_modelo::ATENCAO_DIM_KV) * 2ull);
        }
        if (termina_com(nome, ".compressed_key_cache"))
            return uint64_t(paginas) * 4ull * uint64_t(dimensoes_modelo::INDEXADOR_DIM_CABECA) * 2ull;
        return 0ull;
    };
    std::unique_ptr<megakernel::host_win::GerenciadorPoolPaginasQSA> poolPaginasQSA;
    std::map<std::string, uint64_t> bancosPoolKV;
    uint32_t paginasPoolQSA = 0u;
    {
        const uint64_t paginasPorVaga = uint64_t(o.contexto) / 16ull;
        const uint64_t desejadas = uint64_t(N) * paginasPorVaga;
        const uint64_t bytesPorPag = megakernel::host_win::GerenciadorPoolPaginasQSA::bytes_por_pagina_modelo(kvFp8);
        const uint64_t bytesPorPagBf16 = megakernel::host_win::GerenciadorPoolPaginasQSA::bytes_por_pagina_modelo(false);
        if (o.lote_kv_paginas && tetoOrcamentoBytes == 0ull) {
            // Antes de alocar o pool, a mesma folga que dimensionar_nivel_quente vai exigir com ele já alocado: o que não
            // passa aqui não passaria lá, então nada que abre hoje é recusado. Sem leitura da memória, quem recusa é ele.
            const uint64_t precisa = RESERVA_ENGRAM + minimo_engram * uint64_t(ENGRAM_LARGURA) +
                                     uint64_t(o.lote_kv_paginas) * bytesPorPag;
            uint64_t livre = 0, total = 0;
            bool viaDX = false;
            const bool temFolga = engram::consultar_folga_gpu_real(livre, total, viaDX);
#if defined(_WIN32)
            if (temFolga && precisa > livre)
                throw std::runtime_error(engram::mensagem_falta_memoria(precisa, livre));
#else
            const uint64_t livrePool = consultar_livre_pool_host_unificado();
            const uint64_t livreEfetivo = temFolga ? std::max<uint64_t>(livre, livrePool) : livrePool;
            if (precisa > livreEfetivo)
                throw std::runtime_error(engram::mensagem_falta_memoria(precisa, livreEfetivo));
#endif
            paginasPoolQSA = o.lote_kv_paginas;
        } else {
            uint64_t livreGpu = 0, totalGpu = 0;
            bool viaDX = false;
            const bool infoOk = engram::consultar_folga_gpu_real(livreGpu, totalGpu, viaDX);
            // DFlash2 (`~420 + 12*N MiB`) e slots Radix (`<= 900 MiB`, ajustáveis pela sobra) são alocados DEPOIS de
            // `dimensionar_nivel_quente` e já saem de `RESERVA_ENGRAM` (`2048 MiB`); não cobrá-los em duplicidade aqui.
            const uint64_t fixosSemQuente =
                (750ull << 20)                                          // draft_bloco + resíduo draft + triagem lm_head + Delta-E8M0
                + uint64_t(N) * (320ull << 20)                          // recorrentes + guarda prefixo por vaga
                + (o.torre_visao.empty() ? 0ull : (1400ull << 20))      // torre de visão
                + (256ull << 20);                                       // margem física pré-Engram (além dos 2 GiB pós-Engram)
            // No Windows com DXCore ativo (viaDX == true), confiar diretamente em `livreGpu` (`Seg 0 + Seg 3` WDDM),
            // sem estrangular pelo teto artificial `hipLivre / 2`; `tetoHip` fica restrito ao fallback sem DXCore.
            // No Linux (`UMA = 2 GB` + `90%` GTT), `consultar_livre_pool_host_unificado()` soma a folga real do GTT
            // limitada por `MemAvailable` à VRAM acima da reserva, evitando subestimação pelo `hipMemGetInfo` cru.
#if defined(_WIN32)
            size_t hipLivre = 0, hipTotal = 0;
            const bool hipOk = (hipMemGetInfo(&hipLivre, &hipTotal) == hipSuccess);
            const uint64_t tetoHip = hipOk ? uint64_t(hipLivre) / 2ull + RESERVA_ENGRAM : 0ull;
            uint64_t livre = (infoOk && viaDX)
                ? livreGpu
                : ((infoOk && hipOk) ? std::min<uint64_t>(livreGpu, tetoHip) : (infoOk ? livreGpu : tetoHip));
#else
            const uint64_t livrePool = consultar_livre_pool_host_unificado();
            uint64_t livre = livrePool;
#endif
            if (tetoOrcamentoBytes > 0ull) {
                if (temBaseGpuSessao && infoOk && totalGpu >= livreGpu) {
                    const uint64_t usadoAtual = totalGpu - livreGpu;
                    const uint64_t deltaPosNPU = (usadoAtual > usadoGpuBaseSessao) ? (usadoAtual - usadoGpuBaseSessao) : 0ull;
                    const uint64_t alocadoSessao = bytesGpuAtePosNPU + deltaPosNPU;
                    const uint64_t livreOrc = (tetoOrcamentoBytes > alocadoSessao) ? (tetoOrcamentoBytes - alocadoSessao) : 0ull;
                    livre = std::min<uint64_t>(livre, livreOrc);
                } else {
                    uint64_t alocadoAprox = bytes_proprios + uint64_t(reservaGrande.bytes);
#if !defined(_WIN32)
                    if (temBasePoolSessao && livrePoolBaseSessao > livrePool) {
                        alocadoAprox = std::max<uint64_t>(alocadoAprox, bytesGpuAtePosNPU + (livrePoolBaseSessao - livrePool));
                    }
#endif
                    const uint64_t livreOrc = (tetoOrcamentoBytes > alocadoAprox) ? (tetoOrcamentoBytes - alocadoAprox) : 0ull;
                    livre = std::min<uint64_t>(livre, livreOrc);
                }
            }
            if (o.lote_kv_paginas) {
                const uint64_t precisa =
                    RESERVA_ENGRAM + fixosSemQuente + minimo_engram * uint64_t(ENGRAM_LARGURA) +
                    uint64_t(o.lote_kv_paginas) * bytesPorPag;
                if (precisa > livre) {
                    throw std::runtime_error(engram::mensagem_falta_memoria(precisa, livre));
                }
                paginasPoolQSA = o.lote_kv_paginas;
            } else {
                const uint64_t util = livre > RESERVA_ENGRAM ? livre - RESERVA_ENGRAM : 0ull;
                const auto paginasCom = [&](uint64_t linhasQuente) -> uint64_t {
                    const uint64_t fixos = fixosSemQuente + linhasQuente * uint64_t(ENGRAM_LARGURA);
                    return util > fixos ? (util - fixos) / bytesPorPag : 0ull;
                };
                // O nível quente cede antes de o pool ficar menor que o contexto de uma vaga.
                uint64_t cabem = paginasCom(o.quente_linhas);
                if (cabem < paginasPorVaga) {
                    if (paginasCom(minimo_engram) < paginasPorVaga)
                        throw std::runtime_error(engram::mensagem_falta_memoria(
                            RESERVA_ENGRAM + fixosSemQuente + minimo_engram * uint64_t(ENGRAM_LARGURA) + paginasPorVaga * bytesPorPag,
                            livre));
                    cabem = paginasPorVaga;
                }
                paginasPoolQSA = uint32_t(std::min<uint64_t>(std::min<uint64_t>(desejadas, cabem), 262143ull));
            }
        }
        poolPaginasQSA = std::make_unique<megakernel::host_win::GerenciadorPoolPaginasQSA>(N, o.contexto, paginasPoolQSA);
        // kv_preguicoso=1: os bancos só reservam endereços e a memória segue as páginas entregues; sem memória virtual HIP
        // (o primeiro banco não reserva), o pool sai inteiro e coalescido, como sem a opção
        bool preguicoso = o.kv_preguicoso;
        std::vector<std::string> nomesPoolKV;
        std::vector<uint64_t> tamanhosPoolKV;
        auto coletarBancoPool = [&](const Ligacao& l) {
            if (l.categoria != "estado" || !ehKvPoolQSA(l.nome) || bancosPoolKV.count(l.nome)) return;
            const uint64_t bytesBanco = bytesBancoPoolQSA(l.nome, paginasPoolQSA);
            bancosPoolKV.emplace(l.nome, 0ull);
            nomesPoolKV.push_back(l.nome);
            tamanhosPoolKV.push_back(bytesBanco);
        };
        for (const auto& l : F1.ls) coletarBancoPool(l);
        for (const auto& l : Fd.ls) coletarBancoPool(l);
        if (!tamanhosPoolKV.empty()) {
            std::vector<uint64_t> endPoolKV;
            for (size_t idxKV = 0u; preguicoso && idxKV < tamanhosPoolKV.size(); ++idxKV) {
                const uint64_t endReservado = reservar_banco_lote(h, tamanhosPoolKV[idxKV]);
                if (!endReservado) {
                    if (idxKV) throw std::runtime_error("kv_preguicoso: reservation failed after the first bank: " + std::string(mk_erro(h.s)));
                    std::printf("serve lote kv_preguicoso unavailable (%s): pool allocated whole\n", mk_erro(h.s));
                    preguicoso = false;
                } else {
                    endPoolKV.push_back(endReservado);
                }
            }
            if (!preguicoso) {
                uint64_t bytesFisicosPoolKV = 0ull;
                endPoolKV = h.alocar_lote_sessao_coalescido(tamanhosPoolKV, "pool_kv_qsa_coalescido", &bytesFisicosPoolKV);
                bytes_proprios += bytesFisicosPoolKV;
            }
            for (size_t idxKV = 0u; idxKV < nomesPoolKV.size(); ++idxKV) {
                const std::string& nomeKV = nomesPoolKV[idxKV];
                const uint64_t endBanco = endPoolKV[idxKV];
                bancosPoolKV[nomeKV] = endBanco;
                megakernel::host_win::BancoPoolQSA desc{};
                desc.endereco = endBanco;
                if (termina_com(nomeKV, ".k_cache") || termina_com(nomeKV, ".v_cache")) {
                    if (kvFp8) {
                        desc.bytesPorPagina = 16ull * uint64_t(dimensoes_modelo::ATENCAO_DIM_KV);
                        desc.offsetEscala = f3_qsahc::kv_fp8_offset_escala_banco(paginasPoolQSA);
                        desc.bytesEscalaPorPagina = 16ull * uint64_t(dimensoes_modelo::ATENCAO_CABECAS_KV) * sizeof(float);
                    } else {
                        desc.bytesPorPagina = 16ull * uint64_t(dimensoes_modelo::ATENCAO_DIM_KV) * 2ull;
                    }
                } else {
                    desc.bytesPorPagina = 4ull * uint64_t(dimensoes_modelo::INDEXADOR_DIM_CABECA) * 2ull;
                }
                poolPaginasQSA->registrar_banco_kv(desc);
            }
        }
        if (preguicoso) poolPaginasQSA->usar_preguicoso([&h](uint64_t endereco, uint64_t bytes) {
            if (mk_comprometer(h.s, endereco, bytes)) throw std::runtime_error(std::string("KV commit: ") + mk_erro(h.s));
        });
        const double gibPool = double(uint64_t(paginasPoolQSA) * bytesPorPag) / 1073741824.0;
        const double gibPrivado = double(desejadas * bytesPorPagBf16) / 1073741824.0;
        std::printf("serve lote kv_cache=%s pool_kv_qsa pages=%u/%llu (%.2f GiB vs %.2f GiB private_bf16, saved=%.2f GiB) lazy=%d committed=%u\n",
                    kvFp8 ? "fp8" : "bf16", paginasPoolQSA, (unsigned long long)desejadas, gibPool, gibPrivado,
                    std::max(0.0, gibPrivado - gibPool), int(preguicoso), poolPaginasQSA->paginas_comprometidas());
    }
    std::vector<SequenciaLoteHIP> seqs(N);
    uint64_t bytesAnelRawPoupados = 0u;
    const auto ehRawKeyCache = [](const std::string& nome) -> bool {
        return termina_com(nome, ".raw_key_cache");
    };
    const auto bytesAlocacaoEstado = [&](const Ligacao& l) -> uint64_t {
        if (l.categoria == "estado" && ehRawKeyCache(l.nome) && l.bytes > dimensoes_modelo::QSA_ANEL_RAW_BYTES) {
            bytesAnelRawPoupados += prefill_grande::alinhar_bytes(l.bytes) -
                                    prefill_grande::alinhar_bytes(dimensoes_modelo::QSA_ANEL_RAW_BYTES);
            return dimensoes_modelo::QSA_ANEL_RAW_BYTES;
        }
        return l.bytes;
    };
    // Bancos de cada sequência.
    for(uint32_t k=0;k<N;++k) {
        auto& q=seqs[k];
        q.seq=k;
        for(const auto& [stem,f]:formas) q.v[stem]={std::vector<uint64_t>(f.ls.size(),0)};
        const auto ligar=[&](const std::string& stem,const Ligacao& l,uint64_t endereco) {
            if(!endereco) throw std::runtime_error("batch binding without a bank: "+l.nome);
            if (termina_com(l.nome, ".qsa.tabela")) {
                poolPaginasQSA->registrar_tabela_device(k, endereco);
            }
            q.v[stem].end[l.buffer]=endereco;
        };
        const auto peso=[&](const Ligacao& l) { return plano.bancos.at(size_t(l.banco_plano)).endereco; };
        std::map<std::string,uint64_t> estadosAlvo;
        for(const auto* stem:{&s1,&s4}) for(const auto& l:formas.at(*stem).ls) {
            if(l.nome=="global.engram.nivel_quente") continue;
            uint64_t e=0;
            if(!l.proprio) e=peso(l);
            else if(N==4 && l.nome=="global.engram.escala") {
                if(l.categoria!="entrada" || l.tipo!=1 || l.elementos!=1)
                    throw std::runtime_error("shared Engram scale outside F32[1]");
                if(!escalaEngramLote) escalaEngramLote=alocar_banco_lote(h,l.bytes,l.nome,bytes_proprios);
                e=escalaEngramLote;
            } else if(l.categoria=="estado" && bancosPoolKV.count(l.nome)) {
                e=bancosPoolKV.at(l.nome);
                estadosAlvo.emplace(l.nome,e);
            } else if(l.categoria=="estado" && estadosAlvo.count(l.nome)) {
                if(!estadoPar(F1.ls,l)) throw std::runtime_error("incompatible M1/M4 target state: "+l.nome);
                e=estadosAlvo.at(l.nome);
            } else if(scratchTempInativo && ehTemporarioReciclavel(*stem, l)) {
                e=scratchTempInativo;
            } else {
                e=alocar_banco_lote(h,bytesAlocacaoEstado(l),l.nome,bytes_proprios);
                if(l.categoria=="estado") estadosAlvo.emplace(l.nome,e);
            }
            ligar(*stem,l,e);
        }
        for(const auto& l:Fd.ls) {
            const uint64_t eFd = !l.proprio
                ? peso(l)
                : ((l.categoria=="estado" && bancosPoolKV.count(l.nome))
                       ? bancosPoolKV.at(l.nome)
                       : ((scratchTempInativo && ehTemporarioReciclavel(sd, l))
                              ? scratchTempInativo
                              : alocar_banco_lote(h,bytesAlocacaoEstado(l),l.nome,bytes_proprios)));
            ligar(sd,l,eFd);
        }
        const auto comoDraft=[&](const std::string& stem,const char* rotulo,
                                 const std::function<uint64_t(const Ligacao&)>& especial) {
            size_t compartilhados=0;
            for(const auto& l:formas.at(stem).ls) {
                uint64_t e=especial ? especial(l) : 0;
                if(e) {}
                else if(l.categoria=="estado") {
                    const Ligacao* par=estadoPar(Fd.ls,l);
                    if(!par) throw std::runtime_error(std::string("state ")+rotulo+" without an exact pair in draft M1: "+l.nome);
                    e=q.v[sd].end.at(par->buffer);++compartilhados;
                } else if(!l.proprio) e=peso(l);
                else if(scratchTempInativo && ehTemporarioReciclavel(stem, l)) e=scratchTempInativo;
                else e=alocar_banco_lote(h,l.bytes,l.nome,bytes_proprios);
                ligar(stem,l,e);
            }
            return compartilhados;
        };
        for(uint32_t m=1u;m<=REDRAFT_LINHAS_MAXIMAS;++m)
            if(comoDraft(sm[m],"redraft",nullptr)!=4) throw std::runtime_error("redraft does not share exactly four QSA caches");
        if(comoDraft(sd3,"of the joined drafts",nullptr)!=estadosDraft)
            throw std::runtime_error("joined drafts do not share the draft M1 state set");
        const auto hv=std::find_if(F4.ls.begin(),F4.ls.end(),[](const Ligacao& l){return l.nome=="global.hyper_connection_mixer.hyper_input";});
        if(hv==F4.ls.end() || hv->tipo!=1 || hv->elementos!=4ull*REDRAFT_LARGURA_HIDDEN)
            throw std::runtime_error("verify without the F32[4,10240] hidden that the fused re-draft reads");
        const uint64_t hiddenVerify=q.v[s4].end.at(hv->buffer),bytesLinha=uint64_t(REDRAFT_LARGURA_HIDDEN)*sizeof(float);
        for(const auto& [r,stem]:sr) {
            size_t linhas=0,podados=0;
            const auto especial=[&,r=r](const Ligacao& l)->uint64_t {
                if(l.nome.rfind("global.draft.cabeca_podada.",0)==0) {
                    const auto par=std::find_if(Fd3.ls.begin(),Fd3.ls.end(),[&](const Ligacao& d){return d.nome==l.nome;});
                    if(par==Fd3.ls.end() || par->categoria!=l.categoria || par->tipo!=l.tipo || par->elementos!=l.elementos)
                        throw std::runtime_error("pruned head of the fused re-draft without a pair in draft-passo-m1x3: "+l.nome);
                    ++podados;return q.v[sd3].end.at(par->buffer);
                }
                if(l.nome=="global.redraft.hyper_input" || l.nome=="global.hyper_connection_mixer.hyper_input") {
                    const bool residuo=l.nome=="global.redraft.hyper_input";
                    if(l.categoria!="entrada" || !l.imutavel || l.tipo!=1 ||
                       l.elementos!=(residuo ? uint64_t(r) : 1ull)*REDRAFT_LARGURA_HIDDEN)
                        throw std::runtime_error("verify line binding outside the contract: "+l.nome);
                    ++linhas;return hiddenVerify+(residuo ? 0 : uint64_t(r)*bytesLinha);
                }
                return 0;
            };
            if(comoDraft(stem,"of the joined drafts with re-draft",especial)!=estadosDraft || linhas!=2 || (podados && podados!=3))
                throw std::runtime_error("joined drafts with re-draft without the verify lines, the draft M1 states or the pruned head");
        }
        for(const auto& l:Fp.ls) {
            const auto it=std::find_if(F4.ls.begin(),F4.ls.end(),[&](const Ligacao& v){return v.nome==l.nome;});
            if(it==F4.ls.end() || it->tipo!=l.tipo || it->elementos!=l.elementos || l.categoria=="peso")
                throw std::runtime_error("publisher without a compatible verify buffer: "+l.nome);
            ligar(sp,l,q.v[s4].end.at(it->buffer));
        }
    }
    if(bytesAnelRawPoupados > 0u) {
        std::printf("serve lote ring_raw_qsa_tokens=%d vram_poupada_mb=%.2f\n",
                    dimensoes_modelo::QSA_ANEL_RAW_TOKENS,
                    double(bytesAnelRawPoupados) / (1024.0 * 1024.0));
    }
    // Programas justapostos: cada buffer no banco da sequência dona (vista pelo B1).
    struct ConjuntoHIP { std::string stem; FormaLoteHIP f; VinculosLoteHIP v; std::vector<VistaB1> vistas;
                         std::unique_ptr<ExecutorServe> ex; std::function<void()> capturar; };
    std::vector<ConjuntoHIP> conjuntos;
    for(const auto& [stem,f]:formas) {
        if(!programasJ4.count(stem)) continue;
        ConjuntoHIP c;
        c.stem=stem;
        c.f=std::move(programasJ4.at(stem));
        std::vector<uint32_t> todas(N);
        for(uint32_t k=0;k<N;++k) todas[k]=k;
        c.v=ligar_conjunto_lote(c.f.ls,f.ls,stem,todas,seqs,N,c.vistas);
        std::printf("serve lote program_juxtaposed=%s buffers=%zu sequences=%u\n",stem.c_str(),c.f.ls.size(),N);
        conjuntos.push_back(std::move(c));
    }
    // Um conjunto por par e por trinca de vagas.
    struct SubconjuntoHIP { std::string stem; const FormaLoteHIP* f=nullptr; std::vector<uint32_t> vagas; VinculosLoteHIP v;
                            std::vector<VistaB1> vistas; std::unique_ptr<ExecutorServe> ex; std::function<void()> capturar; };
    std::vector<SubconjuntoHIP> subconjuntos;
    for(const auto& [chave,programa]:programasSub) {
        for(const auto& vagas:subconjuntos_de_vagas(N,chave.first)) {
        SubconjuntoHIP s;
        s.stem=chave.second;s.f=&programa;s.vagas=vagas;
        s.v=ligar_conjunto_lote(programa.ls,formas.at(s.stem).ls,s.stem,vagas,seqs,N,s.vistas);
        std::printf("serve lote program_subset=%s-j%u vagas=%s buffers=%zu\n",s.stem.c_str(),chave.first,
                    rotulo_vagas(vagas).c_str(),programa.ls.size());
        subconjuntos.push_back(std::move(s));
    }
    }
    size_t zeros_bytes=0;
    for(const auto& [stem,f]:formas) for(const auto& l:f.ls) if(l.categoria=="estado") {
        if(ehKvPoolQSA(l.nome)) continue;
        const uint64_t b = (ehRawKeyCache(l.nome) && l.bytes > dimensoes_modelo::QSA_ANEL_RAW_BYTES)
            ? dimensoes_modelo::QSA_ANEL_RAW_BYTES : l.bytes;
        zeros_bytes=std::max<size_t>(zeros_bytes,size_t(prefill_grande::alinhar_bytes(b)));
    }
    const void* zeros=zeros_bytes ? reinterpret_cast<const void*>(h.copiar(nullptr,zeros_bytes)) : nullptr;
    HIPW(hipDeviceSynchronize());
    const int64_t vocab=cfg["vocab_size"].inteiro(),eos=cfg["eos_token_id"].inteiro();
    for(auto& q:seqs) {
        sequencia_lote_stderr=int(q.seq);
        q.cabecaTexto=preparar_cauda_podada_lote(cabecaCompleta,selecaoCabeca,Fd3,q.v.at(sd3),vocab);
    }
    sequencia_lote_stderr=-1;
    // Banco do prefixo guardado de cada vaga (antes do nível quente).
    GuardaPrefixoHIP::BancoEspera esperaPrefixo;
    std::vector<std::unique_ptr<GuardaPrefixoHIP>> guardasPrefixo;
    for(auto& q:seqs) guardasPrefixo.push_back(std::make_unique<GuardaPrefixoHIP>(h,F1.ls,q.v.at(s1).end,esperaPrefixo));
    // Banco do draft-prefill estacionado, comum às vagas. O protocolo libera o estacionamento só para a vaga sozinha e
    // adia só as últimas linhas que cabem nele (planoTexto.estacionamento_sozinha; ServeLoteJustaposto::atender_prompt).
    reservaGrande.reservar_residuo_draft(h,o.contexto,o.prefill_pedaco_M8B);
    // Draft-prefill de bloco: uma arena e um par de eventos para as N vagas, antes do nível quente.
    ReservaDraftPrefillBlocoHIP reservaDraftBloco;
    reservaDraftBloco.reservar(h.s,o.prefill_pedaco_M8B,segmentos_draft_prefill(
        o.prefill_pedaco_M8B,reservaGrande.residuosDraftEstacionado.size()));
    // VISAO-PREFILL: torre de visão comum às vagas, carregada do shard próprio nesta troca e com a memória da maior
    // chamada (imagem_linhas_max) reservada aqui, e os bancos da entrada multimodal de cada vaga, antes do nível quente:
    // sem espaço, a troca falha na abertura.
    std::unique_ptr<TorreVisaoServe> torreVisao;
    std::function<std::string(const std::vector<std::array<uint32_t,3>>&)> motivoRecusaTorreVisao;
    std::vector<std::unique_ptr<PublicadorMultimodalHIP>> publicadoresMultimodal;
    if(o.imagem_linhas_max) {
        auto resTorre=criar_torre_visao_serve_hip(o.torre_visao,o.imagem_linhas_max);
        torreVisao=std::move(resTorre.torre);
        motivoRecusaTorreVisao=std::move(resTorre.motivo_recusa);
        for(uint32_t k=0;k<N;++k) publicadoresMultimodal.push_back(
            std::make_unique<PublicadorMultimodalHIP>(h.s,o.contexto,o.imagem_linhas_max,*torreVisao));
    }
    const megakernel::host_win::BancoDeltaE8M0SessaoHIP bancoDeltaE8M0(plano);
    engram::TabelaPLE tabela(o.pesos);
    preaquecedor_engram_sessao_m8b().iniciar_sessao(tabela);
    const uint64_t bytesTabelaPLE = tabela.linhas() * uint64_t(ENGRAM_LARGURA);
    uint64_t quenteLinhasAlvo = o.quente_linhas;
    {
        const EstadoMemoriaHostUMA estUMA = consultar_estado_ram_e_uma_lote();
        if (estUMA.umaCompacta && estUMA.ramFisicaLivre > 0ull) {
            const uint64_t pisoStandby = piso_standby_pos_sessao_uma_bytes(estUMA.ramFisicaTotal);
            const uint64_t orcamentoPosQuente =
                (o.dflash2_pesos.empty() ? (512ull << 20) : (1280ull << 20)) + (512ull << 20);
            const uint64_t reservaAlvoPreQuente = pisoStandby + orcamentoPosQuente;
            if (estUMA.ramFisicaLivre < bytesTabelaPLE + reservaAlvoPreQuente) {
                const uint64_t pisoLinhasUMA = std::min<uint64_t>(
                    quenteLinhasAlvo, std::max<uint64_t>(minimo_engram, 1048576ull));
                const uint64_t bytesAcimaReserva = (estUMA.ramFisicaLivre > reservaAlvoPreQuente)
                    ? (estUMA.ramFisicaLivre - reservaAlvoPreQuente)
                    : 0ull;
                const uint64_t linhasPelaRAM = std::max<uint64_t>(
                    pisoLinhasUMA, bytesAcimaReserva / uint64_t(ENGRAM_LARGURA));
                if (linhasPelaRAM < quenteLinhasAlvo) {
                    std::printf("serve lote engram_uma_standby_guard=yes avail_ram_gib=%.2f ple_table_gib=%.2f "
                                "target_standby_gib=%.2f hot_rows_clamped=%llu->%llu\n",
                                double(estUMA.ramFisicaLivre) / 1073741824.0,
                                double(bytesTabelaPLE) / 1073741824.0,
                                double(pisoStandby) / 1073741824.0,
                                (unsigned long long)quenteLinhasAlvo,
                                (unsigned long long)linhasPelaRAM);
                    quenteLinhasAlvo = linhasPelaRAM;
                }
            }
        }
    }
    if (tetoOrcamentoBytes > 0ull) {
        uint64_t folgaOrc = 0ull;
        uint64_t livreAntesQuente = 0, totalAntesQuente = 0;
        bool viaDXQuente = false;
        if (temBaseGpuSessao &&
            engram::consultar_folga_gpu_real(livreAntesQuente, totalAntesQuente, viaDXQuente) &&
            totalAntesQuente >= livreAntesQuente) {
            const uint64_t usadoAntesQuente = totalAntesQuente - livreAntesQuente;
            const uint64_t deltaPosNPU = (usadoAntesQuente > usadoGpuBaseSessao)
                ? (usadoAntesQuente - usadoGpuBaseSessao)
                : 0ull;
            const uint64_t alocadoSessao = bytesGpuAtePosNPU + deltaPosNPU;
            folgaOrc = (tetoOrcamentoBytes > alocadoSessao)
                ? (tetoOrcamentoBytes - alocadoSessao)
                : 0ull;
        } else {
            uint64_t alocadoAprox = bytes_proprios + uint64_t(reservaGrande.bytes);
#if !defined(_WIN32)
            const uint64_t livrePoolQuente = consultar_livre_pool_host_unificado();
            if (temBasePoolSessao && livrePoolBaseSessao > livrePoolQuente) {
                alocadoAprox = std::max<uint64_t>(alocadoAprox, bytesGpuAtePosNPU + (livrePoolBaseSessao - livrePoolQuente));
            }
#endif
            folgaOrc = (tetoOrcamentoBytes > alocadoAprox)
                ? (tetoOrcamentoBytes - alocadoAprox)
                : 0ull;
        }
        const uint64_t minimoQuenteBytes = RESERVA_ENGRAM + minimo_engram * uint64_t(ENGRAM_LARGURA);
        if (folgaOrc < minimoQuenteBytes) {
            throw std::runtime_error(engram::mensagem_falta_memoria(minimoQuenteBytes, folgaOrc));
        }
        const uint64_t dispQuente = folgaOrc - RESERVA_ENGRAM;
        quenteLinhasAlvo = std::min<uint64_t>(quenteLinhasAlvo, dispQuente / uint64_t(ENGRAM_LARGURA));
    }
    const auto conta=engram::dimensionar_nivel_quente(RESERVA_ENGRAM,quenteLinhasAlvo,minimo_engram);
    const uint64_t quente_bytes_alinhados=(conta.bytes+255)/256*256;
    const uint64_t quente_end=h.alocar_sessao(quente_bytes_alinhados,"batch hot tier");
    HIPW(hipMemsetAsync(reinterpret_cast<void*>(quente_end),0,size_t(quente_bytes_alinhados),nullptr));
    HIPW(hipStreamSynchronize(nullptr));
    engram::NivelQuente quente(conta.linhas,tabela.linhas(),reinterpret_cast<uint8_t*>(quente_end),size_t(N));
    registrar_memoria_GPU("MTP_LOTE_apos_NivelQuente");
    // Árvore Radix do prefixo compartilhado: declarada aqui para preservar a ordem de destruição, mas alocada
    // somente após todos os executores obrigatórios (planos de triagem lm_head, DFlash2, verify/draft M16) e capturas.
    std::unique_ptr<megakernel::host_win::ArvorePrefixoRadixHIP> arvoreRadix;
    const float escala=tabela.escala();
    const auto engramNoPrograma=[&](const std::vector<Ligacao>& ls,VinculosLoteHIP& v) {
        for(const auto& l:ls) {
            if(l.nome=="global.engram.nivel_quente") v.end[l.buffer]=quente_end;
            if(l.nome=="global.engram.escala") mk(mk_escrever(h.s,v.end[l.buffer],&escala,4),h.s,"batch Engram scale");
        }
    };
    for(auto& q:seqs) for(const auto* stem:{&s1,&s4}) engramNoPrograma(formas.at(*stem).ls,q.v.at(*stem));
    for(auto& c:conjuntos) engramNoPrograma(c.f.ls,c.v);
    for(auto& s:subconjuntos) engramNoPrograma(s.f->ls,s.v);
    // Tabela de páginas da montagem, a mesma que o pool publica antes das capturas.
    std::vector<int32_t> tabelaDraft(o.contexto/uint32_t(QSA_TOKENS_PAGINA));
    for(size_t i=0;i<tabelaDraft.size();++i) tabelaDraft[i]=int32_t(i%paginasPoolQSA);
    // Executores B1 de cada sequência (os bancos dela) e coordenador.
    uint32_t bonus_publicacao=UINT32_MAX;
    for(const auto& l:Fp.ls) if(l.nome=="mtp.num_bonus") bonus_publicacao=l.buffer;
    if(bonus_publicacao==UINT32_MAX) throw std::runtime_error("publisher without mtp.num_bonus");
    std::vector<ExecucaoSequenciaLoteHIP> exs(N);
    for(uint32_t k=0;k<N;++k) for(const auto* stem:{&s1,&s4,&sd}) {
        const bool alvo=stem!=&sd;
        exs[k].ex.emplace(*stem,std::make_unique<ExecutorHIP>(formas.at(*stem).ls,seqs[k].v.at(*stem).end,
            alvo ? &tabela : nullptr,alvo ? &quente : nullptr,eos,zeros,zeros_bytes));
    }
    // YaRN opt-in (yarn_fator > 1.0): 128 B de frequências NTK-by-parts na GPU + mscale em cos/sin rotacionados (1.0 quando off).
    const float* yarnFreqDev = nullptr;
    const float yarnMscale = mscale_yarn_qwen(o.yarn_fator);
    if (o.yarn_fator > 1.0) {
        const auto freqYarn = calcular_frequencias_yarn_qwen(o.yarn_fator, uint32_t(dimensoes_modelo::CONTEXTO_NATIVO));
        const uint64_t endYarn = alocar_banco_lote(h, freqYarn.size() * sizeof(float), "global.rope_freq.yarn", bytes_proprios);
        HIPW(hipMemcpy(reinterpret_cast<void*>(endYarn), freqYarn.data(), freqYarn.size() * sizeof(float),
                       hipMemcpyHostToDevice));
        yarnFreqDev = reinterpret_cast<const float*>(endYarn);
        std::printf("serve lote yarn=yes factor=%.3f orig_ctx=%u mscale=%.6f\n",
                    o.yarn_fator, uint32_t(dimensoes_modelo::CONTEXTO_NATIVO), double(yarnMscale));
    }
    // Verify dedicado hipGraph_t fatiado na arena do prefill grande (V ∈ {1, 2, 3, 4}).
    std::shared_ptr<megakernel::host_win::PesosModeloVerifyM16> pesosVerifyM16;
    const uint32_t paginasPoolFp8 = kvFp8 ? paginasPoolQSA : 0u;
    {
        const std::function<const uint8_t*(const uint8_t*,const char*)> mapearDelta=
            [&bancoDeltaE8M0](const uint8_t* ptr,const char* ctx) { return bancoDeltaE8M0.mapear_escala_moe(ptr,ctx); };
        const std::function<const uint8_t*(const uint8_t*)> mapearOpcional=
            [&bancoDeltaE8M0](const uint8_t* ptr) { return bancoDeltaE8M0.mapear_escala_opcional(ptr); };
        pesosVerifyM16=criar_pesos_verify_m16_hip(
            F4.ls,seqs.at(0).v.at(s4).end,&plano,yarnFreqDev,mapearDelta,o.bitpack_int8_mascara);
        aplicar_delta_e8m0_pesos_m16_hip(pesosVerifyM16.get(),nullptr,mapearDelta,mapearOpcional);
        // Substitui verify-m4 B1 (V = 1, M = 4) por ExecutorVerifyLoteHIP<1>.
        for(uint32_t k=0;k<N;++k) {
            ParamVerifyLoteFabrica pv{};
            pv.ls_f4=&F4.ls;
            pv.ls_conj=&F4.ls;
            pv.end_conj=&seqs.at(k).v.at(s4).end;
            pv.ends_vagas={&seqs.at(k).v.at(s4).end};
            pv.pesos=pesosVerifyM16.get();
            pv.nivel_quente=reinterpret_cast<const uint8_t*>(quente_end);
            pv.escala_engram=escala;
            pv.cap_gdn=CAP_GDN;
            pv.grupos_max_qsa=int32_t(o.contexto/4u);
            pv.mscale_yarn=yarnMscale;
            pv.paginas_pool_fp8=paginasPoolFp8;
            pv.arena_base=reservaGrande.arena;
            pv.arena_bytes=reservaGrande.bytes;
            pv.fallback_engram=exs[k].ex.at(s4).get();
            auto res=criar_verify_lote_v1_hip(pv);
            exs[k].configurarTapsVerifyM16B1=std::move(res.configurar_taps_dflash2);
            std::printf("serve lote verify_dedicated_m16=yes J1 vagas=%u arena_bytes=%llu\n",
                        k,(unsigned long long)res.bytes_arena);
            exs[k].capturar_dedicados.push_back(std::move(res.capturar));
            exs[k].dedicados.emplace(s4,std::move(res.executor));
        }
    }
    const auto criarVerifyDedicado=[&]<int V>(const std::vector<Ligacao>& ls_conj,const std::vector<uint64_t>& end_conj,
                                              const std::vector<uint32_t>& vagas,
                                              std::unique_ptr<ExecutorServe>& dstEx,
                                              std::function<void()>& dstCap) {
        ParamVerifyLoteFabrica pv{};
        pv.ls_f4=&F4.ls;
        pv.ls_conj=&ls_conj;
        pv.end_conj=&end_conj;
        pv.ends_vagas.reserve(size_t(V));
        for(int k=0;k<V;++k) pv.ends_vagas.push_back(&seqs.at(vagas.at(size_t(k))).v.at(s4).end);
        pv.pesos=pesosVerifyM16.get();
        pv.nivel_quente=reinterpret_cast<const uint8_t*>(quente_end);
        pv.escala_engram=escala;
        pv.cap_gdn=CAP_GDN;
        pv.grupos_max_qsa=int32_t(o.contexto/4u);
        pv.mscale_yarn=yarnMscale;
        pv.paginas_pool_fp8=paginasPoolFp8;
        pv.arena_base=reservaGrande.arena;
        pv.arena_bytes=reservaGrande.bytes;
        ResultadoFabricaExecutor res{};
        if constexpr (V==2) res=criar_verify_lote_v2_hip(pv);
        else if constexpr (V==3) res=criar_verify_lote_v3_hip(pv);
        else res=criar_verify_lote_v4_hip(pv);
        std::array<uint16_t*,4> tapsConj{};
        std::array<int32_t*,4> resumosConj{};
        bool algumTap=false;
        bool algumResumo=false;
        for(int k=0;k<V;++k) {
            const uint32_t idxVaga = vagas.at(size_t(k));
            tapsConj[size_t(k)]=exs.at(idxVaga).dflash2TapsBrutos;
            if(tapsConj[size_t(k)]!=nullptr) algumTap=true;
            const auto itV1 = exs.at(idxVaga).dedicados.find(s4);
            if(itV1 != exs.at(idxVaga).dedicados.end() && itV1->second) {
                resumosConj[size_t(k)] = itV1->second->endereco_resumo_verify_device();
                if(resumosConj[size_t(k)] != nullptr) algumResumo = true;
            }
        }
        if(algumTap && res.executor) {
            res.executor->configurar_taps_dflash2_lote(tapsConj.data(),size_t(V));
        }
        if(algumResumo && res.executor) {
            res.executor->configurar_resumos_verify_lote(resumosConj.data(),size_t(V));
        }
        std::printf("serve lote verify_dedicated_m16=yes J%d vagas=%s arena_bytes=%llu\n",
                    V,rotulo_vagas(vagas).c_str(),(unsigned long long)res.bytes_arena);
        dstCap=std::move(res.capturar);
        dstEx=std::move(res.executor);
    };
    // Draft dedicado hipGraph_t fatiado na arena do prefill grande (V ∈ {1, 2, 3, 4}) e redraft-m{1,2,3}.
    std::shared_ptr<megakernel::host_win::PesosModeloDraftM16> pesosDraftM16;
    std::shared_ptr<megakernel::host_win::RecursosCompartilhadosDFlash2HIP> recursosDFlash2;
    {
        const std::function<const uint8_t*(const uint8_t*,const char*)> mapearDelta=
            [&bancoDeltaE8M0](const uint8_t* ptr,const char* ctx) { return bancoDeltaE8M0.mapear_escala_moe(ptr,ctx); };
        const std::function<const uint8_t*(const uint8_t*)> mapearOpcional=
            [&bancoDeltaE8M0](const uint8_t* ptr) { return bancoDeltaE8M0.mapear_escala_opcional(ptr); };
        pesosDraftM16=criar_pesos_draft_m16_hip(
            Fd3.ls,seqs.at(0).v.at(sd3).end,plano,reinterpret_cast<const uint8_t*>(cabecaCompleta.peso),
            reinterpret_cast<const float*>(cabecaCompleta.escala),selecaoCabeca,yarnFreqDev);
        aplicar_delta_e8m0_pesos_m16_hip(nullptr,pesosDraftM16.get(),mapearDelta,mapearOpcional);
        if(!o.dflash2_pesos.empty()) {
            recursosDFlash2=criar_recursos_dflash2_hip(o.dflash2_pesos,pesosVerifyM16.get());
        }
        for(uint32_t k=0;k<N;++k) {
            // Executores dedicados dos drafts unidos e do re-draft avulso da vaga k.
            {
                ParamDraftLoteFabrica pd{};
                pd.R=0;
                pd.ls_forma=&Fd3.ls;
                pd.ls_conj=&Fd3.ls;
                pd.end_conj=&seqs.at(k).v.at(sd3).end;
                pd.ends_vagas={&seqs.at(k).v.at(sd3).end};
                pd.pesos=pesosDraftM16.get();
                pd.grupos_max_qsa=int32_t(o.contexto/4u);
                pd.mscale_yarn=yarnMscale;
                pd.paginas_pool_fp8=paginasPoolFp8;
                pd.arena_base=reservaGrande.arena;
                pd.arena_bytes=reservaGrande.bytes;
                auto res=criar_draft_lote_v1_hip(pd);
                exs[k].capturar_dedicados.push_back(std::move(res.capturar));
                exs[k].dedicados.emplace(sd3,std::move(res.executor));
                // Executor adaptativo B1 (Prompt Lookup + draft K = 7 + verify T = 8).
                {
                    ParamAdaptativoB1Fabrica pa{};
                    pa.pesos_v=pesosVerifyM16.get();
                    pa.pesos_d=pesosDraftM16.get();
                    pa.ls_f4=&F4.ls;
                    pa.end_f4=&seqs.at(k).v.at(s4).end;
                    pa.ls_fd3=&Fd3.ls;
                    pa.end_fd3=&seqs.at(k).v.at(sd3).end;
                    pa.tabela_engram=&tabela;
                    pa.quente_engram=&quente;
                    pa.nivel_quente_dev=reinterpret_cast<const uint8_t*>(quente_end);
                    pa.escala_engram=escala;
                    pa.eos=eos;
                    pa.cap_gdn=CAP_GDN;
                    pa.grupos_max_qsa=int32_t(o.contexto/4u);
                    pa.mscale_yarn=yarnMscale;
                    pa.paginas_pool_fp8=paginasPoolFp8;
                    pa.arena_base=reservaGrande.arena;
                    pa.arena_bytes=reservaGrande.bytes;
                    auto resAd=criar_adaptativo_b1_hip(pa);
                    exs[k].adaptativoB1=std::move(resAd.executor);
                    // DFlash2 multi-vaga (`k = 0..N-1` quando `dflash2_pesos=<dir>`): recursos compartilhados 1× + SWA-2048 por vaga.
                    if(recursosDFlash2) {
                        ParamDFlash2Fabrica pf{};
                        pf.dir_checkpoint=o.dflash2_pesos;
                        pf.recursos_compartilhados=recursosDFlash2;
                        pf.pesos_v=pesosVerifyM16.get();
                        pf.pesos_d=pesosDraftM16.get();
                        pf.ls_fd3=&Fd3.ls;
                        pf.end_fd3=&seqs.at(k).v.at(sd3).end;
                        pf.paginas_pool_fp8=paginasPoolFp8;
                        auto resDf=criar_dflash2_hip(pf);
                        exs[k].dflash2=std::move(resDf.executor);
                        exs[k].dflash2TapsBrutos=resDf.taps_brutos;
                        exs[k].dflash2TapsPrefill=resDf.taps_prefill;
                        if(exs[k].configurarTapsVerifyM16B1) exs[k].configurarTapsVerifyM16B1(resDf.taps_brutos);
                        if(resAd.configurar_taps_dflash2) resAd.configurar_taps_dflash2(resDf.taps_brutos);
                        if(k==0u) {
                            std::printf("serve lote dflash2=yes vagas=%u dir=%s head_mxfp4=%d tail_rows=%d weights_gpu_mb=%.1f\n",
                                        N,o.dflash2_pesos.c_str(),resDf.mx_linhas,resDf.cauda_linhas,
                                        double(resDf.bytes_pesos_gpu)/(1024.0*1024.0));
                        }
                    }
                    exs[k].capturar_dedicados.push_back(std::move(resAd.capturar));
                }
            }
            const auto addDraftRedraftB1=[&]<int RR>() {
                const auto itSr=sr.find(uint32_t(RR));
                if(itSr==sr.end()) return;
                const std::string& stemR=itSr->second;
                const auto& fR=formas.at(stemR);
                ParamDraftLoteFabrica pd{};
                pd.R=RR;
                pd.ls_forma=&fR.ls;
                pd.ls_conj=&fR.ls;
                pd.end_conj=&seqs.at(k).v.at(stemR).end;
                pd.ends_vagas={&seqs.at(k).v.at(stemR).end};
                pd.pesos=pesosDraftM16.get();
                pd.grupos_max_qsa=int32_t(o.contexto/4u);
                pd.mscale_yarn=yarnMscale;
                pd.paginas_pool_fp8=paginasPoolFp8;
                pd.arena_base=reservaGrande.arena;
                pd.arena_bytes=reservaGrande.bytes;
                auto res=criar_draft_lote_v1_hip(pd);
                exs[k].capturar_dedicados.push_back(std::move(res.capturar));
                exs[k].dedicados.emplace(stemR,std::move(res.executor));
            };
            addDraftRedraftB1.template operator()<1>();
            addDraftRedraftB1.template operator()<2>();
            addDraftRedraftB1.template operator()<3>();
            const auto addRedraft=[&]<int RR>(const std::string& stemR) {
                const auto& fR=formas.at(stemR);
                ParamRedraftAvulsoFabrica pr{};
                pr.R=RR;
                pr.ls_forma=&fR.ls;
                pr.end_forma=&seqs.at(k).v.at(stemR).end;
                pr.pesos=pesosDraftM16.get();
                pr.grupos_max_qsa=int32_t(o.contexto/4u);
                pr.mscale_yarn=yarnMscale;
                pr.paginas_pool_fp8=paginasPoolFp8;
                pr.arena_base=reservaGrande.arena;
                pr.arena_bytes=reservaGrande.bytes;
                auto res=criar_redraft_avulso_hip(pr);
                exs[k].capturar_dedicados.push_back(std::move(res.capturar));
                exs[k].dedicados.emplace(stemR,std::move(res.executor));
            };
            addRedraft.template operator()<1>(sm[1]);
            addRedraft.template operator()<2>(sm[2]);
            addRedraft.template operator()<3>(sm[3]);
            {
                ParamPublicarLoteFabrica pp{};
                pp.ls_fp=&Fp.ls;
                pp.ls_conj=&Fp.ls;
                pp.end_conj=&seqs.at(k).v.at(sp).end;
                pp.ends_vagas={&seqs.at(k).v.at(sp).end};
                auto res=criar_publicar_lote_v1_hip(pp);
                exs[k].dedicados.emplace(sp,std::move(res.executor));
            }
        }
    }
    const auto criarPublicarDedicado=[&]<int V>(const std::vector<Ligacao>& ls_conj,
                                                const std::vector<uint64_t>& end_conj,
                                                const std::vector<uint32_t>& vagas,
                                                std::unique_ptr<ExecutorServe>& dstEx,
                                                std::function<void()>& dstCap) {
        ParamPublicarLoteFabrica pp{};
        pp.ls_fp=&Fp.ls;
        pp.ls_conj=&ls_conj;
        pp.end_conj=&end_conj;
        pp.ends_vagas.reserve(size_t(V));
        for(int k=0;k<V;++k) pp.ends_vagas.push_back(&seqs.at(vagas.at(size_t(k))).v.at(sp).end);
        ResultadoFabricaExecutor res{};
        if constexpr (V==2) res=criar_publicar_lote_v2_hip(pp);
        else if constexpr (V==3) res=criar_publicar_lote_v3_hip(pp);
        else res=criar_publicar_lote_v4_hip(pp);
        dstCap=std::move(res.capturar);
        dstEx=std::move(res.executor);
    };
    const auto criarDraftDedicado=[&]<int V>(const std::string& stem,
                                             const std::vector<Ligacao>& ls_conj,
                                             const std::vector<uint64_t>& end_conj,
                                             const std::vector<uint32_t>& vagas,
                                             std::unique_ptr<ExecutorServe>& dstEx,
                                             std::function<void()>& dstCap) {
        ParamDraftLoteFabrica pd{};
        pd.ls_forma=&formas.at(stem).ls;
        pd.ls_conj=&ls_conj;
        pd.end_conj=&end_conj;
        pd.ends_vagas.reserve(size_t(V));
        for(int k=0;k<V;++k) {
            const uint32_t seqIdx=vagas.at(size_t(k));
            pd.ends_vagas.push_back(&seqs.at(seqIdx).v.at(stem).end);
        }
        pd.pesos=pesosDraftM16.get();
        pd.grupos_max_qsa=int32_t(o.contexto/4u);
        pd.mscale_yarn=yarnMscale;
        pd.paginas_pool_fp8=paginasPoolFp8;
        pd.arena_base=reservaGrande.arena;
        pd.arena_bytes=reservaGrande.bytes;
        ResultadoFabricaExecutor res{};
        if constexpr (V==2) res=criar_draft_lote_v2_hip(pd);
        else if constexpr (V==3) res=criar_draft_lote_v3_hip(pd);
        else res=criar_draft_lote_v4_hip(pd);
        std::printf("serve lote draft_dedicated_m16=yes shape=%s J%d vagas=%s arena_bytes=%llu\n",
                    stem.c_str(),V,rotulo_vagas(vagas).c_str(),(unsigned long long)res.bytes_arena);
        dstCap=std::move(res.capturar);
        dstEx=std::move(res.executor);
    };
    // Um executor dedicado por conjunto: verify, drafts unidos e publicação são as formas dos conjuntos.
    const auto criarConjunto=[&]<int V>(const std::string& stem,const std::vector<Ligacao>& ls,const std::vector<uint64_t>& end,
                                        const std::vector<uint32_t>& vagas,auto& c) {
        if(stem==s4) criarVerifyDedicado.template operator()<V>(ls,end,vagas,c.ex,c.capturar);
        else if(stem==sd3) criarDraftDedicado.template operator()<V>(stem,ls,end,vagas,c.ex,c.capturar);
        else if(stem==sp) criarPublicarDedicado.template operator()<V>(ls,end,vagas,c.ex,c.capturar);
        else throw std::runtime_error("set without a native dedicated executor: "+stem);
    };
    for(auto& c:conjuntos) {
        std::vector<uint32_t> todas(N);
        for(uint32_t k=0;k<N;++k) todas[k]=k;
        if(N==2u) criarConjunto.template operator()<2>(c.stem,c.f.ls,c.v.end,todas,c);
        else if(N==3u) criarConjunto.template operator()<3>(c.stem,c.f.ls,c.v.end,todas,c);
        else criarConjunto.template operator()<4>(c.stem,c.f.ls,c.v.end,todas,c);
    }
    for(auto& s:subconjuntos) {
        if(s.vagas.size()==2u) criarConjunto.template operator()<2>(s.stem,s.f->ls,s.v.end,s.vagas,s);
        else criarConjunto.template operator()<3>(s.stem,s.f->ls,s.v.end,s.vagas,s);
    }
    LoteDecodeMTPHIP real(h);
    CoordenadorLote coordenador(N,real,{[&real](size_t bytes) { return real.alocar_area_auxiliar(bytes); },
                                        &quente});
    // Laços depois do coordenador: destruídos antes dele (usam os procuradores que ele possui).
    std::vector<std::unique_ptr<LacoServeMTP>> lacosDonos;
    std::vector<LacoServeMTP*> lacos;
    for(uint32_t k=0;k<N;++k) {
        auto& q=seqs[k];
        auto& x=exs[k];
        sequencia_lote_stderr=int(k);
        std::map<std::string,ExecutorSequenciaLote*> px;
        for(auto& [stem,ex]:x.dedicados) px[stem]=&coordenador.forma(k,stem,*ex);
        for(const auto* stem:{&s1,&sd}) px[*stem]=&coordenador.forma(k,*stem,*x.ex.at(*stem));
        px.at(s4)->configurar_publicacao(*px.at(sp),bonus_publicacao);
        lacosDonos.push_back(std::make_unique<LacoServeMTP>(F1.ls,*px.at(s1),F4.ls,*px.at(s4),Fd.ls,*px.at(sd),
                                                            int32_t(o.contexto),CAP_GDN,vocab,eos));
        auto& laco=*lacosDonos.back();
        laco.registrar_drafts_unidos(Fd3.ls,*px.at(sd3));
        laco.registrar_cabeca_texto(q.cabecaTexto);
        std::map<uint32_t,ExecutorRedraftMTP*> vistasRedraft;
        for(uint32_t m=1u;m<=REDRAFT_LINHAS_MAXIMAS;++m) {
            auto a=std::make_unique<AdaptadorRedraftMTP<ExecutorServe>>(formas.at(sm[m]).ls,*px.at(sm[m]),m,o.contexto,vocab);
            vistasRedraft.emplace(m,a.get());x.adaptadoresRedraft.emplace(m,std::move(a));
        }
        laco.registrar_redraft(vistasRedraft);
        for(const auto& [r,stem]:sr) laco.registrar_drafts_unidos_redraft(r,formas.at(stem).ls,*px.at(stem));
        laco.registrar_pool_paginas(*poolPaginasQSA,k);
        x.grande=std::make_unique<ExecutorPrefillGrandeHIP>(plano,F1.ls,q.v.at(s1).end,tabela,quente,
            reservaGrande.arena,reservaGrande.bytes,BLOCO_PREFILL_GRANDE,o.contexto,BLOCOS_DISPATCH_PREFILL,eos);
        auto& g=*x.grande;
        if(plugE3) g.registrar_plug_E3(fachadasNPU.at(k).get());
        g.configurar_M8B(o.prefill_pedaco_M8B);
        g.configurar_tokens_fixados(reservaGrande.tokensFixados,o.prefill_pedaco_M8B);
        g.configurar_delta_e8m0(&bancoDeltaE8M0.overlay_prefill());
        g.configurar_pool_paginas_qsa(paginasPoolQSA, kvFp8);
        if(yarnFreqDev) g.configurar_yarn(yarnFreqDev, yarnMscale);
        {
            ControlesGDN controlesLigacao;
            controlesLigacao.preparar(F1.ls,1,CAP_GDN);
            g.preparar_ligacao_reaproveitada(controlesLigacao,tabelaDraft);
        }
        laco.registrar_prefill_grande(g);
        if(!reservaGrande.residuosDraftEstacionado.empty())
            laco.registrar_residuos_draft_estacionado(reservaGrande.residuosDraftEstacionado,reservaGrande.bytesResiduoDraft);
        laco.registrar_guarda_prefixo(*guardasPrefixo.at(k));
        {
            const auto& redraft1=formas.at(sm[1]);
            auto vinculosDraft=resolver_draft_prefill_bloco(
                redraft1.ls,q.v.at(sm[1]).end,propriedades_modelo::DENSAS_MTP_E_QSA_SAIDA_MXFP4,paginasPoolFp8);
            if(yarnFreqDev) vinculosDraft.frequencias=reinterpret_cast<uint64_t>(yarnFreqDev);
            vinculosDraft.mscaleYarn=yarnMscale;
            x.draftBloco=std::make_unique<ExecutorDraftPrefillBlocoHIP>(
                vinculosDraft,reservaDraftBloco.orcamento,
                reservaDraftBloco.arena,reservaDraftBloco.orcamento.bytes,
                reservaDraftBloco.stagingTokens,reservaDraftBloco.stagingAnteriores,&bancoDeltaE8M0);
            laco.registrar_draft_prefill_bloco(*x.draftBloco);
            std::printf("serve draft_prefill path=block rows=%u blocks=%u\n",
                        reservaDraftBloco.orcamento.linhas,reservaDraftBloco.orcamento.blocos);
            if(!publicadoresMultimodal.empty()) laco.registrar_multimodal(*publicadoresMultimodal.at(k));
        }
        laco.registrar_lote_decode(coordenador.lote(k));
        laco.registrar_adaptativo_b1(*x.adaptativoB1);
        laco.configurar_lookup(LOOKUP_NGRAMA_MINIMO,o.lote_adaptativo_streak);
        if(x.dflash2) {
            g.configurar_taps_dflash2(x.dflash2TapsPrefill);
            laco.registrar_dflash2(*x.dflash2, N == 1u);
        }
        lacos.push_back(&laco);
    }
    sequencia_lote_stderr=-1;
    for(auto& c:conjuntos) {
        ProgramaConjuntoLote p;
        p.executor=c.ex.get();
        for(uint32_t k=0;k<N;++k) p.partes.emplace_back(k,c.stem);
        p.vistas=c.vistas;
        coordenador.registrar_conjunto(std::move(p));
    }
    for(auto& s:subconjuntos) {
        ProgramaConjuntoLote p;
        p.executor=s.ex.get();
        for(const auto vaga:s.vagas) p.partes.emplace_back(vaga,s.stem);
        p.vistas=s.vistas;
        coordenador.registrar_conjunto(std::move(p));
    }
    if(variasVagas) coordenador.configurar_espera_drafts({sd3},{sp,sm[1],sm[2],sm[3]});
    // Tabelas de páginas iniciais e captura antecipada de todos os executores.
    for(uint32_t k=0;k<N;++k) poolPaginasQSA->publicar_tabela_inicial_captura(k);
    for(auto* l:lacos) l->encerrar_registro();
    for(auto& x:exs) for(auto& capturar:x.capturar_dedicados) capturar();
    for(auto& c:conjuntos) if(c.capturar) c.capturar();
    for(auto& s:subconjuntos) if(s.capturar) s.capturar();
    {
        size_t slotsRadixAlvo = SLOTS_RADIX;
        const EstadoMemoriaHostUMA estRadix = consultar_estado_ram_e_uma_lote();
        if (estRadix.umaCompacta && estRadix.ramFisicaLivre > 0ull) {
            const uint64_t pisoStandby = piso_standby_pos_sessao_uma_bytes(estRadix.ramFisicaTotal);
            if (estRadix.ramFisicaLivre < bytesTabelaPLE + pisoStandby) {
                const size_t pisoSlots = std::min<size_t>(SLOTS_RADIX, std::max<size_t>(2u, size_t(N)));
                const uint64_t bytesPorSlotAprox = uint64_t(dimensoes_modelo::CAMADAS_GDN) * (5ull << 20);
                const uint64_t sobraAcimaPiso = (estRadix.ramFisicaLivre > pisoStandby)
                    ? (estRadix.ramFisicaLivre - pisoStandby)
                    : 0ull;
                const size_t slotsPelaRAM = size_t(sobraAcimaPiso / std::max<uint64_t>(1ull, bytesPorSlotAprox));
                slotsRadixAlvo = std::min<size_t>(SLOTS_RADIX, std::max<size_t>(pisoSlots, slotsPelaRAM));
            }
        }
        arvoreRadix=std::make_unique<megakernel::host_win::ArvorePrefixoRadixHIP>(slotsRadixAlvo,*poolPaginasQSA);
        for(size_t k=0;k<seqs.size();++k)
            arvoreRadix->registrar_vaga(seqs[k].seq,F1.ls,seqs[k].v.at(s1).end,
                [guarda=guardasPrefixo.at(k).get()](const std::string& nome) { return guarda->endereco_banco(nome); });
        auto* rx=arvoreRadix.get();
        poolPaginasQSA->registrar_despejo_radix([rx](size_t n) { return rx->despejar_para_paginas(n); });
        poolPaginasQSA->registrar_contar_despejaveis_radix(
            [rx](const std::unordered_map<int32_t, uint32_t>& refExt) { return rx->contar_despejaveis(refExt); });
    }
    {
        auto* pool=poolPaginasQSA.get();
        pool->registrar_despejo_prefixo_local(
            [pool,&lacos](uint32_t vagaSolicitante, bool preservarPropria, size_t paginasNecessarias) -> size_t {
                const size_t livresIni = pool->paginas_livres();
                const size_t alvo = livresIni + paginasNecessarias;
                // Primeiro invalida o prefixo local da própria vaga quando ela entra fria (base == 0), depois as
                // demais vagas ociosas em ordem decrescente de páginas retidas para liberar espaço rapidamente.
                std::vector<uint32_t> candidatas;
                if (!preservarPropria && !lacos.at(vagaSolicitante)->requisicao_aberta() &&
                    !pool->paginas_prefixo_local(vagaSolicitante).empty()) {
                    candidatas.push_back(vagaSolicitante);
                }
                std::vector<uint32_t> outras;
                for (uint32_t k = 0u; k < lacos.size(); ++k) {
                    if (k == vagaSolicitante) continue;
                    if (lacos.at(k)->requisicao_aberta() || pool->paginas_ativas_vaga(k) != 0u ||
                        pool->prefixo_local_fixado(k))
                        continue;
                    if (!pool->paginas_prefixo_local(k).empty()) outras.push_back(k);
                }
                std::sort(outras.begin(), outras.end(), [&](uint32_t a, uint32_t b) {
                    return pool->paginas_prefixo_local(a).size() > pool->paginas_prefixo_local(b).size();
                });
                candidatas.insert(candidatas.end(), outras.begin(), outras.end());
                for (const uint32_t k : candidatas) {
                    if (pool->paginas_livres() >= alvo) break;
                    lacos.at(k)->invalidar_prefixo();
                }
                return pool->paginas_livres() - livresIni;
            });
    }
    static_assert(PlanoTextoLote::SUBBLOCO_MINIMO==prefill_grande::RESTO_MAXIMO_M8B+1);
    std::printf("serve MTP pronto k=3 prefill_grande=%u proprios_sem_quente=%llu %s cap=%d kv_pool_paginas=%u radix_lugares=%zu "
                "mtp_max=8 lote=%u prefixo=vaga\n",
                BLOCO_PREFILL_GRANDE,(unsigned long long)bytes_proprios,conta.resumo().c_str(),CAP_GDN,
                paginasPoolQSA,arvoreRadix->lugares(),N);
    std::fflush(stdout);
    PlanoTextoLote planoTexto;
    planoTexto.contexto=o.contexto;
    planoTexto.capacidade_bloco=exs[0].grande->capacidade();
    planoTexto.conferir_fim=[&exs](uint32_t s) { exs.at(s).grande->conferir_fim_lote(); };
    {
        auto* rx=arvoreRadix.get();
        planoTexto.radix_fixar=[rx](int32_t pos,uint64_t fnv) { return rx->fixar(pos,fnv); };
        planoTexto.radix_soltar=[rx](int32_t pos,uint64_t fnv) { rx->soltar(pos,fnv); };
        planoTexto.radix_guardar=[rx,&lacos](uint32_t vaga,bool draftPronto) {
            rx->guardar(vaga,lacos.at(vaga)->metadados_prefixo_guardado(),draftPronto);
        };
        planoTexto.radix_finalizar_draft=[rx](uint32_t vaga) { rx->finalizar_draft_vaga(vaga); };
        planoTexto.radix_restaurar=[rx,&lacos](uint32_t vaga,int32_t pos,uint64_t fnv) {
            LacoServeMTP::PrefixoGuardado meta;
            rx->restaurar(vaga,pos,fnv,meta,lacos.at(vaga)->alcance_paginas_proximo());
            lacos.at(vaga)->retomar_prefixo_externo(meta);
            return meta.ids;
        };
        planoTexto.radix_assinatura=[rx](int32_t pos,uint64_t fnv) { return rx->assinatura(pos,fnv); };
    }
    planoTexto.imagem_linhas_max=o.imagem_linhas_max;
    if(o.imagem_linhas_max) {
        planoTexto.ler_pixels=ler_secao_pixels;
        planoTexto.torre_visao=motivoRecusaTorreVisao;
    }
    // Zeragem limitada ao alcance do `entrar`; a capacidade do pool de KV também é conferida já no `entrar`.
    {
        auto* pool=poolPaginasQSA.get();
        const uint32_t ctx=o.contexto;
        planoTexto.verificar_pool_kv=[pool,ctx](uint32_t vaga,uint32_t total,uint32_t maximo,uint32_t base,bool radixExterno) {
            const uint32_t alcance=calcular_alcance_zeragem(total,maximo,ctx);
            const uint32_t paginasTotal=alcance ? (alcance/uint32_t(QSA_TOKENS_PAGINA)) : (ctx/uint32_t(QSA_TOKENS_PAGINA));
            const uint32_t paginasReap=base/uint32_t(QSA_TOKENS_PAGINA);
            const bool preservarLocal=(base>0u && !radixExterno);
            pool->garantir_capacidade_admissao(vaga,paginasTotal,paginasReap,preservarLocal);
        };
        planoTexto.cancelar_reserva_pool_kv=[pool](uint32_t vaga) {
            pool->cancelar_reserva_admissao(vaga);
        };
    }
    planoTexto.admitir=[&lacos](uint32_t vaga,uint32_t total,uint32_t maximo) {
        lacos.at(vaga)->definir_alcance_zeragem(total,maximo);
    };
    planoTexto.estacionamento_sozinha=uint32_t(reservaGrande.residuosDraftEstacionado.size());
    // Ganchos da requisição NPU aberta: a abertura NPU é na primeira linha do prompt, no atender_prompt.
    if(sessaoNPU) {
        auto* s=sessaoNPU.get();
        planoTexto.abrir_NPU=[s](uint32_t vaga,uint32_t total,uint32_t base) { s->abrir(vaga,total,base); };
        planoTexto.cancelar_NPU=[s](uint32_t vaga) { s->cancelar(vaga); };
        planoTexto.concluir_NPU=[s](uint32_t vaga) { s->concluir(vaga); };
        planoTexto.dono_NPU=[s] { return s->dono(); };
    }
    // Depois dos executores, laços e lotes, para uma falha E3 esperar o dono HOST antes de qualquer um deles ser
    // destruído. A causa sai no stderr antes de o desenrolar passar pelos destrutores (relatar_falha_serve_HOST) e fica na
    // fronteira para o relato do prazo. A leitura do fim do protocolo e a conferência da sessão NPU consumida entram no
    // mesmo bloco, porque também desenrolam pela fronteira.
    FronteiraLotePrefill fronteiraNPU(plugE3 ? &h.donoE3 : nullptr);
    ServeLoteJustaposto serve(coordenador,lacos,std::move(planoTexto));
    try {
        serve.rodar(std::cin,protocolo);
        serve.concluir_tudo();
        if(!std::cin.eof() || std::cin.bad()) throw std::runtime_error("batch protocol read failure");
        if(plugE3) plugE3->conferir_sessao_consumida();
    } catch(...) {
        relatar_falha_serve_HOST("lote",std::current_exception());
        fronteiraNPU.registrar_falha(std::current_exception());
        throw;
    }
    concluir_E3_HOST(h);
    return 0;
}
