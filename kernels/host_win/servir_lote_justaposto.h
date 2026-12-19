/**
 * PORTE-395 D15-LOTE-HOST: serve MTP em lote justaposto de N sequências (opção serve_lote=<N>) sobre o HIP.
 *
 * Responsabilidades:
 * - carregar uma vez cada forma B1 do argv de produção (decode M1, verify, draft M1, publicação, drafts unidos podados,
 *   drafts unidos com re-draft r1..r3 e prefixos do re-draft/draft-prefill) e, por sequência, alocar os bancos com as
 *   mesmas regras do servir_mtp (estados alvo por nome, estados do draft por nome, publicador como vista do verify,
 *   linhas do hidden do verify no re-draft fundido, cabeça podada dos drafts unidos): cada sequência tem o leiaute de
 *   bancos de um B1;
 * - carregar os programas justapostos (`<stem do B1>-j<N>` em lote_programas, quando existem) e ligar cada buffer
 *   deles ao banco da sequência dona pela vista do B1 (vista_por_b1);
 * - montar, por sequência, os executores (ExecutorHIP de cada forma, executor do prefill grande e lote do
 *   draft-prefill), os procuradores do coordenador e um LacoServeMTP de produção; um lote real do decode para todas;
 * - capturar tudo antes do pronto, publicar `lote=<N>` na prontidão e atender o protocolo LOTE-MUX v1;
 * - com lote_prefixo_reaproveitado=vaga (VAGAS-ADAPTATIVO), reservar antes do nível quente um banco de prefixo
 *   guardado por vaga (GuardaPrefixoHIP do mk395_host.cpp), registrá-lo no laço da vaga, ligar o prefixo por vaga no
 *   plano textual e publicar ` prefixo=vaga` no fim da prontidão;
 * - com draft_prefill_caminho=bloco (DRAFT-PREFILL-BLOCO, E01-PORTE-B4-20261202), reservar antes do nível quente uma
 *   arena do caminho de bloco comum às vagas (ReservaDraftPrefillBlocoHIP), com os sub-blocos do lote unido para os
 *   bancos de estacionamento reservados (nenhum sem lote_estacionamento_sozinha), e ligar ao laço de cada vaga um
 *   ExecutorDraftPrefillBlocoHIP sobre os caches do draft M1 dela (vínculos do redraft-m1 da vaga);
 * - com lote_drafts_juntos=sim (LOTE-PESOS-P3), não registrar os drafts unidos com re-draft fundido nos laços (o
 *   re-draft vai avulso, como no caminho que já existia) e ligar no coordenador a espera dos drafts unidos podados
 *   enquanto a publicação e os re-drafts das outras vagas lançam; a linha `serve lote drafts_juntos=sim ...` sai antes
 *   da prontidão e `RESULTADO lote_drafts_juntos esperas=<n>` no fim. Com lote_subconjuntos=j2j3 ligado junto, a
 *   espera fica inerte (o agrupamento por forma da P6 decide antes dela, e esperas fica em 0): a configuração continua
 *   validada, e a linha `serve lote drafts_juntos=sim ...` termina com ` espera_inerte=subconjuntos`;
 * - com lote_subconjuntos=j2j3 (LOTE-PESOS-P6, só no B4), carregar os J2 e J3 listados em plano-j2.tsv e plano-j3.tsv,
 *   montar um executor por par e por trinca de vagas em cada forma do plano (os bancos são os das vagas, nenhum banco
 *   novo), registrá-los no coordenador e ligar o agrupamento dos lançamentos pela forma;
 * - com lote_zeragem=alcance (DIFF-8K-262K P1), ligar o gancho admitir do plano textual ao laço da vaga, que guarda o
 *   alcance do `entrar` (total + máximo) para a zeragem limitada da abertura seguinte;
 * - com lote_estacionamento_sozinha=<teto> (DIFF-8K-262K P2), reservar antes do nível quente (e antes da arena do
 *   caminho de bloco) os bancos do draft-prefill estacionado (reservar_residuos_draft da E3), comuns às vagas,
 *   registrá-los em todos os laços, dimensionar para eles o lote do draft-prefill e a arena do caminho de bloco e
 *   ligar o teto no plano textual, que libera o estacionamento só para a vaga sozinha;
 * - com as opções NPU da E3 no argv (NPU-LOTE-B4: prefill_NPU=entrada, prefill_NPU_camadas=0, diretório e fontes),
 *   criar uma sessão E3 só, em sessão aberta, logo depois da reserva do prefill grande e antes do nível quente,
 *   compartilhada pelos executores de prefill das vagas por uma fachada por vaga (PlugPrefillE3Vaga), ligar os ganchos
 *   NPU do plano textual e conferir a sessão consumida antes do fechamento E3. A vaga sozinha (uma vaga ativa, programas
 *   B1) passa pelo mesmo atender_prompt e pela mesma fachada: o prefill dela vai à NPU como o de qualquer vaga;
 * - com serve_lote=1 (o perfil de uma vaga do modo -fast, gdn_mxfp4, que só roda aqui): uma sequência, sem programa
 *   justaposto (nenhum `-j1` existe, e o argv vem sem lote_programas) e sem subconjunto; o coordenador lança tudo
 *   sozinho pelo B1 alias, o verify vai pelo ExecutorVerifyLoteHIP<1> e o passo M1 pelo prefill grande, como a vaga
 *   sozinha do B2. O re-draft desacoplado da Frente E (lote_draft_m16) aplica-se a N ≥ 2 (onde todas as vagas
 *   convergem no tronco draft-passo-m1x3-podada-j{2,3,4}); com N = 1 o re-draft fundido (draft-passo-m1x3-r{1,2,3})
 *   fica ativo no ExecutorDraftLoteHIP<1, RR>. A base comum da cabeça podada só se aplica com N ≥ 2 (deduplica vagas),
 *   e com N = 1 a cabeça podada é a da própria vaga. A espera dos drafts (Frente E e lote_drafts_juntos) não é
 *   configurada com N = 1, porque nenhum encontro tem dois lançamentos: a linha `serve lote drafts_juntos=sim ...`
 *   não sai.
 *
 * @package megakernel.host_win
 * @llmdoc Fragmento incluído DENTRO do namespace anônimo do mk395_host.cpp, depois do servir_mtp (usa Host, Opcoes,
 *   Plano, ExecutorHIP, ReservaPrefillGrandeHIP, LoteDecodeMTPHIP, LoteDraftPrefillHIP e os auxiliares do arquivo);
 *   não é um cabeçalho autônomo. O servir_mtp não usa este fragmento: as partes repetidas daqui (alocação por forma e
 *   cabeça podada; a compactação por faixa e a cauda rápida da cabeça podada são funções comuns do mk395_host.cpp) são a
 *   mesma regra escrita para N sequências e só valem para a configuração de produção (cabeça draft
 *   inteira, drafts unidos podados com cauda de texto, re-draft fundido, prefill grande com M8B em pedaços, rota GPU
 *   declarada ou a rota NPU exata da E3, decode em lote); a admissão das opções recusa o resto. No B4 os programas J4
 *   são os que o plano-j4.tsv cita, lidos pelo caminho. A comparação de bits é com B1 na mesma rota; a rota
 *   GPU não implica igualdade com a rota NPU. Sem as opções NPU não há reserva E3, sessão, fachada nem gancho: o
 *   caminho é o da rota GPU declarada.
 */
#pragma once

/** @llmdoc Sessão E3 única do lote (sessao_NPU_lote.h) sobre o coordenador E3 real da DLL. */
using SessaoNPULote=SessaoNPULoteT<prefill_grande::npu::CoordenadorPrefillE3>;
/** @llmdoc Fachada do plug E3 por vaga (sessao_NPU_lote.h) sobre o coordenador E3 real da DLL. */
using PlugPrefillE3Vaga=PlugPrefillE3VagaT<prefill_grande::npu::CoordenadorPrefillE3>;

/** Forma B1 carregada uma vez para todas as sequências. */
struct FormaLoteHIP {
    std::string stem;                ///< nome do arquivo B1 sem extensão (nome da forma no coordenador)
    std::vector<Ligacao> ls;
    std::vector<char> raw;
};

/**
 * Lê as formas citadas no plano das formas J<n> do decode (plano-j<n>.tsv).
 * @param diretorio pasta dos programas justapostos
 * @param partes n, o número de vagas do programa conjunto (4 no J4 de produção; 2 e 3 com lote_subconjuntos=j2j3)
 * @return Formas citadas pelo plano, uma por linha depois do cabeçalho
 * @throws std::runtime_error Plano ausente ou ilegível
 * @llmdoc Não procura variantes no disco: a presença de arquivos extras não altera a escolha do coordenador. A primeira
 *   linha é o cabeçalho (J<n>-<T>-v1 nos planos emitidos) e é pulada sem conferência; de cada linha seguinte só o
 *   primeiro campo (o nome da forma) é lido, e as colunas de SHA-256 que os planos emitidos trazem ficam como
 *   registro. Linha vazia é pulada. Quem chama carrega o programa de cada forma pelo caminho `<forma>-j<n>`. Com
 *   partes = 4 é o plano-j4.tsv obrigatório do B4; o J2 e o J3 usam o mesmo formato, com o próprio n no nome.
 */
inline std::set<std::string> ler_plano_lote(const std::filesystem::path& diretorio,uint32_t partes) {
    const auto caminho=diretorio/("plano-j"+std::to_string(partes)+".tsv");
    std::ifstream arquivo(caminho);
    std::string linha;
    if(!arquivo || !std::getline(arquivo,linha)) throw std::runtime_error("plano ausente ou ilegível: "+caminho.string());
    std::set<std::string> formas;
    while(std::getline(arquivo,linha)) {
        std::istringstream campos(linha);
        std::string nome;
        if(campos>>nome) formas.insert(nome);
    }
    if(!arquivo.eof()) throw std::runtime_error("leitura do plano falhou: "+caminho.string());
    return formas;
}

/**
 * Confere o teto ativo de tarefas e a representação do catálogo de buffers de um programa J<n>.
 * @param forma Forma B1 do argv, já ligada ao plano de pesos (só entra nas mensagens)
 * @param lote Forma J<n> carregada para o lançamento
 * @param partes n do programa conjunto (só entra nas mensagens)
 * @return Quantidade de tarefas do J<n>
 * @throws std::runtime_error Contagem ou seção fora do contrato do runtime
 * @llmdoc Validação na abertura, antes dos bancos privados e capturas; nunca no caminho de lançamento. As conferências
 *   não dependem de n.
 */
inline size_t conferir_forma_lote(const FormaLoteHIP& forma,const FormaLoteHIP& lote,uint32_t partes) {
    const std::string J="J"+std::to_string(partes);
    // O ABI usa IDs U32. O catálogo real tem 512 endereços U64 por buffer.
    if(lote.ls.empty() || lote.ls.size()>UINT32_MAX ||
       lote.ls.size()>std::vector<uint64_t>().max_size()/dimensoes_modelo::EXPERTS)
        throw std::runtime_error("buffers "+J+" excedem a representação do runtime: "+forma.stem);
    try {
        return carregar_grafo_bytes(lote.raw,mk_limite_tarefas()).tarefas.size();
    } catch(const std::runtime_error& erro) {
        throw std::runtime_error("programa "+J+" "+forma.stem+" recusado pelo parser nativo: "+erro.what());
    }
}

/** Vínculos de uma forma numa sequência (ou de um programa justaposto). */
struct VinculosLoteHIP {
    std::vector<uint64_t> end;
    std::vector<VinculoGPU> vs;
};

/** Bancos de uma sequência do lote (alocados antes do nível quente). */
struct SequenciaLoteHIP {
    uint32_t seq=0;
    std::map<std::string,VinculosLoteHIP> v;                         ///< por stem da forma
    std::function<void(const std::vector<int32_t>&)> cabecaTexto;
};

/**
 * Executores de uma sequência do lote (criados depois do nível quente).
 * @llmdoc Separados dos bancos para a destruição seguir a ordem do servir_mtp: laços, coordenador, executores e só
 *   então o nível quente, a tabela e a reserva do prefill grande que eles usam.
 */
struct ExecucaoSequenciaLoteHIP {
    std::map<std::string,std::unique_ptr<ExecutorHIP>> ex;           ///< por stem da forma (B1 alias)
    std::map<std::string,std::unique_ptr<ExecutorServe>> dedicados;  ///< Frente E/F: executores dedicados hipGraph_t por vaga
    std::vector<std::function<void()>> capturar_dedicados;           ///< capturas antecipadas dos executores dedicados
    std::map<uint32_t,std::unique_ptr<AdaptadorRedraftMTP<ExecutorServe>>> adaptadoresRedraft;
    std::map<uint32_t,std::unique_ptr<AdaptadorDraftPrefillHIP<ExecutorHIP>>> adaptadoresPrefill;
    std::unique_ptr<ExecutorPrefillGrandeHIP> grande;
    std::unique_ptr<LoteDraftPrefillHIP> loteDraft;
    std::unique_ptr<ExecutorDraftPrefillBlocoHIP> draftBloco;  ///< DRAFT-PREFILL-BLOCO; nulo sem a opção
    std::unique_ptr<ExecutorAdaptativoB1HIP> adaptativoB1;     ///< Frente G: verify T = 8 + drafts K = {1, 7} + redraft R = 1..7
    std::unique_ptr<ExecutorDFlash2HIP> dflash2;               ///< Proponente paralelo nativo DFlash2 (opcional via dflash2_pesos)
    ExecutorVerifyLoteHIP<1>* verifyM16B1 = nullptr;           ///< Vista não-proprietária do verify M16 B1 (para ligar 5 taps HC)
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
 * @llmdoc O laço do J4 da ff9781e7 escrito para um subconjunto de vagas: com vagas = 0..N−1 faz as mesmas conferências,
 *   na mesma ordem e com as mesmas mensagens. No J2 e no J3 (LOTE-PESOS-P6) a parte k recebe os bancos da vaga
 *   vagas[k] e a vista sai com sequencia = vagas[k], que é a chave do coordenador; cada tarefa continua a tarefa B1
 *   sobre os bancos de uma vaga só.
 */
inline VinculosLoteHIP ligar_conjunto_lote(const std::vector<Ligacao>& ls,const std::vector<Ligacao>& b1,
    const std::string& stem,const std::vector<uint32_t>& vagas,const std::vector<SequenciaLoteHIP>& seqs,uint32_t N,
    std::vector<VistaB1>& vistas) {
    VinculosLoteHIP v{std::vector<uint64_t>(ls.size(),0),std::vector<VinculoGPU>(ls.size())};
    for(size_t i=0;i<ls.size();++i)
        if(ls[i].buffer!=i) throw std::runtime_error("manifesto justaposto fora da ordem dos ids: "+ls[i].nome);
    vistas=vistas_do_subconjunto(ls,b1,vagas);
    for(size_t k=0;k<vagas.size();++k) for(size_t i=0;i<b1.size();++i) {
        const auto& l=ls.at(vistas[k].b1_para_lote[i]);
        if(l.nome=="global.engram.nivel_quente") continue;
        const uint64_t e=seqs.at(vagas[k]).v.at(stem).end.at(i);
        if(v.end[l.buffer] && v.end[l.buffer]!=e && (N==4 || !ligacao_comum_ao_lote(l)))
            throw std::runtime_error("ligação do justaposto com bancos divergentes: "+l.nome);
        const uint64_t elemFisico=seqs.at(vagas[k]).v.at(stem).vs.at(i).elementos;
        v.end[l.buffer]=e;v.vs[l.buffer]={e,elemFisico,l.tipo,l.imutavel?1u:0u};
    }
    for(const auto& l:ls)
        if(!v.end[l.buffer] && l.nome!="global.engram.nivel_quente")
            throw std::runtime_error("buffer do justaposto sem banco: "+l.nome);
    return v;
}

/**
 * Rótulo de um subconjunto de vagas para o stderr (`0,2,3`).
 * @param vagas vagas em ordem crescente
 * @return std::string vagas separadas por vírgula
 * @llmdoc Só registro: é o campo `vagas=` das linhas programa_subconjunto e MTP lote subconjunto.
 */
inline std::string rotulo_vagas(const std::vector<uint32_t>& vagas) {
    std::string rotulo;
    for(const auto vaga:vagas) rotulo+=(rotulo.empty() ? "" : ",")+std::to_string(vaga);
    return rotulo;
}

/**
 * Carrega uma forma B1 (MKG1 e manifesto) ligada ao plano de pesos.
 * @param plano pesos carregados
 * @param programa caminho do MKG1
 * @param manifesto caminho do TSV
 * @return FormaLoteHIP
 * @throws std::runtime_error: os de ler_manifesto, ler_mkg1 e ligar_programa (arquivo ausente ou ilegível)
 * @llmdoc Lê o MKG1 e o manifesto pelo caminho.
 */
inline FormaLoteHIP carregar_forma_lote(const Plano& plano,const std::string& programa,const std::string& manifesto) {
    FormaLoteHIP f;
    const std::vector<BufferManifesto> man=ler_manifesto(manifesto);
    f.stem=std::filesystem::path(programa).stem().string();
    f.raw=ler_mkg1(programa,man.size());
    f.ls=ligar_programa(plano,man);
    return f;
}

/**
 * Aloca e zera um banco próprio.
 * @param h host
 * @param bytes tamanho lógico
 * @param nome nome para a mensagem de erro
 * @param total soma dos bytes próprios
 * @return uint64_t endereço
 * @throws std::runtime_error: alocação recusada
 */
inline uint64_t alocar_banco_lote(Host& h,uint64_t bytes,const std::string& nome,uint64_t& total) {
    const uint64_t alinhados=prefill_grande::alinhar_bytes(bytes);
    const uint64_t soma=prefill_grande::somar_bytes(total,alinhados);
    if(!alinhados || alinhados>SIZE_MAX) throw std::runtime_error("tamanho de banco do lote inválido: "+nome);
    const uint64_t endereco=mk_alocar(h.s,alinhados);
    if(!endereco) throw std::runtime_error("alocação do lote "+nome+": "+mk_erro(h.s));
    HIPW(hipMemset(reinterpret_cast<void*>(endereco),0,size_t(alinhados)));
    total=soma;
    return endereco;
}

/**
 * Prepara uma única cópia compartilhada (somente leitura) da base comum da cabeça podada para lote real B7.4.
 * @param h host da sessão
 * @param o opções do host (exige draft_selecao)
 * @param plano plano de pesos carregado (global.lm_head.peso e global.lm_head.escala)
 * @param N número total de linhas da cabeça podada (36992 ou 69760)
 * @param bytesProprios acumulador de bytes próprios alocados na GPU
 * @return megakernel::draft_podado::BancoCabecaPodadaCompartilhada ponteiros compartilhados para todas as V vagas
 * @throws std::runtime_error: seleção ausente, N fora do contrato ou desalinhamento de 16 B
 * @llmdoc Frente 7 B7.4: a base comum (32768 ou 65536 linhas; faixas 0..79 ou 0..159) é imutável entre requisições e
 *   vagas; preparada uma única vez na carga do servidor, enquanto cada vaga atualiza apenas a cauda de 4224 linhas.
 */
inline ::megakernel::draft_podado::BancoCabecaPodadaCompartilhada preparar_cabeca_podada_base_compartilhada(
    Host& h,const Opcoes& o,const Plano& plano,uint64_t N,uint64_t& bytesProprios) {
    const uint64_t partes=N==32768 ? 80 : N==36992 ? 91 : N==49152 ? 120 : N==65536 ? 160 : N==69760 ? 171 : 0;
    if(!partes || o.draft_selecao.empty())
        throw std::runtime_error("base compartilhada da cabeça podada exige N válido e draft_selecao");
    const auto particao=::megakernel::draft_podado::particionar_cabeca_podada(uint32_t(N),uint32_t(partes),40u,384u);
    const auto selecao=carregar_selecao_cabeca_draft(o.draft_selecao,particao.linhas_base_comum);
    const auto& peso=plano.bancos.at(plano.exigir("global.lm_head.peso"));
    const auto& escala=plano.bancos.at(plano.exigir("global.lm_head.escala"));
    const uint64_t bytesPesos=uint64_t(particao.linhas_base_comum)*dimensoes_modelo::OCULTO;
    const uint64_t bytesEscalas=uint64_t(particao.linhas_base_comum)*sizeof(float);
    const uint64_t bytesMapa=uint64_t(particao.linhas_base_comum)*sizeof(int32_t);
    const uint64_t dstPesos=alocar_banco_lote(h,bytesPesos,"base compartilhada pesos cabeça podada",bytesProprios);
    const uint64_t dstEscalas=alocar_banco_lote(h,bytesEscalas,"base compartilhada escalas cabeça podada",bytesProprios);
    const uint64_t dstMapa=alocar_banco_lote(h,bytesMapa,"base compartilhada mapa cabeça podada",bytesProprios);
    if((peso.endereco & 15u)!=0 || (dstPesos & 15u)!=0)
        throw std::runtime_error("alinhamento de 16 B exigido para base compartilhada da cabeça podada (B7.4)");
    HIPW(hipMemcpy(reinterpret_cast<void*>(dstMapa),selecao.ids.data(),bytesMapa,hipMemcpyHostToDevice));
    ::megakernel::draft_podado::BancoCabecaPodadaCompartilhada banco{};
    banco.pesos_base=reinterpret_cast<const uint4*>(dstPesos);
    banco.escalas_base=reinterpret_cast<const float*>(dstEscalas);
    banco.mapa_base=reinterpret_cast<const int32_t*>(dstMapa);
    banco.linhas_base=particao.linhas_base_comum;
    banco.linhas_cauda=particao.linhas_cauda;
    ::megakernel::draft_podado::preparar_base_comum_compartilhada(
        reinterpret_cast<const uint4*>(peso.endereco),
        reinterpret_cast<const float*>(escala.endereco),
        banco.mapa_base,
        particao.linhas_base_comum,
        reinterpret_cast<uint4*>(dstPesos),
        reinterpret_cast<float*>(dstEscalas),
        80u,nullptr);
    HIPW(hipGetLastError());
    HIPW(hipDeviceSynchronize());
    return banco;
}

/**
 * Prepara a cabeça podada dos drafts unidos de uma sequência e devolve a função da cauda de texto.
 * @param h host
 * @param o opções
 * @param plano pesos
 * @param pd3 forma dos drafts unidos
 * @param v vínculos da sequência nessa forma
 * @param bytesProprios soma dos bytes próprios
 * @param vocabLogico limite exclusivo dos tokens aceitos no prompt pela cauda (vocab_size do checkpoint)
 * @param somente_cauda verdadeiro: o banco só tem as CAUDA_TEXTO linhas da cauda (exige o caminho rápido)
 * @param base_mxfp4_ativa verdadeiro: sincroniza na_base da cauda de texto com os IDs da base MXFP4 efetiva (A6)
 * @return std::function<void(const std::vector<int32_t>&)> cauda guiada pelo texto (vazia sem draft_selecao_texto)
 * @throws std::runtime_error: bancos fora do contrato, mapa ilegível ou falha HIP
 * @llmdoc A mesma preparação do servir_mtp (CABECA-PODADA-DRAFT), sobre os bancos da sequência: mapa e cópia bit a bit
 *   das linhas e escalas da lm_head completa, sem releitura nem conferência na subida (a cauda só é conferida por
 *   requisição com draft_selecao_conferir=sim); com draft_selecao_texto, a cauda é refeita por requisição
 *   da sequência. Cada sequência tem a própria cópia compacta (a cauda depende do prompt dela). A compactação por
 *   faixa (compactar_faixa_cabeca_podada) e a cauda rápida (montar_cauda_texto_podada) são as mesmas funções do
 *   servir_mtp, definidas no mk395_host.cpp.
 */
inline std::function<void(const std::vector<int32_t>&)> preparar_cabeca_podada_lote(Host& h,const Opcoes& o,
    const Plano& plano,const FormaLoteHIP& pd3,const VinculosLoteHIP& v,uint64_t& bytesProprios,int64_t vocabLogico,
    bool somente_cauda=false,bool base_mxfp4_ativa=false) {
    const auto ligacao3=[&](const char* nome)->const Ligacao* {
        const auto it=std::find_if(pd3.ls.begin(),pd3.ls.end(),[&](const Ligacao& l){return l.nome==nome;});
        return it==pd3.ls.end() ? nullptr : &*it;
    };
    const Ligacao* pesoPodado=ligacao3("global.draft.cabeca_podada.peso");
    const Ligacao* escalaPodada=ligacao3("global.draft.cabeca_podada.escala");
    const Ligacao* mapaPodado=ligacao3("global.draft.cabeca_podada.mapa");
    const bool podada3=pesoPodado || escalaPodada || mapaPodado;
    if(podada3!=!o.draft_selecao.empty())
        throw std::runtime_error("draft-passo-m1x3 com cabeça podada exige draft_selecao, e draft_selecao exige o programa podado");
    if(!podada3) return {};
    const uint64_t N=mapaPodado ? mapaPodado->elementos : 0,J=::megakernel::draft_podado::VOCABULARIO_PODADO;
    const uint64_t partes=N==32768 ? 80 : N==36992 ? 91 : N==49152 ? 120 : N==65536 ? 160 : N==69760 ? 171 : 0;
    constexpr uint64_t CAUDA_TEXTO=4224;
    const bool formaTexto=N==36992 || N==69760;
    if(!pesoPodado || !escalaPodada || !mapaPodado || !partes ||
       pesoPodado->categoria!="entrada" || pesoPodado->tipo!=3 || pesoPodado->elementos!=N*dimensoes_modelo::OCULTO ||
       escalaPodada->categoria!="entrada" || escalaPodada->tipo!=1 || escalaPodada->elementos!=N ||
       mapaPodado->categoria!="entrada" || mapaPodado->tipo!=4)
        throw std::runtime_error("bancos da cabeça podada do draft-passo-m1x3 fora do contrato (entrada INT8/F32/I32, N da tabela)");
    if(o.draft_selecao_texto!=formaTexto)
        throw std::runtime_error("draft_selecao_texto=sim vale só (e é obrigatório) com a cabeça podada de 36992 ou 69760 linhas");
    if(vocabLogico<=0 || vocabLogico>int64_t(dimensoes_modelo::VOCABULARIO))
        throw std::runtime_error("cabeça podada: vocabulário lógico do checkpoint fora do intervalo");
    const auto selecao=carregar_selecao_cabeca_draft(o.draft_selecao,o.draft_selecao_texto ? N-CAUDA_TEXTO : N);
    const auto& peso=plano.bancos.at(plano.exigir("global.lm_head.peso"));
    const auto& escala=plano.bancos.at(plano.exigir("global.lm_head.escala"));
    if(peso.dtype!="I8" || peso.forma!=forma_texto({dimensoes_modelo::VOCABULARIO,dimensoes_modelo::OCULTO}) ||
       peso.bytes<uint64_t(dimensoes_modelo::VOCABULARIO)*dimensoes_modelo::OCULTO ||
       escala.dtype!="F32_ESCALA" || escala.forma!=forma_texto({dimensoes_modelo::VOCABULARIO}) ||
       escala.bytes<uint64_t(dimensoes_modelo::VOCABULARIO)*4)
        throw std::runtime_error("bancos completos da cabeça draft fora do contrato INT8 por canal");
    const uint64_t pesoDestino=v.end.at(pesoPodado->buffer),escalaDestino=v.end.at(escalaPodada->buffer),
                   mapaDestino=v.end.at(mapaPodado->buffer);
    const uint64_t divergencias=alocar_banco_lote(h,256,"contadores da cabeça podada",bytesProprios);
    const uint64_t pesoCompleto=peso.endereco,escalaCompleta=escala.endereco;
    if(pesoCompleto%16!=0 || pesoDestino%16!=0)
        throw std::runtime_error("alinhamento de 16 B exigido para cópia uint4 da cabeça podada");
    const DestinoCabecaPodada destino{pesoCompleto,escalaCompleta,pesoDestino,escalaDestino,mapaDestino,divergencias};
    if(somente_cauda) {
        if(!o.draft_selecao_texto)
            throw std::runtime_error("cabeça podada somente_cauda exige draft_selecao_texto");
        std::vector<int32_t> mapaCauda(size_t(CAUDA_TEXTO),selecao.ids.back());
        HIPW(hipMemcpy(reinterpret_cast<void*>(mapaDestino),mapaCauda.data(),size_t(CAUDA_TEXTO)*4,hipMemcpyHostToDevice));
        compactar_faixa_cabeca_podada(destino,0,uint32_t(CAUDA_TEXTO),false,true);
    } else {
        std::vector<int32_t> mapa(selecao.ids);
        mapa.resize(N,selecao.ids.back());
        HIPW(hipMemcpy(reinterpret_cast<void*>(mapaDestino),mapa.data(),N*4,hipMemcpyHostToDevice));
        compactar_faixa_cabeca_podada(destino,0,uint32_t(N),false,true);  // subida: cópia uint4 sem releitura
    }
    std::printf("draft cabeca=%s tokens=%llu faixas=%llu selecao=%zu cauda_texto=%llu SHA256=%s alvo_cabeca=inteira "
                "manifesto_registro=%s%s\n",
        somente_cauda ? "podada3_cauda" : "podada3",(unsigned long long)N,(unsigned long long)partes,selecao.ids.size(),
        (unsigned long long)(N-selecao.ids.size()),selecao.SHA256.c_str(),
        o.draft_selecao_manifesto.empty() ? "-" : o.draft_selecao_manifesto.c_str(),marca_sequencia_stderr());
    std::fflush(stdout);
    if(!o.draft_selecao_texto) return {};
    std::vector<int32_t> base(selecao.ids);
    if(base_mxfp4_ativa && selecao.ids.size()>=256u) {
        const int32_t nBase=megakernel::host_win::cabeca_draft_mxfp4_linhas_alvo(int32_t(selecao.ids.size()));
        const auto indices=megakernel::host_win::selecionar_indices_base_cabeca_mxfp4(selecao.ids,nBase);
        base.clear();
        base.reserve(indices.size());
        for(const int32_t idx:indices) base.push_back(selecao.ids[size_t(idx)]);
    }
    return montar_cauda_texto_podada(destino,base,N-selecao.ids.size(),somente_cauda ? 0u : uint64_t(selecao.ids.size()),
                                     vocabLogico,false);
}

/**
 * Serve MTP em lote justaposto (serve_lote=<N>).
 *
 * @param h host
 * @param o opções admitidas (configuração de produção, rota GPU declarada ou a rota NPU exata da E3, sem
 *   prefill_prompt_tokens)
 * @param plano pesos carregados
 * @param cfg configuração do checkpoint
 * @param protocolo transporte das respostas
 * @return int zero depois do EOF e de todos os lotes concluídos
 * @throws std::runtime_error: binding fora do contrato, memória, captura, protocolo ou dispositivo
 * @throws std::exception: montagem, requisição ou fechamento da sessão E3 (só com as opções NPU)
 * @llmdoc Ordem do servir_mtp: bancos de todas as formas de todas as sequências, programas justapostos, origem zerada,
 *   reserva do prefill grande, sessão E3 única com as fachadas das vagas (só com as opções NPU), cabeças podadas,
 *   bancos do prefixo guardado de cada vaga (só com
 *   lote_prefixo_reaproveitado=vaga) e só então o nível quente (único, dimensionado depois de todos os bancos).
 *   Executores, laços e capturas depois do nível quente; a prontidão leva `lote=<N>` e, com o prefixo por vaga,
 *   ` prefixo=vaga`. Os bancos do prefixo são declarados antes dos laços, que os usam, e por isso são destruídos
 *   depois deles. Com lote_subconjuntos=j2j3, os J2/J3 são lidos junto do J4, pelo parser e pelo teto de tarefas (entram no limite de
 *   tarefas), ligados logo depois dos J4 aos bancos já alocados e capturados depois deles; o nível quente não muda,
 *   porque as capturas extras vêm depois dele. A prontidão não muda: a linha `serve lote subconjuntos=j2j3` vem antes.
 *   Com lote_drafts_juntos=sim e lote_subconjuntos=j2j3 juntos, a espera dos drafts é configurada (e validada), mas
 *   não age; a linha `serve lote drafts_juntos=sim ...` ganha no fim o campo ` espera_inerte=subconjuntos`.
 *   A sessão NPU e as fachadas também são declaradas antes dos executores (destruídas depois deles);
 *   no EOF, com a NPU, conferir_sessao_consumida precede concluir_E3_HOST. Com a NPU, a FronteiraLotePrefill é declarada
 *   depois de executores, laços, lote do decode e reserva do prefill grande: numa exceção ela espera o dono E3 antes
 *   de qualquer um deles ser destruído. Os executores dos J2/J3 (P6) e do draft-prefill em bloco (E01) não usam o
 *   plug: a NPU só entra no prefill grande de cada vaga.
 *   FALHA-E3-DPU: uma exceção do protocolo do lote (ou da conclusão de todas as vagas) sai antes na linha
 *   `FALHA-SERVE-HOST origem=lote` (relatar_falha_serve_HOST, do mk395_host.cpp), fica registrada na fronteira NPU
 *   (FronteiraLotePrefill::registrar_falha) e só então desenrola. Com a NPU, a espera da fronteira tem prazo: se o
 *   dono E3 continuar impedido no fim dele, a fronteira publica `FALHA-FRONTEIRA-E3` com essa exceção e encerra o
 *   processo com o código próprio (mk395_host.cpp, FronteiraLotePrefill).
 */
inline int servir_mtp_lote(Host& h,const Opcoes& o,const Plano& plano,const json::Valor& cfg,std::FILE* protocolo) {
    const uint32_t N=o.serve_lote;
    // Formas B1, uma vez.
    std::map<std::string,FormaLoteHIP> formas;
    const auto registrar=[&](const std::string& programa,const std::string& manifesto)->const std::string {
        auto f=carregar_forma_lote(plano,programa,manifesto);
        const std::string stem=f.stem;
        if(!formas.emplace(stem,std::move(f)).second) throw std::runtime_error("forma repetida no lote: "+stem);
        return stem;
    };
    const std::string s1=registrar(o.programa,o.manifesto),s4=registrar(o.programa_mtp,o.manifesto_mtp),
                      sd=registrar(o.programa_draft,o.manifesto_draft),sp=registrar(o.programa_publicar,o.manifesto_publicar),
                      sd3=registrar(o.programa_draft3,o.manifesto_draft3);
    const bool temCabecaPodadaDraft = std::any_of(formas.at(sd3).ls.begin(),formas.at(sd3).ls.end(),[](const Ligacao& l){
        return l.nome=="global.draft.cabeca_podada.mapa";
    });
    // Frente E (N >= 2): desacopla o re-draft fundido para todas as vagas convergirem no tronco
    // draft-passo-m1x3-podada-j{2,3,4}. Em B1 (N == 1), mantém o re-draft fundido ativo (menos 1 lançamento por passo).
    const bool desacoplarRedraftDraftM16 = (N >= 2u) && temCabecaPodadaDraft && o.prefill_grande > 0u;
    const bool usar_redraft_fundido=!o.programa_draft3_redraft.empty() && !desacoplarRedraftDraftM16;
    std::map<uint32_t,std::string> sr;  // r<k>
    std::set<std::string> sr_omitidas;
    for(uint32_t k=1;k<=3;++k) {
        const std::string nomeR="draft-passo-m1x3-r"+std::to_string(k);
        if(usar_redraft_fundido) {
            const auto base=std::filesystem::path(o.programa_draft3_redraft)/nomeR;
            sr[k]=registrar(base.string()+".mkg1",base.string()+".tsv");
        } else {
            sr_omitidas.insert(nomeR);
        }
    }
    std::map<uint32_t,std::string> sm;  // redraft-m<M>
    {
        std::vector<uint32_t> ms;
        for(uint32_t m=1;m<=8;++m) ms.push_back(m);
        ms.insert(ms.end(),o.draft_prefill_formas.begin(),o.draft_prefill_formas.end());
        for(const auto m:ms) {
            const auto base=std::filesystem::path(o.redraft_diretorio)/("redraft-m"+std::to_string(m));
            sm[m]=registrar(base.string()+".mkg1",base.string()+".tsv");
        }
    }
    const auto& F1=formas.at(s1);const auto& F4=formas.at(s4);const auto& Fd=formas.at(sd);
    const auto& Fp=formas.at(sp);const auto& Fd3=formas.at(sd3);
    std::map<std::string,FormaLoteHIP> programasJ4;
    // LOTE-PESOS-P6 (lote_subconjuntos=j2j3): J2 e J3 do plano, um MKG1 por (n, forma), compartilhado pelos executores
    // dos subconjuntos (o ExecutorHIP guarda MKG1, vínculos e ligações por referência).
    std::map<std::pair<uint32_t,std::string>,FormaLoteHIP> programasSub;
    const bool kvFp8 = (o.kv_cache == "fp8");
    const bool mtpDensasMxfp4 = (o.gdn_mxfp4 == 5 || o.gdn_mxfp4 == 6);
    const bool temArenaM8BLote = (o.prefill_grande > 0 || o.prefill_M8B_maximo > 0);
    // Fase 3/4: Pool paginado compartilhado de KV QSA entre todas as vagas e árvore Radix (BF16 δ = 0 padrão ou opt-in FP8).
    const bool usarPoolPaginasQSA = (o.lote_kv_paginas != 0) && temArenaM8BLote && temCabecaPodadaDraft;
    if (kvFp8 && !usarPoolPaginasQSA)
        throw std::runtime_error("kv_cache=fp8 exige pool compartilhado KV QSA ativo (ArenaM8B + cabeça podada)");
    const auto stemMtpPersistenteProibido = [&](const std::string& nome) -> bool {
        if(!mtpDensasMxfp4 && !kvFp8 && !usarPoolPaginasQSA) return false;
        if(nome == sd) return true;
        for(const auto& [mSm, stemSm] : sm) {
            (void)mSm;
            if(nome == stemSm) return true;
        }
        return false;
    };
    if(N==4) {
        // Formas citadas pelo plano J<n>: o re-draft fundido omitido pelo argv (sr_omitidas) fica de fora; forma sem o
        // B1 carregado é erro, porque o J<n> se liga aos bancos pela vista do B1 da mesma forma.
        const auto formas_do_plano=[&](uint32_t n) {
            std::vector<std::string> r;
            for(const auto& nome:ler_plano_lote(o.lote_programas,n)) {
                if(sr_omitidas.count(nome)) continue;
                if(stemMtpPersistenteProibido(nome)) continue;
                if(!formas.count(nome))
                    throw std::runtime_error("forma "+nome+" do plano J"+std::to_string(n)+" sem programa B1 no argv");
                r.push_back(nome);
            }
            return r;
        };
        const auto planoJ4=formas_do_plano(4);
        size_t maximo=0;
        for(const auto& [nome,forma]:formas)
            maximo=std::max(maximo,carregar_grafo_bytes(forma.raw,mk_limite_tarefas()).tarefas.size());
        for(const auto& nome:planoJ4) {
            const auto base=std::filesystem::path(o.lote_programas)/(nome+"-j4");
            auto programa=carregar_forma_lote(plano,base.string()+".mkg1",base.string()+".tsv");
            const size_t tarefas=conferir_forma_lote(formas.at(nome),programa,4);
            maximo=std::max(maximo,tarefas);
            std::printf("serve lote programa_J4=%s tarefas=%zu buffers=%zu\n",nome.c_str(),tarefas,programa.ls.size());
            programasJ4.emplace(nome,std::move(programa));
        }
        for(const uint32_t n:{2u,3u}) {
            for(const auto& nome:formas_do_plano(n)) {
                const auto base=std::filesystem::path(o.lote_programas)/(nome+"-j"+std::to_string(n));
                auto programa=carregar_forma_lote(plano,base.string()+".mkg1",base.string()+".tsv");
                const size_t tarefas=conferir_forma_lote(formas.at(nome),programa,n);
                maximo=std::max(maximo,tarefas);
                std::printf("serve lote programa_J%u=%s tarefas=%zu buffers=%zu\n",n,nome.c_str(),tarefas,
                            programa.ls.size());
                programasSub.emplace(std::make_pair(n,nome),std::move(programa));
            }
        }
        // O parser usa tarefas < limite, e o configurador aceita no mínimo o teto legado.
        const auto limite=std::max(megakernel::host::LIMITE_TAREFAS_PADRAO,uint32_t(maximo+1));
        mk(mk_configurar_limite_tarefas(h.s,limite),h.s,"mk_configurar_limite_tarefas(J4)");
        std::printf("serve limite_tarefas=%u origem=J4\n",limite);
    }
    const auto b1=achar_buffers_serve(F1.ls,1),b4=achar_buffers_serve(F4.ls,4);
    if(!b1.engram() || !b4.engram() || b1.slots_engram()!=b4.slots_engram())
        throw std::runtime_error("MTP exige Engram completo e mesmo S nas duas formas target");
    const uint64_t S_programa=b1.slots_engram();
    const bool alvoTodoNaDLL = temArenaM8BLote && (o.gdn_mxfp4 != 0 || o.mxfp4_delta_e8m0 || kvFp8 || usarPoolPaginasQSA);
    if(o.quente_linhas && (alvoTodoNaDLL ? (o.quente_linhas < S_programa) : (o.quente_linhas != S_programa)))
        throw std::runtime_error("quente_linhas diferente do programa MTP");
    const uint64_t S = o.quente_linhas ? o.quente_linhas : S_programa;
    const int32_t cap=int32_t(cap_resolvido(o,F1.ls));
    if(cap<8 || cap_do_programa(F4.ls)!=cap) throw std::runtime_error("CAP M1/M4 incompatível");
    const auto estadoPar=[](const std::vector<Ligacao>& ls,const Ligacao& l)->const Ligacao* {
        const auto par=std::find_if(ls.begin(),ls.end(),[&](const Ligacao& d){return d.nome==l.nome;});
        if(par==ls.end() || par->categoria!="estado" || par->tipo!=l.tipo || par->elementos!=l.elementos ||
           par->bytes!=l.bytes || par->imutavel!=l.imutavel)
            return nullptr;
        return &*par;
    };
    const size_t estadosDraft=size_t(std::count_if(Fd.ls.begin(),Fd.ls.end(),[](const Ligacao& l){return l.categoria=="estado";}));
    // Base comum única da cabeça podada (seqs[0] guarda base + cauda; seqs[1..N-1] alocam apenas a cauda de 4224 linhas).
    const bool deduparBaseCabeca = temCabecaPodadaDraft && o.draft_selecao_texto && N >= 2u && temArenaM8BLote;
    // Reciclagem de VRAM dos buffers `temporario` de formas MKG1 inativas (substituídas por executores dedicados na DLL
    // ou proibidas em persistente.hsaco): preserva 100% dos estados, entradas, saídas e ponteiros de ponte entre fases.
    const auto formaPersistenteInativa = [&](const std::string& nome) -> bool {
        if(nome == s4) return temArenaM8BLote;
        if(nome == sd3 || nome == sp) return temArenaM8BLote && temCabecaPodadaDraft;
        for(const auto& [rK, stemSr] : sr) {
            (void)rK;
            if(nome == stemSr) return temArenaM8BLote && temCabecaPodadaDraft;
        }
        if(nome == s1) return (o.gdn_mxfp4 != 0 || o.mxfp4_delta_e8m0 || kvFp8 || usarPoolPaginasQSA);
        if(nome == sd) return mtpDensasMxfp4 || kvFp8 || usarPoolPaginasQSA;
        return false;
    };
    const auto ehTemporarioMKG1Reciclavel = [&](const std::string& stemNome, const Ligacao& l) -> bool {
        if(!formaPersistenteInativa(stemNome)) return false;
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
            if(ehTemporarioMKG1Reciclavel(stemNome, l)) {
                maxBytesTempInativo = std::max(maxBytesTempInativo, l.bytes);
                bytesTempInativoPoupados += uint64_t(N) * prefill_grande::alinhar_bytes(l.bytes);
            }
        }
    }
    constexpr uint64_t CAUDA_TEXTO_PODADA = 4224u;
    uint64_t bytes_proprios=0,escalaEngramLote=0;
    uint64_t scratchTempInativo = 0u;
    if(maxBytesTempInativo > 0u) {
        scratchTempInativo = alocar_banco_lote(h, maxBytesTempInativo, "scratch.temporario_mkg1_inativo", bytes_proprios);
        const uint64_t alocadoAlinhado = prefill_grande::alinhar_bytes(maxBytesTempInativo);
        const uint64_t liquidoPoupado = (bytesTempInativoPoupados > alocadoAlinhado)
            ? (bytesTempInativoPoupados - alocadoAlinhado)
            : 0u;
        std::printf("serve lote scratch_temporario_inativo_mb=%.2f vram_poupada_mb=%.2f\n",
                    double(alocadoAlinhado) / (1024.0 * 1024.0), double(liquidoPoupado) / (1024.0 * 1024.0));
    }
    // Bancos físicos compartilhados do pool paginado KV QSA (Fase 3/4).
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
    const auto elementosBancoPoolQSA = [&](const std::string& nome, uint32_t paginas) -> uint64_t {
        if (termina_com(nome, ".k_cache") || termina_com(nome, ".v_cache")) {
            return kvFp8
                ? (f3_qsahc::kv_fp8_bytes_totais_banco(paginas) / 2ull)
                : (uint64_t(paginas) * 16ull * uint64_t(dimensoes_modelo::ATENCAO_DIM_KV));
        }
        if (termina_com(nome, ".compressed_key_cache"))
            return uint64_t(paginas) * 4ull * uint64_t(dimensoes_modelo::INDEXADOR_DIM_CABECA);
        return 0ull;
    };
    std::unique_ptr<megakernel::host_win::GerenciadorPoolPaginasQSA> poolPaginasQSA;
    std::map<std::string, uint64_t> bancosPoolKV;
    uint32_t paginasPoolQSA = 0u;
    if (usarPoolPaginasQSA) {
        const uint64_t paginasPorVaga = uint64_t(o.contexto) / 16ull;
        const uint64_t desejadas = uint64_t(N) * paginasPorVaga;
        const uint64_t bytesPorPag = megakernel::host_win::GerenciadorPoolPaginasQSA::bytes_por_pagina_modelo(kvFp8);
        const uint64_t bytesPorPagBf16 = megakernel::host_win::GerenciadorPoolPaginasQSA::bytes_por_pagina_modelo(false);
        if (o.lote_kv_paginas > 0) {
            if (o.lote_kv_paginas < 256)
                throw std::invalid_argument("pool KV compartilhado: lote_kv_paginas deve ser >= 256 (recebido=" +
                                            std::to_string(o.lote_kv_paginas) + ")");
            paginasPoolQSA = uint32_t(o.lote_kv_paginas);
        } else {
            uint64_t livreGpu = 0, totalGpu = 0;
            bool viaDX = false;
            const bool infoOk = engram::consultar_folga_gpu_real(livreGpu, totalGpu, viaDX);
            size_t hipLivre = 0, hipTotal = 0;
            const bool hipOk = (hipMemGetInfo(&hipLivre, &hipTotal) == hipSuccess);
            const uint64_t slotsRadixEst = o.lote_prefixo_vaga
                ? uint64_t(o.lote_radix_slots >= 0 ? o.lote_radix_slots : 6) : 0ull;
            const uint64_t fixosAloc =
                S * uint64_t(dimensoes_modelo::ENGRAM_LARGURA)
                + (1400ull << 20)                                       // arenas M8B + draft_bloco + triagem lm_head + DFlash2
                + uint64_t(N) * (320ull << 20)                          // recorrentes + guarda prefixo por vaga
                + (o.torre_visao.empty() ? 0ull : (1400ull << 20))      // torre de visão
                + slotsRadixEst * (150ull << 20)                        // slots recorrentes Radix zero-copy (~144 MiB)
                + (512ull << 20);                                       // margem física segura
            // Dois tetos independentes:
            // (1) DXCore: dimensionar_nivel_quente(2 GiB, S, ...) exige folga DXCore >= S*160 + 2 GiB de reserva.
            // (2) hipMemGetInfo no ROCm 10.2 Windows WDDM acima de 64 GiB (~2x): alocações reais <= hipLivre / 2.
            const uint64_t fixosDX = fixosAloc + (2ull << 30);
            const uint64_t folgaDX = (infoOk && livreGpu > fixosDX) ? (livreGpu - fixosDX) : 0ull;
            const uint64_t folgaHip = (hipOk && uint64_t(hipLivre) / 2ull > fixosAloc)
                ? (uint64_t(hipLivre) / 2ull - fixosAloc) : 0ull;
            const uint64_t folgaKV = (infoOk && hipOk)
                ? std::min<uint64_t>(folgaDX, folgaHip)
                : (infoOk ? folgaDX : folgaHip);
            const uint64_t cabem = folgaKV / bytesPorPag;
            paginasPoolQSA = uint32_t(std::min<uint64_t>(desejadas, cabem));
            if (paginasPoolQSA < 256u)
                throw std::runtime_error("pool KV compartilhado: folga insuficiente para o mínimo de 256 páginas (folgaKV=" +
                                         std::to_string(folgaKV) + ")");
        }
        poolPaginasQSA = std::make_unique<megakernel::host_win::GerenciadorPoolPaginasQSA>(N, o.contexto, paginasPoolQSA);
        auto alocarBancoPool = [&](const Ligacao& l) {
            if (l.categoria != "estado" || !ehKvPoolQSA(l.nome) || bancosPoolKV.count(l.nome)) return;
            const uint64_t bytesBanco = bytesBancoPoolQSA(l.nome, paginasPoolQSA);
            const uint64_t endBanco = alocar_banco_lote(h, bytesBanco, l.nome + ".pool_kv", bytes_proprios);
            bancosPoolKV.emplace(l.nome, endBanco);
            megakernel::host_win::BancoPoolQSA desc{};
            desc.endereco = endBanco;
            if (termina_com(l.nome, ".k_cache") || termina_com(l.nome, ".v_cache")) {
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
        };
        for (const auto& l : F1.ls) alocarBancoPool(l);
        for (const auto& l : Fd.ls) alocarBancoPool(l);
        const double gibPool = double(uint64_t(paginasPoolQSA) * bytesPorPag) / 1073741824.0;
        const double gibPrivado = double(desejadas * bytesPorPagBf16) / 1073741824.0;
        std::printf("serve lote kv_cache=%s pool_kv_qsa paginas=%u/%llu (%.2f GiB vs %.2f GiB privado_bf16, poupado=%.2f GiB)\n",
                    kvFp8 ? "fp8" : "bf16", paginasPoolQSA, (unsigned long long)desejadas, gibPool, gibPrivado,
                    std::max(0.0, gibPrivado - gibPool));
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
    // Bancos de cada sequência: as regras do servir_mtp, uma vez por sequência.
    for(uint32_t k=0;k<N;++k) {
        auto& q=seqs[k];
        q.seq=k;
        for(const auto& [stem,f]:formas) q.v[stem]={std::vector<uint64_t>(f.ls.size(),0),std::vector<VinculoGPU>(f.ls.size())};
        const auto ligar=[&](const std::string& stem,const Ligacao& l,uint64_t endereco) {
            if(!endereco) throw std::runtime_error("binding do lote sem banco: "+l.nome);
            uint64_t elemFisico = l.elementos;
            if (l.categoria == "estado" && ehRawKeyCache(l.nome) &&
                l.elementos > dimensoes_modelo::QSA_ANEL_RAW_ELEMENTOS) {
                elemFisico = dimensoes_modelo::QSA_ANEL_RAW_ELEMENTOS;
            } else if (poolPaginasQSA && l.categoria == "estado" && ehKvPoolQSA(l.nome)) {
                elemFisico = elementosBancoPoolQSA(l.nome, paginasPoolQSA);
            }
            if (poolPaginasQSA && termina_com(l.nome, ".qsa.tabela")) {
                poolPaginasQSA->registrar_tabela_device(k, endereco);
            }
            q.v[stem].end[l.buffer]=endereco;q.v[stem].vs[l.buffer]={endereco,elemFisico,l.tipo,l.imutavel?1u:0u};
        };
        const auto peso=[&](const Ligacao& l) { return plano.bancos.at(size_t(l.banco_plano)).endereco; };
        std::map<std::string,uint64_t> estadosAlvo;
        for(const auto* stem:{&s1,&s4}) for(const auto& l:formas.at(*stem).ls) {
            if(l.nome=="global.engram.nivel_quente") continue;
            uint64_t e=0;
            if(!l.proprio) e=peso(l);
            else if(N==4 && l.nome=="global.engram.escala") {
                if(l.categoria!="entrada" || l.tipo!=1 || l.elementos!=1)
                    throw std::runtime_error("escala comum do Engram fora de F32[1]");
                if(!escalaEngramLote) escalaEngramLote=alocar_banco_lote(h,l.bytes,l.nome,bytes_proprios);
                e=escalaEngramLote;
            } else if(l.categoria=="estado" && bancosPoolKV.count(l.nome)) {
                e=bancosPoolKV.at(l.nome);
                estadosAlvo.emplace(l.nome,e);
            } else if(l.categoria=="estado" && estadosAlvo.count(l.nome)) {
                if(!estadoPar(F1.ls,l)) throw std::runtime_error("estado alvo M1/M4 incompatível: "+l.nome);
                e=estadosAlvo.at(l.nome);
            } else if(scratchTempInativo && ehTemporarioMKG1Reciclavel(*stem, l)) {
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
                       : ((scratchTempInativo && ehTemporarioMKG1Reciclavel(sd, l))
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
                    if(!par) throw std::runtime_error(std::string("estado ")+rotulo+" sem par exato no draft M1: "+l.nome);
                    e=q.v[sd].end.at(par->buffer);++compartilhados;
                } else if(!l.proprio) e=peso(l);
                else if(scratchTempInativo && ehTemporarioMKG1Reciclavel(stem, l)) e=scratchTempInativo;
                else e=alocar_banco_lote(h,l.bytes,l.nome,bytes_proprios);
                ligar(stem,l,e);
            }
            return compartilhados;
        };
        for(const auto& [m,stem]:sm)
            if(comoDraft(stem,"redraft",nullptr)!=4) throw std::runtime_error("redraft não compartilha exatamente quatro caches QSA");
        const auto especialCabeca=[&](const Ligacao& l)->uint64_t {
            if(!deduparBaseCabeca || k==0u) return 0u;
            if(l.nome=="global.draft.cabeca_podada.peso")
                return alocar_banco_lote(h,CAUDA_TEXTO_PODADA*dimensoes_modelo::OCULTO,l.nome,bytes_proprios);
            if(l.nome=="global.draft.cabeca_podada.escala")
                return alocar_banco_lote(h,CAUDA_TEXTO_PODADA*sizeof(float),l.nome,bytes_proprios);
            if(l.nome=="global.draft.cabeca_podada.mapa")
                return alocar_banco_lote(h,CAUDA_TEXTO_PODADA*sizeof(int32_t),l.nome,bytes_proprios);
            return 0u;
        };
        if(comoDraft(sd3,"dos drafts unidos",especialCabeca)!=estadosDraft)
            throw std::runtime_error("drafts unidos não compartilham o conjunto de estados do draft M1");
        const auto hv=std::find_if(F4.ls.begin(),F4.ls.end(),[](const Ligacao& l){return l.nome=="global.hyper_connection_mixer.hyper_input";});
        if(hv==F4.ls.end() || hv->tipo!=1 || hv->elementos!=4ull*REDRAFT_LARGURA_HIDDEN)
            throw std::runtime_error("verify sem o hidden F32[4,10240] que o re-draft fundido lê");
        const uint64_t hiddenVerify=q.v[s4].end.at(hv->buffer),bytesLinha=uint64_t(REDRAFT_LARGURA_HIDDEN)*sizeof(float);
        for(const auto& [r,stem]:sr) {
            size_t linhas=0,podados=0;
            const auto especial=[&,r=r](const Ligacao& l)->uint64_t {
                if(l.nome.rfind("global.draft.cabeca_podada.",0)==0) {
                    const auto par=std::find_if(Fd3.ls.begin(),Fd3.ls.end(),[&](const Ligacao& d){return d.nome==l.nome;});
                    if(par==Fd3.ls.end() || par->categoria!=l.categoria || par->tipo!=l.tipo || par->elementos!=l.elementos)
                        throw std::runtime_error("cabeça podada do re-draft fundido sem par no draft-passo-m1x3: "+l.nome);
                    ++podados;return q.v[sd3].end.at(par->buffer);
                }
                if(l.nome=="global.redraft.hyper_input" || l.nome=="global.hyper_connection_mixer.hyper_input") {
                    const bool residuo=l.nome=="global.redraft.hyper_input";
                    if(l.categoria!="entrada" || !l.imutavel || l.tipo!=1 ||
                       l.elementos!=(residuo ? uint64_t(r) : 1ull)*REDRAFT_LARGURA_HIDDEN)
                        throw std::runtime_error("binding de linha do verify fora do contrato: "+l.nome);
                    ++linhas;return hiddenVerify+(residuo ? 0 : uint64_t(r)*bytesLinha);
                }
                return 0;
            };
            if(comoDraft(stem,"dos drafts unidos com re-draft",especial)!=estadosDraft || linhas!=2 || (podados && podados!=3))
                throw std::runtime_error("drafts unidos com re-draft sem as linhas do verify, os estados do draft M1 ou a cabeça podada");
        }
        for(const auto& l:Fp.ls) {
            const auto it=std::find_if(F4.ls.begin(),F4.ls.end(),[&](const Ligacao& v){return v.nome==l.nome;});
            if(it==F4.ls.end() || it->tipo!=l.tipo || it->elementos!=l.elementos || l.categoria=="peso")
                throw std::runtime_error("publicador sem buffer compatível do verify: "+l.nome);
            ligar(sp,l,q.v[s4].end.at(it->buffer));
        }
    }
    if(bytesAnelRawPoupados > 0u) {
        std::printf("serve lote anel_raw_qsa_tokens=%d vram_poupada_mb=%.2f\n",
                    dimensoes_modelo::QSA_ANEL_RAW_TOKENS,
                    double(bytesAnelRawPoupados) / (1024.0 * 1024.0));
    }
    // Programas justapostos: cada buffer no banco da sequência dona (vista pelo B1).
    struct ConjuntoHIP { std::string stem; FormaLoteHIP f; VinculosLoteHIP v; std::vector<VistaB1> vistas;
                         std::unique_ptr<ExecutorServe> ex; std::function<void()> capturar;
                         std::function<std::pair<uint64_t,double>()> resumo; };
    std::vector<ConjuntoHIP> conjuntos;
    if(!o.lote_programas.empty()) for(const auto& [stem,f]:formas) {
        if((o.gdn_mxfp4 || o.mxfp4_delta_e8m0 || poolPaginasQSA) && stem == s1) continue;  // s1 não é justaposto com pool KV / -fast / Delta-E8M0
        if(stemMtpPersistenteProibido(stem)) continue;  // modos 5/6: redraft-m* roda por ExecutorRedraftAvulsoHIP na DLL
        const auto base=std::filesystem::path(o.lote_programas)/(stem+"-j"+std::to_string(N));
        if(N==4 ? !programasJ4.count(stem) : !std::filesystem::exists(base.string()+".mkg1")) continue;
        ConjuntoHIP c;
        c.stem=stem;
        c.f=N==4 ? std::move(programasJ4.at(stem)) : carregar_forma_lote(plano,base.string()+".mkg1",base.string()+".tsv");
        std::vector<uint32_t> todas(N);
        for(uint32_t k=0;k<N;++k) todas[k]=k;
        c.v=ligar_conjunto_lote(c.f.ls,f.ls,stem,todas,seqs,N,c.vistas);
        std::printf("serve lote programa_justaposto=%s buffers=%zu sequencias=%u\n",stem.c_str(),c.f.ls.size(),N);
        conjuntos.push_back(std::move(c));
    }
    // LOTE-PESOS-P6: um conjunto por par e por trinca de vagas em cada forma do plano, sobre o MKG1 compartilhado.
    struct SubconjuntoHIP { std::string stem; const FormaLoteHIP* f=nullptr; std::vector<uint32_t> vagas; VinculosLoteHIP v;
                            std::vector<VistaB1> vistas; std::unique_ptr<ExecutorServe> ex; std::function<void()> capturar;
                            std::function<std::pair<uint64_t,double>()> resumo; };
    std::vector<SubconjuntoHIP> subconjuntos;
    for(const auto& [chave,programa]:programasSub) {
        if((o.gdn_mxfp4 || o.mxfp4_delta_e8m0 || poolPaginasQSA) && chave.second == s1) continue;  // s1 não é subconjunto com pool KV / -fast / Delta-E8M0
        if(stemMtpPersistenteProibido(chave.second)) continue;
        for(const auto& vagas:subconjuntos_de_vagas(N,chave.first)) {
        SubconjuntoHIP s;
        s.stem=chave.second;s.f=&programa;s.vagas=vagas;
        s.v=ligar_conjunto_lote(programa.ls,formas.at(s.stem).ls,s.stem,vagas,seqs,N,s.vistas);
        std::printf("serve lote programa_subconjunto=%s-j%u vagas=%s buffers=%zu\n",s.stem.c_str(),chave.first,
                    rotulo_vagas(vagas).c_str(),programa.ls.size());
        subconjuntos.push_back(std::move(s));
    }
    }
    size_t zeros_bytes=0;
    for(const auto& [stem,f]:formas) for(const auto& l:f.ls) if(l.categoria=="estado") {
        if(poolPaginasQSA && ehKvPoolQSA(l.nome)) continue;
        const uint64_t b = (ehRawKeyCache(l.nome) && l.bytes > dimensoes_modelo::QSA_ANEL_RAW_BYTES)
            ? dimensoes_modelo::QSA_ANEL_RAW_BYTES : l.bytes;
        zeros_bytes=std::max<size_t>(zeros_bytes,size_t(prefill_grande::alinhar_bytes(b)));
    }
    const void* zeros=zeros_bytes ? reinterpret_cast<const void*>(h.copiar(nullptr,zeros_bytes)) : nullptr;
    HIPW(hipDeviceSynchronize());
    ReservaPrefillGrandeHIP reservaGrande(h,o);
    // NPU-LOTE-B4: com as opções NPU, a sessão E3 única nasce aqui (BOs XRT antes do dimensionamento do Engram, a ordem
    // da E3) e cada vaga recebe a sua fachada; sem elas, plugE3 é nulo e nada disso existe.
    const auto plugE3=criar_plug_prefill_E3(h,o,plano,reservaGrande);
    std::unique_ptr<SessaoNPULote> sessaoNPU;
    std::vector<std::unique_ptr<PlugPrefillE3Vaga>> fachadasNPU;
    if(plugE3) {
        sessaoNPU=std::make_unique<SessaoNPULote>(*plugE3);
        for(uint32_t k=0;k<N;++k) fachadasNPU.push_back(std::make_unique<PlugPrefillE3Vaga>(*sessaoNPU,k));
        std::printf("serve lote NPU sessao=aberta_unica vagas=%u\n",N);
    }
    const int64_t vocab=cfg["vocab_size"].inteiro(),eos=cfg["eos_token_id"].inteiro();
    const bool baseCabecaMXFP4Ativa=temCabecaPodadaDraft && reservaGrande.arena!=0 && reservaGrande.bytes>0 &&
                                    megakernel::host_win::cabeca_draft_mxfp4_ativa();
    for(auto& q:seqs) {
        sequencia_lote_stderr=int(q.seq);
        q.cabecaTexto=preparar_cabeca_podada_lote(h,o,plano,Fd3,q.v.at(sd3),bytes_proprios,vocab,
                                                  deduparBaseCabeca && q.seq>0u,baseCabecaMXFP4Ativa);
    }
    sequencia_lote_stderr=-1;
    // VAGAS-ADAPTATIVO: banco do prefixo guardado de cada vaga (antes do nível quente).
    std::vector<std::unique_ptr<GuardaPrefixoHIP>> guardasPrefixo;
    if(o.lote_prefixo_vaga)
        for(auto& q:seqs) guardasPrefixo.push_back(std::make_unique<GuardaPrefixoHIP>(h,F1.ls,q.v.at(s1).end));
    // VAGA-SOZINHA (DIFF-8K-262K P2, lote_estacionamento_sozinha=<teto>): bancos do draft-prefill estacionado, comuns às
    // vagas, pela mesma reserva da sessão aberta da E3 (maior prompt = contexto − 1, linhas do pedaço M8B), antes do
    // nível quente. O protocolo libera o estacionamento só para a vaga sozinha e adia só as últimas linhas que cabem nos
    // bancos de fato reservados (planoTexto.estacionamento_sozinha; ServeLoteJustapostoT::atender_prompt).
    if(o.lote_estacionamento_sozinha)
        reservaGrande.reservar_residuos_draft(h,{o.contexto-1},capacidade_tokens_prefill(o),o.lote_estacionamento_sozinha);
    // DRAFT-PREFILL-BLOCO sempre ativo no lote: uma arena e um par de eventos para as N vagas, antes do nível quente.
    ReservaDraftPrefillBlocoHIP reservaDraftBloco;
    reservaDraftBloco.reservar(h.s,capacidade_tokens_prefill(o),LoteDraftPrefillHIP::segmentos_lote(
        capacidade_tokens_prefill(o),reservaGrande.residuosDraftEstacionado.size()));
    // VISAO-PREFILL (imagem_linhas_max): bancos da entrada multimodal de cada vaga, antes do nível quente.
    std::vector<std::unique_ptr<PublicadorMultimodalHIP>> publicadoresMultimodal;
    if(o.imagem_linhas_max)
        for(uint32_t k=0;k<N;++k)
            publicadoresMultimodal.push_back(std::make_unique<PublicadorMultimodalHIP>(h.s,o.contexto,o.imagem_linhas_max));
    // VISAO-PREFILL (torre_visao): torre de visão comum às vagas, carregada do shard próprio nesta troca (a DLL é a
    // dona do banco) e com a memória da maior chamada (imagem_linhas_max) reservada aqui, antes do nível quente: sem
    // espaço, a troca falha na abertura. A fonte `pixels` vira vetores na publicação de cada vaga.
    std::unique_ptr<TorreVisaoServeHIP> torreVisao;
    if(!o.torre_visao.empty()) {
        torreVisao=std::make_unique<TorreVisaoServeHIP>(o.torre_visao,o.imagem_linhas_max);
        for(auto& publicador:publicadoresMultimodal) publicador->ligar_torre(*torreVisao);
    }
    std::unique_ptr<megakernel::host_win::BancoDeltaE8M0SessaoHIP> bancoDeltaE8M0;
    if(o.mxfp4_delta_e8m0) {
        bancoDeltaE8M0=std::make_unique<megakernel::host_win::BancoDeltaE8M0SessaoHIP>(plano);
    }
    const uint64_t minimo_engram=N==4 ? uint64_t(ENGRAM_CABECAS)*std::max({N*4,o.prefill_grande,o.prefill_M8B_maximo}) :
        std::max<uint64_t>(64,uint64_t(o.prefill_grande)*ENGRAM_CABECAS);
    const auto conta=engram::dimensionar_nivel_quente(2ull<<30,S,minimo_engram);
    const uint64_t quente_bytes_alinhados=(conta.bytes+255)/256*256;
    const uint64_t quente_end=mk_alocar(h.s,quente_bytes_alinhados);
    if(!quente_end) throw std::runtime_error(std::string("nível quente do lote: ")+mk_erro(h.s));
    HIPW(hipMemset(reinterpret_cast<void*>(quente_end),0,size_t(quente_bytes_alinhados)));
    engram::TabelaPLE tabela(o.pesos);
    const size_t numStagings=o.engram_quente_stagings ? size_t(o.engram_quente_stagings) : size_t(N);
    engram::NivelQuente quente(S,tabela.linhas(),reinterpret_cast<uint8_t*>(quente_end),numStagings,true);
    (void)registrar_memoria_GPU(h,"MTP_LOTE_apos_NivelQuente");
    // Frente F (Radix Prefix Cache compartilhado): declarado aqui para preservar a ordem de destruição, mas alocado
    // somente após todos os executores obrigatórios (planos de triagem lm_head, DFlash2, verify/draft M16) e capturas.
    std::unique_ptr<megakernel::host_win::ArvorePrefixoRadixHIP> arvoreRadix;
    const float escala=tabela.escala();
    const auto engramNoPrograma=[&](const std::vector<Ligacao>& ls,VinculosLoteHIP& v) {
        for(const auto& l:ls) {
            if(l.nome=="global.engram.nivel_quente") { v.end[l.buffer]=quente_end;v.vs[l.buffer]={quente_end,l.elementos,l.tipo,1}; }
            if(l.nome=="global.engram.escala") mk(mk_escrever(h.s,v.end[l.buffer],&escala,4),h.s,"escala Engram do lote");
        }
    };
    for(auto& q:seqs) for(const auto* stem:{&s1,&s4}) engramNoPrograma(formas.at(*stem).ls,q.v.at(*stem));
    for(auto& c:conjuntos) engramNoPrograma(c.f.ls,c.v);
    for(auto& s:subconjuntos) engramNoPrograma(s.f->ls,s.v);
    PaginasQSA paginasDraft;paginasDraft.preparar(int32_t(o.contexto));
    auto tabelaDraft=paginasDraft.tabela_programa((uint64_t(o.contexto)+15)/16,int32_t(o.contexto)-1);
    if(poolPaginasQSA) {
        for(size_t i=0;i<tabelaDraft.size();++i) tabelaDraft[i]=int32_t(i%paginasPoolQSA);
    }
    // Executores B1 de cada sequência (os bancos dela) e coordenador.
    uint32_t bonus_publicacao=UINT32_MAX;
    for(const auto& l:Fp.ls) if(l.nome=="mtp.num_bonus") bonus_publicacao=l.buffer;
    if(bonus_publicacao==UINT32_MAX) throw std::runtime_error("publicador sem mtp.num_bonus");
    std::vector<ExecucaoSequenciaLoteHIP> exs(N);
    for(uint32_t k=0;k<N;++k) for(auto& [stem,f]:formas) {
        const bool alvo=stem==s1 || stem==s4;
        auto& v=seqs[k].v.at(stem);
        auto ex=std::make_unique<ExecutorHIP>(h,f.raw,v.vs,f.ls,v.end,alvo ? &tabela : nullptr,
                                              alvo ? &quente : nullptr,eos,o.modo_serve,zeros,zeros_bytes,false);
        exs[k].ex.emplace(stem,std::move(ex));
    }
    // Verify dedicado hipGraph_t fatiado na ArenaM8B (V ∈ {1, 2, 3, 4}), sempre ativo.
    std::unique_ptr<megakernel::host_win::PesosModeloVerifyM16> pesosVerifyM16;
    const bool usarVerifyM16 = reservaGrande.arena != 0 && reservaGrande.bytes > 0;
    const uint32_t paginasPoolFp8 = kvFp8 ? paginasPoolQSA : 0u;
    if((o.gdn_mxfp4 || o.mxfp4_delta_e8m0 || kvFp8 || poolPaginasQSA) && !usarVerifyM16)
        throw std::runtime_error("gdn_mxfp4=sim / mxfp4_delta_e8m0=sim / kv_cache=fp8 / pool KV exige ArenaM8B ativa (execução 100% na DLL)");
    if(usarVerifyM16) {
        pesosVerifyM16=std::make_unique<megakernel::host_win::PesosModeloVerifyM16>(
            megakernel::host_win::resolver_pesos_verify_m16(F4.ls,seqs.at(0).v.at(s4).end,&plano));
        if(bancoDeltaE8M0) bancoDeltaE8M0->aplicar_verify(*pesosVerifyM16);
        // Substitui verify-m4 B1 (V = 1, M = 4) por ExecutorVerifyLoteHIP<1> δ = 0 puro.
        for(uint32_t k=0;k<N;++k) {
            megakernel::lote_real_m16::BancoVagasVerifyM16<1> banco1{};
            banco1.vagas[0]=megakernel::host_win::resolver_vaga_verify_m16(
                F4.ls,seqs.at(k).v.at(s4).end,paginasPoolFp8);
            banco1.nivel_quente=reinterpret_cast<const uint8_t*>(quente_end);
            banco1.escala_engram=escala;
            banco1.cap_gdn=cap;
            banco1.grupos_max_qsa=int32_t(o.contexto/4u);
            auto ptr=std::make_unique<megakernel::host_win::ExecutorVerifyLoteHIP<1>>(
                h.s,F4.ls,seqs.at(k).v.at(s4).end,*pesosVerifyM16,banco1,reservaGrande.arena,reservaGrande.bytes,
                false,exs[k].ex.at(s4).get());
            auto* raw=ptr.get();
            exs[k].verifyM16B1=raw;
            std::printf("serve lote verify_dedicado_m16=sim J1 wmma=nao vagas=%u arena_bytes=%llu\n",
                        k,(unsigned long long)raw->bytes_arena_usados());
            exs[k].capturar_dedicados.push_back([raw] { raw->capturar(); });
            exs[k].dedicados.emplace(s4,std::move(ptr));
        }
    }
    const auto criarVerifyDedicado=[&]<int V>(const std::vector<Ligacao>& ls_conj,const std::vector<uint64_t>& end_conj,
                                              const std::vector<uint32_t>& vagas,
                                              std::unique_ptr<ExecutorServe>& dstEx,
                                              std::function<void()>& dstCap,
                                              std::function<std::pair<uint64_t,double>()>& dstResumo) {
        megakernel::lote_real_m16::BancoVagasVerifyM16<V> banco{};
        for(int k=0;k<V;++k)
            banco.vagas[k]=megakernel::host_win::resolver_vaga_verify_m16(
                F4.ls,seqs.at(vagas.at(size_t(k))).v.at(s4).end,paginasPoolFp8);
        banco.nivel_quente=reinterpret_cast<const uint8_t*>(quente_end);
        banco.escala_engram=escala;
        banco.cap_gdn=cap;
        banco.grupos_max_qsa=int32_t(o.contexto/4u);
        const bool usarWmma = (o.lote_verify_m16_wmma == "sim") || (o.lote_verify_m16_wmma == "j3j4" && V >= 3);
        auto ptr=std::make_unique<megakernel::host_win::ExecutorVerifyLoteHIP<V>>(
            h.s,ls_conj,end_conj,*pesosVerifyM16,banco,reservaGrande.arena,reservaGrande.bytes,usarWmma);
        auto* raw=ptr.get();
        if(!vagas.empty() && vagas[0]==0u && !exs.empty() && exs[0].dflash2) {
            raw->configurar_taps_dflash2(exs[0].dflash2->buffer_taps_brutos());
        }
        std::printf("serve lote verify_dedicado_m16=sim J%d wmma=%s vagas=%s arena_bytes=%llu\n",
                    V,usarWmma ? "sim" : "nao",rotulo_vagas(vagas).c_str(),(unsigned long long)raw->bytes_arena_usados());
        dstCap=[raw] { raw->capturar(); };
        dstResumo=[raw] { return std::pair<uint64_t,double>{raw->lancamentos,raw->captura_ms}; };
        dstEx=std::move(ptr);
    };
    // Draft dedicado hipGraph_t fatiado na ArenaM8B (V ∈ {1, 2, 3, 4}) e redraft-m{1,2,3}, sempre ativo.
    std::unique_ptr<megakernel::host_win::PesosModeloDraftM16> pesosDraftM16;
    const bool usarDraftM16 = temCabecaPodadaDraft && reservaGrande.arena != 0 && reservaGrande.bytes > 0;
    if((plano.mtp_moe_mxfp4 || mtpDensasMxfp4 || kvFp8 || poolPaginasQSA) && !usarDraftM16)
        throw std::runtime_error("MK395_MTP_MOE_MXFP4 / modo=5|6 / kv_cache=fp8 / pool KV exige ExecutorDraftLoteHIP ativo (cabeça podada + ArenaM8B)");
    if(deduparBaseCabeca && !usarDraftM16)
        throw std::runtime_error("deduparBaseCabeca exige ExecutorDraftLoteHIP ativo (ArenaM8B ausente)");
    const auto baseComumDraft=[&](const uint8_t*& pesoOut,const float*& escalaOut,const int32_t*& mapaOut) {
        pesoOut=nullptr;escalaOut=nullptr;mapaOut=nullptr;
        const auto& end0=seqs.at(0).v.at(sd3).end;
        for(size_t i=0;i<Fd3.ls.size();++i) {
            if(Fd3.ls[i].nome=="global.draft.cabeca_podada.peso") pesoOut=reinterpret_cast<const uint8_t*>(end0.at(Fd3.ls[i].buffer));
            else if(Fd3.ls[i].nome=="global.draft.cabeca_podada.escala") escalaOut=reinterpret_cast<const float*>(end0.at(Fd3.ls[i].buffer));
            else if(Fd3.ls[i].nome=="global.draft.cabeca_podada.mapa") mapaOut=reinterpret_cast<const int32_t*>(end0.at(Fd3.ls[i].buffer));
        }
        if(!pesoOut || !escalaOut || !mapaOut)
            throw std::runtime_error("draft M16: base comum da cabeça podada ausente em seqs[0]");
    };
    if(usarDraftM16) {
        const uint8_t* basePeso0=nullptr; const float* baseEscala0=nullptr; const int32_t* baseMapa0=nullptr;
        baseComumDraft(basePeso0,baseEscala0,baseMapa0);
        int32_t pPod0=0,pCom0=0,pLar0=0,corteComum0=0;
        for(const auto& l:Fd3.ls) {
            if(l.nome=="global.draft.cabeca_podada.mapa") {
                (void)megakernel::host_win::parametros_cabeca_podada_draft(l.elementos,pPod0,pCom0,pLar0,corteComum0);
                break;
            }
        }
        pesosDraftM16=std::make_unique<megakernel::host_win::PesosModeloDraftM16>(
            megakernel::host_win::resolver_pesos_draft_m16(
                Fd3.ls,seqs.at(0).v.at(sd3).end,&plano,basePeso0,baseEscala0,baseMapa0,corteComum0));
        for(uint32_t k=0;k<N;++k) {
            // Substitui sd3 (V=1) e redraft-m{1,2,3} da vaga k pelo executor dedicado hipGraph_t. As propostas não
            // são δ = 0 com o persistente (HC por WMMA, fc_hidden do re-draft por WMMA com R ≥ 2); a saída não muda.
            {
                megakernel::lote_real_m16::BancoVagasDraftM16<1> banco1{};
                uint64_t nPod=0;
                banco1.vagas[0]=megakernel::host_win::resolver_vaga_draft_m16<0>(
                    Fd3.ls,seqs.at(k).v.at(sd3).end,nPod,deduparBaseCabeca && k>0u,paginasPoolFp8);
                baseComumDraft(banco1.base_comum_peso,banco1.base_comum_escala,banco1.base_comum_mapa);
                banco1.grupos_max_qsa=int32_t(o.contexto/4u);
                banco1.vocab_podado=int32_t(nPod);
                if(!megakernel::host_win::parametros_cabeca_podada_draft(
                       nPod,banco1.partes_podadas,banco1.partes_comuns,banco1.largas_podadas,banco1.corte_comum))
                    throw std::runtime_error("draft M16 B1: N da cabeça podada fora da tabela fechada");
                auto ptr=std::make_unique<megakernel::host_win::ExecutorDraftLoteHIP<1,0>>(
                    h.s,Fd3.ls,seqs.at(k).v.at(sd3).end,*pesosDraftM16,banco1,reservaGrande.arena,reservaGrande.bytes);
                auto* raw=ptr.get();
                exs[k].capturar_dedicados.push_back([raw] { raw->capturar(); });
                exs[k].dedicados.emplace(sd3,std::move(ptr));
                // Frente G: executor adaptativo B1 sempre ligado (Prompt Lookup + draft K = 7 + verify T = 8 δ = 0).
                if(usarVerifyM16) {
                    const auto vagaV=megakernel::host_win::resolver_vaga_verify_m16(
                        F4.ls,seqs.at(k).v.at(s4).end,paginasPoolFp8);
                    exs[k].adaptativoB1=std::make_unique<megakernel::host_win::ExecutorAdaptativoB1HIP>(
                        *pesosVerifyM16,*pesosDraftM16,vagaV,banco1,tabela,quente,
                        reinterpret_cast<const uint8_t*>(quente_end),escala,eos,cap,int32_t(o.contexto/4u),
                        reservaGrande.arena,reservaGrande.bytes);
                    auto* rawAd=exs[k].adaptativoB1.get();
                    // DFlash2 nativo (opt-in via dflash2_pesos=<dir>, vaga 0 em B1): MXFP4 + cabeça podada + HIP Graph + histerese.
                    if(k==0u && !o.dflash2_pesos.empty()) {
                        megakernel::dflash2::ConfigHistereseDFlash2 cfgDf2{};
                        cfgDf2.al_min=o.dflash2_al_min;
                        const int8_t* cabPeso=reinterpret_cast<const int8_t*>(banco1.base_comum_peso);
                        const float* cabEsc=banco1.base_comum_escala;
                        const int32_t* cabMapa=banco1.base_comum_mapa;
                        const int32_t cabLinhas=banco1.corte_comum>0 ? banco1.corte_comum : banco1.vocab_podado;
                        megakernel::host_win::VinculosCabecaMXFP4DFlash2 cabMx{};
                        if(pesosDraftM16 && pesosDraftM16->cabeca_base_mxfp4) {
                            const auto& bm=*pesosDraftM16->cabeca_base_mxfp4;
                            cabMx.peso_mx=bm.peso_mx;
                            cabMx.escala_e8m0=bm.escala_mx;
                            cabMx.mapa_mx=bm.mapa_mx;
                            cabMx.linhas_mx=bm.n_base;
                            if(!bm.sem_cauda && banco1.corte_comum>0 && banco1.vocab_podado>banco1.corte_comum) {
                                cabMx.cauda_peso=reinterpret_cast<const int8_t*>(banco1.vagas[0].cabeca_cauda_peso);
                                cabMx.cauda_escala=banco1.vagas[0].cabeca_cauda_escala;
                                cabMx.cauda_mapa=banco1.vagas[0].cabeca_cauda_mapa;
                                cabMx.cauda_linhas=banco1.vocab_podado-banco1.corte_comum;
                            }
                        }
                        exs[k].dflash2=std::make_unique<megakernel::host_win::ExecutorDFlash2HIP>(
                            o.dflash2_pesos,pesosVerifyM16->embed_peso,pesosVerifyM16->embed_escala,
                            cabPeso,cabEsc,cabMapa,cabLinhas,cfgDf2,cabMx);
                        uint16_t* tapsBuf=exs[k].dflash2->buffer_taps_brutos();
                        if(exs[k].verifyM16B1) exs[k].verifyM16B1->configurar_taps_dflash2(tapsBuf);
                        rawAd->configurar_taps_dflash2(tapsBuf);
                        std::printf("serve lote dflash2=sim dir=%s al_min=%.2f cabeca_linhas=%d cabeca_mxfp4=%d cauda_linhas=%d pesos_gpu_mb=%.1f\n",
                                    o.dflash2_pesos.c_str(),cfgDf2.al_min,cabLinhas,cabMx.linhas_mx,cabMx.cauda_linhas,
                                    double(exs[k].dflash2->bytes_pesos_gpu())/(1024.0*1024.0));
                    }
                    exs[k].capturar_dedicados.push_back([rawAd] { rawAd->capturar(); });
                }
            }
            const auto addDraftRedraftB1=[&]<int RR>() {
                const auto itSr=sr.find(uint32_t(RR));
                if(itSr==sr.end()) return;
                const std::string& stemR=itSr->second;
                const auto& fR=formas.at(stemR);
                megakernel::lote_real_m16::BancoVagasDraftM16<1> bancoR{};
                uint64_t nPodR=0;
                bancoR.vagas[0]=megakernel::host_win::resolver_vaga_draft_m16<RR>(
                    fR.ls,seqs.at(k).v.at(stemR).end,nPodR,deduparBaseCabeca && k>0u,paginasPoolFp8);
                baseComumDraft(bancoR.base_comum_peso,bancoR.base_comum_escala,bancoR.base_comum_mapa);
                bancoR.grupos_max_qsa=int32_t(o.contexto/4u);
                bancoR.vocab_podado=int32_t(nPodR);
                if(!megakernel::host_win::parametros_cabeca_podada_draft(
                       nPodR,bancoR.partes_podadas,bancoR.partes_comuns,bancoR.largas_podadas,bancoR.corte_comum))
                    throw std::runtime_error("draft M16 B1 redraft: N da cabeça podada fora da tabela fechada");
                auto ptr=std::make_unique<megakernel::host_win::ExecutorDraftLoteHIP<1,RR>>(
                    h.s,fR.ls,seqs.at(k).v.at(stemR).end,*pesosDraftM16,bancoR,reservaGrande.arena,reservaGrande.bytes);
                auto* raw=ptr.get();
                exs[k].capturar_dedicados.push_back([raw] { raw->capturar(); });
                exs[k].dedicados.emplace(stemR,std::move(ptr));
            };
            addDraftRedraftB1.template operator()<1>();
            addDraftRedraftB1.template operator()<2>();
            addDraftRedraftB1.template operator()<3>();
            const auto addRedraft=[&]<int RR>(const std::string& stemR) {
                const auto& fR=formas.at(stemR);
                const auto vagaR=megakernel::host_win::resolver_vaga_redraft_m16<RR>(
                    fR.ls,seqs.at(k).v.at(stemR).end,paginasPoolFp8);
                auto ptr=std::make_unique<megakernel::host_win::ExecutorRedraftAvulsoHIP<RR>>(
                    h.s,fR.ls,seqs.at(k).v.at(stemR).end,*pesosDraftM16,vagaR,int32_t(o.contexto/4u),
                    reservaGrande.arena,reservaGrande.bytes);
                auto* raw=ptr.get();
                exs[k].capturar_dedicados.push_back([raw] { raw->capturar(); });
                exs[k].dedicados.emplace(stemR,std::move(ptr));
            };
            addRedraft.template operator()<1>(sm.at(1));
            addRedraft.template operator()<2>(sm.at(2));
            addRedraft.template operator()<3>(sm.at(3));
            {
                megakernel::lote_real_m16::BancoVagasPublicarM16<1> bp{};
                megakernel::host_win::resolver_vaga_publicar_m16(Fp.ls,seqs.at(k).v.at(sp).end,
                                                                 bp.conv_entrada[0],bp.ple_conv_state[0],bp.num_bonus[0]);
                auto ptr=std::make_unique<megakernel::host_win::ExecutorPublicarLoteHIP<1>>(h.s,Fp.ls,seqs.at(k).v.at(sp).end,bp);
                exs[k].dedicados.emplace(sp,std::move(ptr));
            }
        }
    }
    const auto criarPublicarDedicado=[&]<int V>(const std::vector<Ligacao>& ls_conj,
                                                const std::vector<uint64_t>& end_conj,
                                                const std::vector<uint32_t>& vagas,
                                                std::unique_ptr<ExecutorServe>& dstEx,
                                                std::function<void()>& dstCap,
                                                std::function<std::pair<uint64_t,double>()>& dstResumo) {
        megakernel::lote_real_m16::BancoVagasPublicarM16<V> bp{};
        for(int k=0;k<V;++k)
            megakernel::host_win::resolver_vaga_publicar_m16(Fp.ls,seqs.at(vagas.at(size_t(k))).v.at(sp).end,
                                                             bp.conv_entrada[k],bp.ple_conv_state[k],bp.num_bonus[k]);
        auto ptr=std::make_unique<megakernel::host_win::ExecutorPublicarLoteHIP<V>>(h.s,ls_conj,end_conj,bp);
        auto* raw=ptr.get();
        dstCap=[raw] { raw->capturar(); };
        dstResumo=[raw] { return std::pair<uint64_t,double>{raw->lancamentos,raw->captura_ms}; };
        dstEx=std::move(ptr);
    };
    const auto redraftDoStem=[&](const std::string& stem)->int {
        if(stem==sd3) return 0;
        for(const auto& [r,srStem]:sr) if(stem==srStem) return int(r);
        return -1;
    };
    const auto criarDraftDedicadoVR=[&]<int V,int R>(const std::string& stem,
                                                     const std::vector<Ligacao>& ls_conj,
                                                     const std::vector<uint64_t>& end_conj,
                                                     const std::vector<uint32_t>& vagas,
                                                     std::unique_ptr<ExecutorServe>& dstEx,
                                                     std::function<void()>& dstCap,
                                                     std::function<std::pair<uint64_t,double>()>& dstResumo) {
        megakernel::lote_real_m16::BancoVagasDraftM16<V> banco{};
        uint64_t nPod = 0;
        for(int k=0;k<V;++k) {
            uint64_t nk = 0;
            const uint32_t seqIdx = vagas.at(size_t(k));
            banco.vagas[k]=megakernel::host_win::resolver_vaga_draft_m16<R>(
                formas.at(stem).ls,seqs.at(seqIdx).v.at(stem).end,nk,deduparBaseCabeca && seqIdx>0u,paginasPoolFp8);
            if(k==0) nPod=nk;
            else if(nk!=nPod) throw std::runtime_error("draft M16: cabeça podada divergente entre vagas");
        }
        baseComumDraft(banco.base_comum_peso,banco.base_comum_escala,banco.base_comum_mapa);
        banco.grupos_max_qsa=int32_t(o.contexto/4u);
        banco.vocab_podado=int32_t(nPod);
        if(!megakernel::host_win::parametros_cabeca_podada_draft(
               nPod,banco.partes_podadas,banco.partes_comuns,banco.largas_podadas,banco.corte_comum))
            throw std::runtime_error("draft M16: N da cabeça podada fora da tabela fechada");
        auto ptr=std::make_unique<megakernel::host_win::ExecutorDraftLoteHIP<V,R>>(
            h.s,ls_conj,end_conj,*pesosDraftM16,banco,reservaGrande.arena,reservaGrande.bytes);
        auto* raw=ptr.get();
        std::printf("serve lote draft_dedicado_m16=sim forma=%s J%d R%d vagas=%s arena_bytes=%llu\n",
                    stem.c_str(),V,R,rotulo_vagas(vagas).c_str(),(unsigned long long)raw->bytes_arena_usados());
        dstCap=[raw] { raw->capturar(); };
        dstResumo=[raw] { return std::pair<uint64_t,double>{raw->lancamentos,raw->captura_ms}; };
        dstEx=std::move(ptr);
    };
    const auto criarDraftDedicado=[&]<int V>(const std::string& stem,int r,
                                             const std::vector<Ligacao>& ls_conj,
                                             const std::vector<uint64_t>& end_conj,
                                             const std::vector<uint32_t>& vagas,
                                             std::unique_ptr<ExecutorServe>& dstEx,
                                             std::function<void()>& dstCap,
                                             std::function<std::pair<uint64_t,double>()>& dstResumo) {
        if(r==0) criarDraftDedicadoVR.template operator()<V,0>(stem,ls_conj,end_conj,vagas,dstEx,dstCap,dstResumo);
        else if(r==1) criarDraftDedicadoVR.template operator()<V,1>(stem,ls_conj,end_conj,vagas,dstEx,dstCap,dstResumo);
        else if(r==2) criarDraftDedicadoVR.template operator()<V,2>(stem,ls_conj,end_conj,vagas,dstEx,dstCap,dstResumo);
        else criarDraftDedicadoVR.template operator()<V,3>(stem,ls_conj,end_conj,vagas,dstEx,dstCap,dstResumo);
    };
    const auto usaMtpMoe=[](const std::vector<Ligacao>& lsForma) -> bool {
        return std::any_of(lsForma.begin(),lsForma.end(),[](const Ligacao& l) {
            return l.categoria=="peso" && l.banco.rfind("mtp.moe.",0)==0;
        });
    };
    const auto usaMtpDensaMxfp4=[](const std::vector<Ligacao>& lsForma) -> bool {
        return std::any_of(lsForma.begin(),lsForma.end(),[](const Ligacao& l) {
            return l.categoria=="peso" &&
                   (l.banco.rfind("mtp.fc_embedding.",0)==0 || l.banco.rfind("mtp.fc_hidden.",0)==0 ||
                    l.banco.rfind("mtp.qsa.entrada.",0)==0 || l.banco.rfind("mtp.qsa.o_proj.",0)==0);
        });
    };
    for(auto& c:conjuntos) {
        const int rDraft = usarDraftM16 ? redraftDoStem(c.stem) : -1;
        if(usarVerifyM16 && c.stem==s4 && (N==2u || N==3u || N==4u)) {
            std::vector<uint32_t> todas(N);
            for(uint32_t k=0;k<N;++k) todas[k]=k;
            if(N==2u) criarVerifyDedicado.template operator()<2>(c.f.ls,c.v.end,todas,c.ex,c.capturar,c.resumo);
            else if(N==3u) criarVerifyDedicado.template operator()<3>(c.f.ls,c.v.end,todas,c.ex,c.capturar,c.resumo);
            else criarVerifyDedicado.template operator()<4>(c.f.ls,c.v.end,todas,c.ex,c.capturar,c.resumo);
        } else if(rDraft>=0 && (N==2u || N==3u || N==4u)) {
            std::vector<uint32_t> todas(N);
            for(uint32_t k=0;k<N;++k) todas[k]=k;
            if(N==2u) criarDraftDedicado.template operator()<2>(c.stem,rDraft,c.f.ls,c.v.end,todas,c.ex,c.capturar,c.resumo);
            else if(N==3u) criarDraftDedicado.template operator()<3>(c.stem,rDraft,c.f.ls,c.v.end,todas,c.ex,c.capturar,c.resumo);
            else criarDraftDedicado.template operator()<4>(c.stem,rDraft,c.f.ls,c.v.end,todas,c.ex,c.capturar,c.resumo);
        } else if(usarDraftM16 && c.stem==sp && (N==2u || N==3u || N==4u)) {
            std::vector<uint32_t> todas(N);
            for(uint32_t k=0;k<N;++k) todas[k]=k;
            if(N==2u) criarPublicarDedicado.template operator()<2>(c.f.ls,c.v.end,todas,c.ex,c.capturar,c.resumo);
            else if(N==3u) criarPublicarDedicado.template operator()<3>(c.f.ls,c.v.end,todas,c.ex,c.capturar,c.resumo);
            else criarPublicarDedicado.template operator()<4>(c.f.ls,c.v.end,todas,c.ex,c.capturar,c.resumo);
        } else {
            if(plano.mtp_moe_mxfp4 && usaMtpMoe(c.f.ls))
                throw std::runtime_error("MK395_MTP_MOE_MXFP4 / modo=5 proíbe conjunto persistente com mtp.moe.*: "+c.stem);
            if(mtpDensasMxfp4 && usaMtpDensaMxfp4(c.f.ls))
                throw std::runtime_error("modo gdn_mxfp4=5|6 proíbe conjunto persistente com densas MTP em MXFP4: "+c.stem);
            auto ptr=std::make_unique<ExecutorHIP>(h,c.f.raw,c.v.vs,c.f.ls,c.v.end,nullptr,nullptr,eos,o.modo_serve,zeros,zeros_bytes,false);
            auto* raw=ptr.get();
            c.capturar=[raw] { raw->capturar(); };
            c.resumo=[raw] { return std::pair<uint64_t,double>{raw->lancamentos,raw->captura_ms}; };
            c.ex=std::move(ptr);
        }
    }
    for(auto& s:subconjuntos) {
        const int rDraft = usarDraftM16 ? redraftDoStem(s.stem) : -1;
        if(usarVerifyM16 && s.stem==s4 && (s.vagas.size()==2u || s.vagas.size()==3u)) {
            if(s.vagas.size()==2u) criarVerifyDedicado.template operator()<2>(s.f->ls,s.v.end,s.vagas,s.ex,s.capturar,s.resumo);
            else criarVerifyDedicado.template operator()<3>(s.f->ls,s.v.end,s.vagas,s.ex,s.capturar,s.resumo);
        } else if(rDraft>=0 && (s.vagas.size()==2u || s.vagas.size()==3u)) {
            if(s.vagas.size()==2u) criarDraftDedicado.template operator()<2>(s.stem,rDraft,s.f->ls,s.v.end,s.vagas,s.ex,s.capturar,s.resumo);
            else criarDraftDedicado.template operator()<3>(s.stem,rDraft,s.f->ls,s.v.end,s.vagas,s.ex,s.capturar,s.resumo);
        } else if(usarDraftM16 && s.stem==sp && (s.vagas.size()==2u || s.vagas.size()==3u)) {
            if(s.vagas.size()==2u) criarPublicarDedicado.template operator()<2>(s.f->ls,s.v.end,s.vagas,s.ex,s.capturar,s.resumo);
            else criarPublicarDedicado.template operator()<3>(s.f->ls,s.v.end,s.vagas,s.ex,s.capturar,s.resumo);
        } else {
            if(plano.mtp_moe_mxfp4 && usaMtpMoe(s.f->ls))
                throw std::runtime_error("MK395_MTP_MOE_MXFP4 / modo=5 proíbe subconjunto persistente com mtp.moe.*: "+s.stem);
            if(mtpDensasMxfp4 && usaMtpDensaMxfp4(s.f->ls))
                throw std::runtime_error("modo gdn_mxfp4=5|6 proíbe subconjunto persistente com densas MTP em MXFP4: "+s.stem);
            auto ptr=std::make_unique<ExecutorHIP>(h,s.f->raw,s.v.vs,s.f->ls,s.v.end,nullptr,nullptr,eos,o.modo_serve,zeros,
                                                   zeros_bytes,false);
            auto* raw=ptr.get();
            s.capturar=[raw] { raw->capturar(); };
            s.resumo=[raw] { return std::pair<uint64_t,double>{raw->lancamentos,raw->captura_ms}; };
            s.ex=std::move(ptr);
        }
    }
    LoteDecodeMTPHIP real(h);
    RecursosLoteHost recursos;
    recursos.alocar_fixada=[N,&real](size_t bytes) {
        if(N==4) return real.alocar_area_auxiliar(bytes);
        void* p=nullptr;
        HIPW(hipHostMalloc(&p,bytes,hipHostMallocDefault));
        return p;
    };
    recursos.copiar_dispositivo=[](uint64_t destino,uint64_t origem,uint64_t bytes) {
        HIPW(hipMemcpyAsync(reinterpret_cast<void*>(destino),reinterpret_cast<const void*>(origem),size_t(bytes),
                            hipMemcpyDeviceToDevice,nullptr));
    };
    recursos.despejos_engram=[&quente] { return quente.total().despejos; };
    CoordenadorLote coordenador(N,real,recursos);
    // Laços depois do coordenador: destruídos antes dele (usam os procuradores que ele possui).
    std::vector<std::unique_ptr<LacoServeMTP>> lacosDonos;
    std::vector<LacoServeMTP*> lacos;
    for(uint32_t k=0;k<N;++k) {
        auto& q=seqs[k];
        auto& x=exs[k];
        sequencia_lote_stderr=int(k);
        std::map<std::string,ExecutorSequenciaLote*> px;
        for(auto& [stem,ex]:x.ex) {
            const auto itDed=x.dedicados.find(stem);
            ExecutorServe& alvoEx=(itDed!=x.dedicados.end()) ? *itDed->second : static_cast<ExecutorServe&>(*ex);
            px[stem]=&coordenador.forma(k,stem,alvoEx);
        }
        px.at(s4)->configurar_publicacao(*px.at(sp),bonus_publicacao);
        lacosDonos.push_back(std::make_unique<LacoServeMTP>(F1.ls,*px.at(s1),F4.ls,*px.at(s4),Fd.ls,*px.at(sd),
                                                            int32_t(o.contexto),cap,vocab,eos));
        auto& laco=*lacosDonos.back();
        laco.configurar_gdn_mxfp4(o.gdn_mxfp4!=0 || o.mxfp4_delta_e8m0 || kvFp8 || bool(poolPaginasQSA));
        laco.registrar_drafts_unidos(Fd3.ls,*px.at(sd3));
        if(q.cabecaTexto) laco.registrar_cabeca_texto(q.cabecaTexto);
        std::map<uint32_t,ExecutorRedraftMTP*> vistasRedraft;
        std::map<uint32_t,ExecutorDraftPrefillMTP*> vistasPrefill;
        for(const auto& [m,stem]:sm) {
            const auto& f=formas.at(stem);
            if(m<=3) {
                auto a=std::make_unique<AdaptadorRedraftMTP<ExecutorServe>>(f.ls,*px.at(stem),m,tabelaDraft,vocab);
                vistasRedraft.emplace(m,a.get());x.adaptadoresRedraft.emplace(m,std::move(a));
            }
            auto a=std::make_unique<AdaptadorDraftPrefillHIP<ExecutorHIP>>(f.ls,*x.ex.at(stem),q.v.at(stem).end,Fd.ls,
                                                                           q.v.at(sd).end,m,tabelaDraft,vocab,paginasPoolQSA,kvFp8);
            vistasPrefill.emplace(m,a.get());x.adaptadoresPrefill.emplace(m,std::move(a));
        }
        laco.registrar_redraft(vistasRedraft);
        if(usar_redraft_fundido)
            for(const auto& [r,stem]:sr) laco.registrar_drafts_unidos_redraft(r,formas.at(stem).ls,*px.at(stem));
        if(poolPaginasQSA) laco.registrar_pool_paginas(*poolPaginasQSA,k);
        const bool perfilAtivo=(h.perfilPrefill!=nullptr);
        x.grande=std::make_unique<ExecutorPrefillGrandeHIP>(plano,F1.ls,q.v.at(s1).end,tabela,quente,
            reservaGrande.arena,reservaGrande.bytes,o.prefill_grande,o.contexto,o.prefill_blocos,o.prefill_blocos,
            reinterpret_cast<float*>(reservaGrande.logits),reservaGrande.inicio,reservaGrande.fim,eos,o.prefill_CPU,
            o.prefill_CPU_modo=="serial" ? soma_cpu::ModoCalculoNgram::SERIAL_CHAMADOR : soma_cpu::ModoCalculoNgram::WORKER_ANTECIPADO,
            h.perfilPrefill,reinterpret_cast<moe_grande::ControleDiagnosticoMOE*>(reservaGrande.diagnosticoRota),
            perfilAtivo,reservaGrande.reservaHC,h.donoHCAtencao.get(),h.donoPublicacaoHCAtencao.get());
        auto& g=*x.grande;
        if(perfilAtivo)
            g.configurar_carimbos(reservaGrande.eventoCarimbo,reservaGrande.carimbosHOST,reservaGrande.carimbosDispositivo,
                                  reservaGrande.nsPorTiqueGPU);
        if(plugE3) g.registrar_plug_E3(fachadasNPU.at(k).get());
        if(o.prefill_M8B_maximo) g.configurar_M8B(o.prefill_M8B_maximo);
        g.configurar_tokens_fixados(reservaGrande.tokensFixados,capacidade_tokens_prefill(o));
        if(bancoDeltaE8M0) g.configurar_delta_e8m0(&bancoDeltaE8M0->overlay_prefill());
        if(poolPaginasQSA) g.configurar_pool_paginas_qsa(paginasPoolQSA, kvFp8);
        {
            ControlesGDN controlesLigacao;
            controlesLigacao.preparar(F1.ls,1,cap_do_programa(F1.ls));
            g.preparar_ligacao_reaproveitada(controlesLigacao,tabelaDraft);
        }
        laco.registrar_prefill_grande(g,vistasPrefill);
        if(!reservaGrande.residuosDraftEstacionado.empty())
            laco.registrar_residuos_draft_estacionado(reservaGrande.residuosDraftEstacionado,reservaGrande.bytesResiduoDraft);
        if(o.lote_prefixo_vaga) laco.registrar_guarda_prefixo(*guardasPrefixo.at(k));
        x.loteDraft=std::make_unique<LoteDraftPrefillHIP>(h,o.prefill_grande,LoteDraftPrefillHIP::segmentos_lote(
            capacidade_tokens_prefill(o),reservaGrande.residuosDraftEstacionado.size()));
        laco.registrar_lote_draft_prefill(*x.loteDraft);
        // DRAFT-PREFILL-BLOCO sempre ativo no lote.
        {
            const auto& redraft1=formas.at(sm.at(1));
            const auto vinculosDraft=resolver_draft_prefill_bloco(
                redraft1.ls,q.v.at(sm.at(1)).end,plano.gdn_mxfp4_modo==5 || plano.gdn_mxfp4_modo==6,paginasPoolFp8);
            x.draftBloco=std::make_unique<ExecutorDraftPrefillBlocoHIP>(
                vinculosDraft,reservaDraftBloco.orcamento,
                reservaDraftBloco.arena,reservaDraftBloco.orcamento.bytes,reservaDraftBloco.inicio,reservaDraftBloco.fim,
                reservaDraftBloco.stagingTokens,reservaDraftBloco.stagingAnteriores);
            laco.registrar_draft_prefill_bloco(*x.draftBloco);
            std::printf("serve draft_prefill caminho=bloco linhas=%u blocos=%u\n",
                        reservaDraftBloco.orcamento.linhas,reservaDraftBloco.orcamento.blocos);
            if(!publicadoresMultimodal.empty()) {
                publicadoresMultimodal.at(k)->ligar_embedding(vinculosDraft.embedding,vinculosDraft.escalaEmbedding);
                laco.registrar_multimodal(*publicadoresMultimodal.at(k));
            }
        }
        laco.registrar_lote_decode(coordenador.lote(k));
        if(x.adaptativoB1) {
            laco.registrar_adaptativo_b1(*x.adaptativoB1);
            laco.configurar_frente_g(o.lote_lookup_min_ngram,o.lote_adaptativo_streak);
            if(x.dflash2) {
                g.configurar_taps_dflash2(x.dflash2->buffer_taps_prefill());
                laco.registrar_dflash2(*x.dflash2, usarVerifyM16, N == 1u && usarDraftM16);
            }
            if(k==0u)
                std::printf("serve lote frente_g=sim lookup=sim min_ngram=%d adaptativo_b1=sim streak=%d dflash2=%s\n",
                            o.lote_lookup_min_ngram,o.lote_adaptativo_streak,x.dflash2 ? "sim" : "nao");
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
    if(desacoplarRedraftDraftM16) {
        const std::set<std::string> adiantam={sp,sm.at(1),sm.at(2),sm.at(3)};
        coordenador.configurar_espera_drafts({sd3},adiantam,true);
        std::printf("serve lote drafts_juntos=sim espera=%s adiantam=%s,%s,%s,%s redraft=avulso espera_ativa=frenteE\n",
                    sd3.c_str(),sp.c_str(),sm.at(1).c_str(),sm.at(2).c_str(),sm.at(3).c_str());
    }
    if(N==4) coordenador.configurar_agrupamento_por_forma(true);
    // Tabelas (pelos procuradores, sem lote aberto) e captura antecipada de todos os programas.
    if(poolPaginasQSA) for(uint32_t k=0;k<N;++k) poolPaginasQSA->publicar_tabela_inicial_captura(k);
    for(auto* l:lacos) l->publicar_tabelas();
    const auto c0=std::chrono::steady_clock::now();
    size_t capturas=0;
    for(auto& x:exs) {
        for(auto& [stem,ex]:x.ex) {
            if(x.dedicados.count(stem)) continue;  // substituído por executor dedicado hipGraph_t
            if((o.gdn_mxfp4 || o.mxfp4_delta_e8m0) && stem == s1) {
                ex->proibicao_persistente="execução persistente proibida para "+stem+" com gdn_mxfp4 / mxfp4_delta_e8m0 ativo";
                continue;
            }
            if(o.gdn_mxfp4 == 5 || o.gdn_mxfp4 == 6 || kvFp8 || poolPaginasQSA) {
                ex->proibicao_persistente="execução persistente proibida para "+stem+
                                          " nos modos gdn_mxfp4=5|6, kv_cache=fp8 ou pool KV compartilhado (use DLL)";
                continue;
            }
            if(plano.mtp_moe_mxfp4 && usaMtpMoe(formas.at(stem).ls)) {
                ex->proibicao_persistente="execução persistente proibida para "+stem+
                                          " com mtp_moe_mxfp4=sim (exige executor dedicado na DLL)";
                continue;
            }
            ex->capturar();++capturas;
        }
        for(auto& capFn:x.capturar_dedicados) { capFn();++capturas; }
    }
    for(auto& c:conjuntos) { c.capturar();++capturas; }
    for(auto& s:subconjuntos) { s.capturar();++capturas; }
    std::printf("serve MTP capturas_antecipadas=%zu tempo=%.1fms\n",capturas,
                std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-c0).count());
    if(o.lote_prefixo_vaga) {
        const size_t slotsRadix = (o.lote_radix_slots >= 0) ? size_t(o.lote_radix_slots) : 6u;
        const uint64_t orcRadix = poolPaginasQSA ? (1100ull << 20) : (2ull << 30);
        arvoreRadix=std::make_unique<megakernel::host_win::ArvorePrefixoRadixHIP>(
            o.contexto, orcRadix, slotsRadix, poolPaginasQSA.get());
        for(auto& q:seqs) arvoreRadix->registrar_vaga(q.seq,F1.ls,q.v.at(s1).end,Fd.ls,q.v.at(sd).end);
        if(poolPaginasQSA) {
            auto* rx=arvoreRadix.get();
            poolPaginasQSA->registrar_despejo_radix([rx](size_t n) { return rx->despejar_para_paginas(n); });
        }
    }
    std::printf("serve decode_mtp modo=lote drafts_unidos=1 lote_justaposto=%u programas_justapostos=%zu subbloco_prefill=2048\n",N,conjuntos.size());
    if(N==4)
        std::printf("serve lote subconjuntos=j2j3 programas_subconjuntos=%zu agrupamento=forma\n",subconjuntos.size());
    std::fflush(stdout);
    std::printf("serve MTP pronto k=3 prefill_formas=0 prefill_grande=%u redraft_formas=%zu cabeca_draft=%s proprios_sem_quente=%llu %s cap=%d lote=%u%s\n",
                o.prefill_grande,sm.size(),o.draft_cabeca.c_str(),(unsigned long long)bytes_proprios,conta.resumo().c_str(),cap,N,
                o.lote_prefixo_vaga ? " prefixo=vaga" : "");
    std::fflush(stdout);
    PlanoTextoLote planoTexto;
    planoTexto.contexto=o.contexto;
    planoTexto.capacidade_bloco=exs[0].grande->capacidade();
    if(o.prefill_M8B_maximo) planoTexto.prefixo_grande=[](uint32_t total) { return prefixo_grande_texto(total); };
    planoTexto.conferir_fim=[&exs](uint32_t s) { exs.at(s).grande->conferir_fim_lote(); };
    planoTexto.prefixo_por_vaga=o.lote_prefixo_vaga;
    if(arvoreRadix) {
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
    if(o.imagem_linhas_max) planoTexto.ler_pixels=ler_secao_pixels;  // VISAO-PREFILL: fonte `pixels` do servidor (V2)
    if(torreVisao)
        planoTexto.torre_visao=[t=torreVisao.get()](const std::vector<std::array<uint32_t,3>>& grades) {
            return t->motivo_recusa(grades);
        };
    // Zeragem limitada ao alcance do `entrar` sempre ativa no lote.
    planoTexto.admitir=[&lacos](uint32_t vaga,uint32_t total,uint32_t maximo) {
        lacos.at(vaga)->definir_alcance_zeragem(total,maximo);
    };
    planoTexto.estacionamento_sozinha=o.lote_estacionamento_sozinha ? uint32_t(reservaGrande.residuosDraftEstacionado.size()) : 0u;
    // NPU-LOTE-B4: ganchos da requisição NPU aberta (independentes do admitir da P1, que só guarda o alcance da zeragem
    // no `entrar`; a abertura NPU é na primeira linha do prompt, no atender_prompt).
    if(sessaoNPU) {
        auto* s=sessaoNPU.get();
        planoTexto.abrir_NPU=[s](uint32_t vaga,uint32_t total,uint32_t base) { s->abrir(vaga,total,base); };
        planoTexto.cancelar_NPU=[s](uint32_t vaga) { s->cancelar(vaga); };
        planoTexto.concluir_NPU=[s](uint32_t vaga) { s->concluir(vaga); };
        planoTexto.dono_NPU=[s] { return s->dono(); };
    }
    // Com a NPU, a mesma fronteira dos caminhos de uma vaga (mk395_host.cpp, fronteiraTexto e fronteiraLote): depois dos
    // executores, laços e lotes, para uma falha E3 esperar o dono HOST antes de qualquer um deles ser destruído. A espera
    // tem prazo (FronteiraLotePrefill): esgotado com o dono impedido, o processo sai com o código próprio e a causa.
    FronteiraLotePrefill fronteiraNPU(plugE3 ? &h.donoE3 : nullptr);
    ServeLoteJustaposto serve(coordenador,lacos,std::move(planoTexto));
    // FALHA-E3-DPU: a causa sai no stderr antes de o desenrolar passar pelos destrutores do serve, dos laços, do
    // coordenador e dos executores (relatar_falha_serve_HOST) e fica na fronteira para o relato do prazo; o protocolo,
    // a ordem e o relançamento são os mesmos. A leitura do fim do protocolo e a conferência da sessão NPU consumida
    // entram no mesmo bloco, porque também desenrolam pela fronteira.
    const uint64_t recusas=[&] {
        try {
            const uint64_t contagem=serve.rodar(std::cin,protocolo);
            serve.concluir_tudo();
            if(!std::cin.eof() || std::cin.bad()) throw std::runtime_error("falha de leitura do protocolo do lote");
            if(plugE3) plugE3->conferir_sessao_consumida();
            return contagem;
        } catch(...) {
            relatar_falha_serve_HOST("lote",std::current_exception());
            fronteiraNPU.registrar_falha(std::current_exception());
            throw;
        }
    }();
    concluir_E3_HOST(h);
    const auto& n=coordenador.contagem();
    std::printf("RESULTADO serve_mtp_lote ok sequencias=%u recusas=%llu conjuntos=%llu sozinhos=%llu sincronos=%llu conclusoes_reais=%llu injecoes=%llu rodadas=%llu\n",
                N,(unsigned long long)recusas,(unsigned long long)n.conjuntos,(unsigned long long)n.sozinhos,
                (unsigned long long)n.sincronos,(unsigned long long)n.conclusoes_reais,(unsigned long long)n.injecoes,
                (unsigned long long)n.rodadas);
    for(auto& c:conjuntos) {
        const auto [lanc,capMs]=c.resumo();
        std::printf("MTP lote justaposto=%s lancamentos=%llu captura=%.3fms\n",c.stem.c_str(),(unsigned long long)lanc,capMs);
    }
    for(auto& s:subconjuntos) {
        const auto [lanc,capMs]=s.resumo();
        std::printf("MTP lote subconjunto=%s-j%zu vagas=%s lancamentos=%llu captura=%.3fms\n",s.stem.c_str(),
                    s.vagas.size(),rotulo_vagas(s.vagas).c_str(),(unsigned long long)lanc,capMs);
    }
    for(uint32_t k=0;k<N;++k) for(auto& [stem,ex]:exs[k].ex)
        std::printf("MTP lote seq=%u forma=%s lancamentos=%llu\n",k,stem.c_str(),(unsigned long long)ex->lancamentos);
    std::fflush(stdout);
    return 0;
}
