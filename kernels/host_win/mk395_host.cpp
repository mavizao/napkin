// PORTE-395 F6: host Windows do megakernel no gfx1151 (Radeon 8060S, Ryzen AI MAX+ 395), compilado como a DLL do motor
// trocável (mk395_motor_hip.hip).
// Responsabilidades:
//   1. sessão HIP nativa sem HSACO externo: o sessao_runtime.cpp do native/gfx1151 entra inteiro nesta unidade
//      (mk_criar() fornece gestão de arenas/faixas, mk_alocar/mk_escrever/mk_ler e eventos de lote; toda a
//      computação roda nos executores dedicados hipGraph_t compilados diretamente na biblioteca compartilhada);
//   2. plano dos bancos pelos cabeçalhos dos 131 shards crus e pelo config.json (leiaute_pesos.h: leiautes fundidos
//      dos contratos da INTEG, experts MXFP4 no ladrilho da F3-MoE, não-expert INT8 por canal, router e
//      shared_expert_gate BF16, vetores do contrato F32) e do estado do decode (KV da QSA, estado e conv da GDN, conv
//      da PLE, residual HC, P4 com 320 faixas), alocação e zeramento;
//   3. carga do checkpoint cru (C:\mk395\pesos, NTFS) shard a shard e tensor a tensor, com o INT8 por canal e a
//      reordenação MXFP4 feitos na subida para a GPU (shard que falta é erro);
//   4. modo=serve (serve_lote=<1..4>): processo filho do servidor NAPKIN (laço LOTE-MUX v1 de servir_lote_justaposto.h
//      sobre os executores nativos hipGraph_t compilados na DLL — ExecutorPrefillGrandeHIP, ExecutorDraftPrefillBlocoHIP,
//      ExecutorVerifyLoteHIP, ExecutorDraftLoteHIP, ExecutorRedraftAvulsoHIP e ExecutorPublicarLoteHIP — com ExecutorHIP
//      fornecendo ligações de buffers, zeragem D2D, Engram síncrono/no fluxo e dispersão de entradas);
//   5. MK395_MOTOR_DLL (mk395_motor_hip.hip, MOTOR-RESIDENTE): DLL trocável do residente_pesos.exe, com o ponto de
//      entrada mk395_motor_executar e os bancos de peso do residente (faixas externas da sessão) no lugar da alocação,
//      zeragem e carga próprias; só modo=serve.
//      Sem bancos entregues (lancador_motor.exe, braço de processo novo da rodada discriminante) a DLL faz a carga
//      própria.
//      Linhas MEMORIA_TROCA (memoria_processo.h) nas fronteiras de liberação do motor e destruição da sessão pelo
//      caminho verificado, para o diagnóstico de vazamento entre trocas; os eventos e carimbos da
//      ReservaPrefillGrandeHIP são liberados no fim do serve.
//   6. etapa da torre de visão (torre_visao_hip.h: carregar_torre_visao do shard próprio e
//      ExecutorTorreVisao::executar sobre pixel_values e image_grid_thw, que entrega os vetores de imagem num buffer
//      de dispositivo; contrato no cabeçalho de torre_visao_hip.h). No serve em lote, a opção torre_visao=<shard>
//      (com imagem_linhas_max) carrega a torre e reserva a memória dela na abertura da troca
//      (torre_visao_serve_hip.h), e a fonte `pixels` das linhas `imagem` a roda antes do prefill, na publicação de
//      cada vaga.
// Uso (argv do InterfaceMotor): mk395_host pesos=<dir> [cabecalhos=<dir>] [config=<config.json>] [carregar=1]
//                 [bancos=completo] [contexto=32768] [lote=1] [m=4]
//                 [modo=serve programa=<mkg1> manifesto=<tsv> [contexto=32768] [cap=<CAP>] [quente_linhas=<S>]
//                  [prefill16=<mkg1> manifesto16=<tsv>] [prefill32=<mkg1> manifesto32=<tsv>]
//                  [prefill64=<mkg1> manifesto64=<tsv>] [pedidos=<arquivo de protocolo>]
//                  [prefill_grande=<maximo1..32768> prefill_CPU=30 prefill_CPU_modo=serial|antecipado prefill_blocos=80]
//                  [prefill_misturador_final=ultimo_ladrilho] // compatibilidade de manifesto (sempre ativo no motor definitivo)
//                  [prefill_fusoes=todos_blocos] // compatibilidade de manifesto (recortes de fusão sempre ativos para M >= 16)
//                  [despejo_residuo_prefill=<dir>] // diagnóstico: resíduo final F32 [linhas][10240] de cada chamada do prefill grande
//                  [prefill_M8B=sim] // só com texto: prefixo do prefill grande acima de 2048 numa linha `bloco`, executor M8B
//                  [prefill_pedaco_M8B=<4096..32768, múltiplo de 2048>] // com prefill_M8B=sim: o prefixo vai em linhas `bloco` sucessivas de até esse tamanho, que continuam o mesmo KV
//                  [serve_lote=<1..4> [lote_programas=<dir>]] // LOTE-MUX v1; B4/262k exige plano-j4.tsv e os programas J4 que ele cita; 1 = uma vaga pelo lote (sem justaposto), a rota do modo -fast de uma vaga
//                  [lote_prefixo_reaproveitado=vaga] // só com serve_lote (VAGAS-ADAPTATIVO): KVPREFIXO por vaga, `entrar <s> <total> <maximo> reaproveitar=<G> fnv=<hex>` e guarda no último múltiplo de 2048 de cada prompt
//                  [lote_drafts_juntos=sim] // só com serve_lote (LOTE-PESOS-P3): re-draft avulso no lote e drafts unidos podados das vagas esperando o re-draft das outras para irem juntos
//                  [lote_subconjuntos=j2j3] // só com serve_lote=4 (LOTE-PESOS-P6): J2 e J3 listados em plano-j2.tsv e plano-j3.tsv, um conjunto por par e trinca de vagas, lançamentos agrupados pela forma
//                  [lote_zeragem=alcance] // só com serve_lote (DIFF-8K-262K P1): a abertura zera os caches da QSA só nas páginas de [0, total + maximo + 5) arredondado a 16, tirados do `entrar`; cada passo confere que fica abaixo disso
//                  [lote_estacionamento_sozinha=<1..4096>] // só com serve_lote (DIFF-8K-262K P2): teto de bancos do draft-prefill estacionado, comuns às vagas; a vaga sozinha estaciona o draft das últimas linhas intermediárias que cabem nos bancos e o roda depois do primeiro token
//                  [imagem_linhas_max=<1..262144>] // só com serve_lote e draft_prefill_caminho=bloco (VISAO-PREFILL): por vaga, bancos da entrada multimodal (origem e M-RoPE por slot, vetores de até <linhas> tokens de imagem) e as linhas `imagem` do lote
//                  [torre_visao=<shard>] // só com imagem_linhas_max (VISAO-PREFILL): torre de visão do shard próprio, liga a fonte `pixels` das linhas `imagem`
//                  [prefill_NPU=moe,entrada,saida prefill_NPU_camadas=<0..47 separados por vírgula>]
//                  [prefill_NPU_diretorio=<artefatos.e3> [prefill_NPU_fontes=<texto só de registro>]]
//                  [prefill_lote=<manifesto.json com1..4 casos NPU entrada GDN camada0>]
//                  [prefill_total_tokens=0|2048|4096|8192|16384|32768 pedidos=<protocolo congelado>]
//                  [prefill_prompt_tokens=<1..contexto−1>[,...]] // texto interativo: 1..4 requisições sequenciais, cada uma prefixo2048 e cauda (bloco GPU único ou M1); contexto 32768 ou 262144
//                  [prefill_sessao=aberta] // texto MTP sem tamanhos no argv: `requisicao <total>` antes de cada prompt, requisições ilimitadas na mesma troca
//                  [prefill_prefixo_reaproveitado=0[,<base>...]|sessao] // texto MTP (KVPREFIXO): base de cada requisição (0 ou o prefixo guardado pela anterior), ou =sessao com prefill_sessao=aberta (base no cabeçalho); linha do prompt termina no último múltiplo de 2048
//                  [prefill_continuacao=GPU] // texto MTP: bloco GPU 1..2047 na posição seguinte durante a geração (continuação sem fim)
//                  [prefill_publicacao_engram=fluxo] // publicação Engram do prefill grande sem parar a GPU (gravação no fluxo)
//                  [prefill_tokens=fixados] // tokens do bloco grande copiados de área HOST fixada (H2D sem espera do fluxo)
//                  [prefill_zeragem=apos_entrada_camada0] // serve MTP: zeragem da abertura depois da frente da camada 0
//                  [prefill_estacionamento=sem_espera] // serve MTP: cópia do resíduo do draft estacionado sem cerca do HOST
//                  [prefill_estacionamento_bancos=<0..4096>] // texto MTP: teto de bancos do draft estacionado; sem banco livre o draft pendente e os estacionados rodam antes da linha seguinte
//                  [prefill_engram_inicio=antes_ligacao] // linhas Engram do bloco sem antecipação começam antes da ligação
//                  [prefill_ligacao=reaproveitada] // serve MTP: ligação estática do prefill grande feita na carga; cada bloco refaz só os controles GDN
//                  [prefill_NPU_tokens=2048|4096|8192|16384|32768 pedidos=<protocolo congelado>]
//                  [perfil_prefill=desligado|etapas|etapas_amostradas|etapas_amostradas_HOST_E3|subetapas_amostradas_HOST_E3|reserva|registros|registros_sem_temporizacao|registros_faixa_previa] // instrumentado, não benchmark de produção
//                  [diagnostico_prefill_MOE=desligado|primeira_rota|HC_camada3|norma_HC_camada3|projecao_QSA_HC_camada3|publicacao_local_QSA_HC_camada3|fontes_combinar_QSA_HC_camada3|produtores_QSA_HC_camada3|HC_atencao_produtores_QSA_camada3|HC_baixo_publicacao_camada3] // opt-in, capacidade2048 nos modos HC
//                  [sonda_NPU_GPU=desligado|primeiro_comando] // nove eventos GPU E3, sem tempos CPU ou novas cercas
//                  [prefill_preparo_B=antecipado|antecipado_faixa_apos_X] // densas E3: preparo de B antes da espera de entrada (mesmos bits)
//                  [draft_prefill_formas=16,32,64] // formas largas do draft-prefill (redraft-m<M> no redraft_diretorio)
//                  [draft_prefill_caminho=janelas|bloco] // bloco: KV do draft pelos kernels de bloco do prefill (draft_prefill_bloco_hip.h)
//                  [draft_cabeca=inteira|podada draft_selecao=<ids.i32le> [draft_selecao_manifesto=<caminho só de registro>]]
//                  [despejo=<dir> despejar=<nome,prefixo*,...> [despejo_posicoes=<de>-<ate>]]
//                  [programa_mtp=<verify-m4.mkg1> manifesto_mtp=<tsv> programa_draft=<draft-passo-m1.mkg1>
//                   manifesto_draft=<tsv> programa_publicar=<publicar-m4.mkg1> manifesto_publicar=<tsv>] [series=1]
//                  [programa_draft3=<draft-passo-m1x3.mkg1> manifesto_draft3=<tsv>]  (decode em lote: 3 drafts, 1 lançamento)
//                   (com draft_cabeca=inteira, draft_selecao só vale para um draft-passo-m1x3
//                    com a cabeça podada de N linhas: bancos global.draft.cabeca_podada.{peso,escala,mapa} preenchidos
//                    na carga; seleção de N IDs, ou de N − 4224 com draft_selecao_texto=sim e N = 36992 (seleção de
//                    32768) ou 69760 (seleção de 65536), cuja cauda de 4224 linhas é refeita no primeiro mtp de cada
//                    requisição com os IDs do prompt fora da seleção)
//                  [programa_draft3_redraft=<dir com draft-passo-m1x3-r1..r3.mkg1/.tsv>]]  (re-draft no lançamento dos drafts)
//   O parser ainda lê modo=producao|programa, so_carga, amostra, execucoes, tokens e modo_producao; o executar_motor
//   recusa qualquer modo fora do serve, so_carga, amostra e carregar=0 logo depois de ler as opções; o protocolo é
//   separado antes da leitura, então toda recusa sai no stderr da captura.
//   series=1 (serve): depois do último passo, as séries passo a passo de cada executor (linhas SERIE: tempo_hipEvent,
//   parede, sobra e passo do host), para a janela quieta; não muda nenhum passo.
//   MTP (programa_mtp/draft/publicar): o protocolo ganha `mtp <âncora> <posição> <limite>` e o replay forçado do
//   contrato A16 `forcar <âncora> <posição> <p1> <p2> <p3> <n>` (modo_serve.h::LacoServeMTP); cada passo MTP imprime
//   no stderr a linha `mtp tempos` (modo=sincrono: parede e kernel hipEvent de cada draft, verify, publicação e
//   re-drafts; modo=lote, o padrão com cabeça draft inteira e formas de re-draft: parede e hipEvent de cada lote).
//   cap: o CAP da recorrência da GDN sai do programa (modo_serve.h::cap_do_programa, registros de k
//   [B][16][CAP][128]); cap=<CAP> diferente do programa é erro;
//   modo=serve: processo filho do orquestrador (runtime/serve_395.py): só os bancos de peso do plano, programa ligado,
//   Engram síncrono sobre a tabela de <pesos> e o protocolo de linha de modo_serve.h no stdin/stdout. O stdout do
//   processo vira o stderr (as linhas da sessão e do host) e o protocolo sai num descritor duplicado do stdout
//   original. prefillM=/manifestoM= (M = 16, 32, 64): compatibilidade de manifesto das formas de prefill (o motor
//   nativo executa todo prefill pelo ExecutorPrefillGrandeHIP / ExecutorDraftPrefillBlocoHIP); pedidos=<arquivo>: o mesmo
//   protocolo lido de um arquivo em vez do stdin (provas e TTFT), com uma linha "serve pedido ..." por pedido. O nível quente do serve tem o S do programa
//   (elementos do manifesto / 160, gerador --engram-slots), porque o gather Engram do MKG1 lê o banco inteiro com a
//   quantidade fixada na emissão; o vínculo global.engram.nivel_quente é alocado por último e o S tem de caber em
//   (memória livre da GPU depois de ligar o programa − 2 GiB) / 160 (D-MI300-32 item 4; engram_sincrono.h,
//   dimensionar_nivel_quente, que recusa S maior); quente_linhas=<S> diferente do programa é erro, e S abaixo de 16·M
//   é erro; despejo=: conferência do primeiro token (PRIMEIRO-TOKEN): depois de cada passo na faixa de posições, os
//   buffers fora de peso cujos nomes casam com `despejar` (vírgulas; um '*' casa qualquer meio, ex. global.logits
//   ou L*.hyper_input) são lidos inteiros e gravados em <dir>/p<posição>.<nome>.bin, crus no dtype do manifesto;
//   pesos: shards completos (shard ausente ou truncado é erro na carga própria);
//   cabecalhos: os 131 shards, ou só os cabeçalhos deles com os mesmos nomes (padrão: pesos); config: padrão
//   <pesos>/config.json;
//   bancos=completo: o plano inteiro (o serve exige completo).
//   modo_serve=<bits>: aceita por compatibilidade com os JSONs de motor já publicados (sem efeito nos executores
//   nativos hipGraph_t da biblioteca compartilhada).
//   DRAFT-PREFILL-BLOCO (draft_prefill_caminho=bloco): reserva a arena antes do Engram (ReservaDraftPrefillBlocoHIP) e
//   liga ExecutorDraftPrefillBlocoHIP (draft_prefill_bloco_hip.h) ao laço; o KV do draft dos sub-blocos do prompt sai
//   dos kernels de bloco do prefill sobre os pesos MTP do re-draft M1. Com serve_lote (servir_lote_justaposto.h), uma
//   reserva para as N vagas e um executor por vaga, ligado aos caches do draft M1 dela. Sem a opção, nada muda.
// Saída: linhas "chave=valor" e, por caminho, "RESULTADO <caminho> ok|failed ..." (o chamador grava no registro.tsv).
// Compilação: pela receita versionada (scripts/receita_build_395.sh), na unidade mk395_motor_hip.hip.
// @package megakernel.host_win
// @llmdoc Host C++ padrão + HIP (sem POSIX no Windows), com pesos carregados por tensor e executores nativos hipGraph_t na DLL.
//   Decode M1/MTP3 e prefill M16/M32/M64 compartilham pesos, estados target e Engram; entradas e temporários são
//   privados por forma. prefill_prompt_tokens admite de uma a quatro requisições textuais conhecidas antes de HIP,
//   mantém stdin para a cauda (um bloco externo só na GPU ou passos M1) e o MTP, e não renova capacidade NPU
//   além do plano: com várias requisições o plano E3 é o de lote (um prefixo por requisição, fechado no último
//   fim). prefill_continuacao=GPU aceita, na geração MTP, blocos GPU de continuação sem renovar o plano NPU.
//   prefill_sessao=aberta (FRENTE-SESSAO): o mesmo caminho textual sem tamanhos no argv; cada requisição começa pela
//   linha `requisicao <total>` (resposta `requisicao <ordinal>`), que amplia o plano NPU com o prefixo dela; cabeçalho
//   inválido, ou primeira linha da requisição recusada, responde `recusado <motivo>` sem mudar estado e a sessão
//   segue entre requisições; o EOF entre requisições encerra a sessão (recibo RESULTADO NPU SESSAO).
//   prefill_prefixo_reaproveitado (KVPREFIXO) liga o reaproveitamento do KV do prefixo entre as requisições da troca:
//   cada requisição corta uma linha do prompt na guarda G (último múltiplo de 2048 do prompt) e guarda ali os estados
//   que não são indexados pela posição; com a lista de bases (lote textual), a requisição seguinte com base G começa
//   pela linha `retomar G <fnv>`; com =sessao (junto de prefill_sessao=aberta), pelo cabeçalho `requisicao <total>
//   reaproveitar=G fnv=<hex>`. Nos dois casos o prompt segue a partir de G, com a partição de uma troca nova com
//   base 0 (mesmos sub-blocos de 2048 e mesma cauda).
//   prefill_grande seleciona explicitamente o executor externo
//   F2/F3/F4/F5/F9 com bancos reais reservados antes do Engram; passos decode mantêm MKG1.
//   prefill_total_tokens=N opta pelo controle comum GPU/NPU no serve simples: admite
//   o protocolo inteiro antes de HIP e divide somente o prompt em blocos2048 iguais.
//   A não usa opções E3; B exige prefill_NPU_tokens=N explícito, preservando sua admissão.
//   prefill_total mede uma única parede do primeiro atendimento ao retorno do último
//   bloco do prompt, incluindo entreblocos; não soma tempos parciais nem mede latência GPU.
//   prefill_NPU_tokens legado conserva protocolo e timer prefill_NPU_total compatíveis.
//   B mantém explicitamente a admissão E3 existente; não há fallback NPU para GPU.
//   prefill_lote=<manifesto.json> admite até quatro casos NPU camada0 antes de HIP,
//   com uma carga e alocações reutilizadas; fim intermediário não destrói contexto.
//   O lote admite despejo=... despejar=global.logits somente na tomada funcional:
//   último bloco de cada prompt e15M1 seguintes (32k sóprompt), por diretório real
//   da requisição. Reserva logits uma vez antes do Engram; não é medição clean.
//   Reuso de alocações não promete residência física permanente sob o driver.
//   Nenhuma dessas opções qualifica numericamente ou autoriza executar o multibloco.
//   perfil_prefill=reserva adquire os486eventos e conserva consulta de memória/cerca/recibo,
//   mas não registra nem coleta os eventos de etapas; não declara cobertura temporal.
//   perfil_prefill=registros mantém as486reservas e tenta os486registros de cada bloco,
//   sem tabela de etapas, Query ou ElapsedTime de etapas; conserva fence/recibo e não declara tempos.
//   registros_sem_temporizacao reutiliza o mesmo caminho de registros com hipEventDisableTiming
//   somente nas486aquisições adicionais; recursos opacos não são equiparados aos temporizados.
//   registros_faixa_previa usa486registros DisableTiming antes dos programas/relógio HOST/antecipação,
//   sem registros intercalados ou evento final da cadeia; somente o recibo MoE limpa pendência.
//   etapas_amostradas mantém486handles temporizados,433registros prévios e53na cadeia:
//   coleta52recortes após recibo MoE, com escopo HOST/NPU/transferências não isoladas.
//   Despejos usam reserva real de logits anterior ao Engram, sem mudar o default.
//   etapas_amostradas_HOST_E3 preserva o perfil285 e acrescenta envelopes HOST
//   limitados, exportados depois da conclusão normal, nunca tempos device NPU/DMA.
//   subetapas_amostradas_HOST_E3 é opt-in separado: GDN0/QSA3, HC e MoE internos,
//   42intervalos internos e3agregados por bloco,485visitas externas e24subfronteiras;
//   conserva486TIMED/433prévios, usa46dos53reais, reservas e cercas. Não mede GPU ativa.
//   Diagnóstico primeira_rota é opt-in em etapas ou nos dois modos amostrados HOST E3:
//   preserva dois primeiros escritores independentes, ID_REPETIDO e PESO_INVALIDO,
//   em banco próprio pré-Engram e na mesma zeragem/D2H/cerca; não altera433/53.
//   Conferência HOST após cerca não prova primeiro produtor físico, menor token ou
//   causa a montante; o diagnóstico pode perturbar a execução e não corrige não reprodução.
//   Os dois testemunhos incluem resumos GPU de entradaBF16/logitsF32 relidos após
//   a cauda e antes do reúso; não certificam os operandos originalmente consumidos
//   nem excluem corrupção transitória anterior. A reserva própria usa sizeof completo.
//   HC_camada3 seleciona separadamente os mesmos vencedores mais um bracketGPU de
//   normado/baixo antesHC_CIMA e X depois, só no HC_MoE3. Reserva tabela por todos
//   os tokens pré-Engram; acrescenta2kernels/chamada e amplia bytes de zeragem/D2H
//   do controle próprio, sem nova API de zeragem/D2H/cerca. Não é execução neutra.
//   O modo anterior não aloca tabela nem exige payloadHC. Ambos ficam desligados
//   por padrão; ausência, identidade divergente e não reprodução são inconclusivos.
//   norma_HC_camada3 preserva esses snapshots e acrescenta entradas da norma fundida
//   e resíduoB/normado antes de HC_BAIXO:4kernels diagnósticos totais por chamada.
//   Resíduos/norma/injeção respeitam quatro ramos; saídaQSA é comum entre ramos,
//   peso é resumido uma vez por chamada. Tabelas próprias não recebem memset;
//   esse modo declara seu controle/memset/D2H próprio pré-Engram.
//   projecao_QSA_HC_camada3 preserva norma/HC/pós-cauda e acrescenta um kernel
//   depois de todaQSA3, antes de o_proj:24cabeçasBF16 por token e escalaF32
//   compartilhada por chamada. São5kernels totais, tabela própria sem memset e
//   controle maior somente nesse modo. Não resumeNF de pesoINT8 nem certifica
//   integridade por finitude, registradores ou ausência de corrupção transitória.
//   publicacao_local_QSA_HC_camada3 preserva os cinco kernels e observa a saída
//   da própria cabeça/token numa variante do wrapper de combinação QSA3. Mesma
//   primitiva e32combinações emM2048; zero lançamentos novos, barreiraCTA e
//   varreduraBF16 locais extras. Não é conclusão global do kernel nem execução
//   neutra. Tabela por cabeça e controle próprios préEngram, sem captura de gate/parciais.
//   fontes_combinar_QSA_HC_camada3 é modo independente M2048/janela64/partes9/
//   tilesPorParte16, recusando outras formas sem mudar históricos. Antes da primitiva,
//   thread0 guarda pares mp/lp e classes inteiras de numeradores/gate ativos;
//   todasthreads atravessam barreiraCTA extra. Depois copia pesosativos/oito
//   parcelasLDS sem recalcular denfinal, preservando BF16local e cadeia tardia.
//   Estados anterior/posterior são próprios por cabeça/token; fontes inativas não
//   são lidas. Contrato device inválido publica inconclusão e saídaCTA uniforme,
//   sem trap ou trocar erroMoE. Reserva própria préEngram amplia somente sua
//   memset/D2H existente; cinco kernels diagnósticos preservados, zero lançamentos
//   ou cercasHOST novos. Há varreduras/escritas/4bytesLDS/barreira extras; custo
//   temporal não medido, neutralidade e operandos originais não certificados.
//   produtores_QSA_HC_camada3 preserva o prefixo499 e todas as tabelas históricas;
//   acrescenta três tabelas próprias préEngram sem memset e controle de274176bytes.
//   Observa P0/P1/A0/A1 somente em camada3/p0/M2048:67kernels novos além dos5
//   históricos, zero fora desse escopo, sem novas cercas ou CAS. Capacidades K/V
//   e tabela vêm dos vínculos físicos; resumos não certificam operandos originais.
//   HC_atencao_produtores_QSA_camada3 preserva507 e observa fontes simultâneas antesHC_CIMA;
//   usa tail na faixaP0 e destinoHOSTheap retido antes dos pais, sem ampliar recibo324640B.
//   HC_baixo_publicacao_camada3 acrescenta testemunho5024B com prefixo5016B intacto,
//   varianteHCbaixo capturando registradores/contadores e releitura antesHCcima.
//   Destinoheap5056B e segundaD2H5024B precedem a mesma cerca sob retenção516;
//   onzealocaçõesGPU permanecem; o mesmo controle reserva280320B no opt-in535.
//   Um kernel64threads semeia/relê sentinelas em anteriores[0..63] do controle
//   disjunto antesHIPmemset dos contadoresREAIS, com máscara própria;
//   o kernelposterior preserva snapshot→store0corretivo→ORpresença antesGEMM.
//   sonda_NPU_GPU=primeiro_comando mantém os demais perfis desligados e reserva
//   nove eventos na sessão E3 antes do Engram. Coleta somente no término normal,
//   após consumo HIP e join; intervalos observáveis não isolam DMA/NPU/CPU.
//   Registros podem alterar submissão; marcas represadas deixam a separação inconclusiva.
//   Falha diagnóstica da sonda é preservada até o fechamento E3 existente publicar
//   seu desfecho; não remove guardas nem converte término do processo em fence.
//   prefill_preparo_B (candidata 1131 gdn0-npu-sobreposicao, desligada por padrão) exige
//   densa E3 cedida (entrada ou saida): antecipado enfileira preparar_B_W8_E3 antes da
//   espera de entrada; antecipado_faixa_apos_X também faz a faixa GPU complementar
//   esperar o preparo de X. Substitui MEGAKERNEL_E3_PREPARO_B_ANTECIPADO, que recusa a sessão E3.
#if defined(MK395_MODELO_MISTRAL5_NANO)
// Motor nativo gfx1151 do Mistral 5 Nano (`NemoChonk-Nano-95B-A7B-Preview`): 44 blocos físicos + MTP depth=3.
// Compila exclusivamente os 25 kernels nativos do Mistral 5 Nano (`0 B/lane` spill) com o mesmo símbolo ABI
// `mk395_motor_executar(const InterfaceMotor*)` usado pelo residente e pelo servidor HTTP.
#include "interface_motor.h"
#include "interface_mistral5_abi.h"
#include "executor_mistral5_hip.h"
#include "torre_visao_pixtral_hip.h"
#include "secao_pixels.h"
#if !defined(__HIP_DEVICE_COMPILE__)
#if defined(_WIN32)
#include "memoria_processo.h"
#include "secao_pixels_win32.h"
#else
#include "memoria_processo_posix.h"
#include "secao_pixels_posix.h"
#endif
#endif
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <iostream>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>
#if defined(_WIN32)
#include <fcntl.h>
#include <io.h>
#define MK395_M5_EXPORTAR __declspec(dllexport)
#else
#include <fcntl.h>
#include <unistd.h>
#define MK395_M5_EXPORTAR __attribute__((visibility("default")))
#endif

namespace {

using namespace megakernel::host_win;
using namespace megakernel::host_win::mistral5;

/**
 * Separa o descritor 1 (protocolo) e redireciona stdout para stderr na DLL do Mistral 5 Nano.
 *
 * @return std::FILE* fluxo de protocolo pronto para linhas `pronto`/`token`/`fim`
 * @throws std::runtime_error falha ao duplicar descritor
 */
std::FILE* separar_protocolo_m5() {
    std::fflush(stdout);
#if defined(_WIN32)
    const int fd_prot=_dup(1);
    if(fd_prot<0) throw std::runtime_error("separar_protocolo_m5: _dup(1) failed");
    if(_dup2(2,1)<0) { _close(fd_prot); throw std::runtime_error("separar_protocolo_m5: _dup2(2,1) failed"); }
    (void)_setmode(fd_prot,_O_BINARY);
    std::FILE* f=_fdopen(fd_prot,"wb");
    if(!f) { _close(fd_prot); throw std::runtime_error("separar_protocolo_m5: _fdopen failed"); }
    return f;
#else
    const int fd_prot=::fcntl(1,F_DUPFD_CLOEXEC,0);
    if(fd_prot<0) throw std::runtime_error("separar_protocolo_m5: fcntl(F_DUPFD_CLOEXEC) failed");
    if(::dup2(2,1)<0) { ::close(fd_prot); throw std::runtime_error("separar_protocolo_m5: dup2(2,1) failed"); }
    std::FILE* f=::fdopen(fd_prot,"wb");
    if(!f) { ::close(fd_prot); throw std::runtime_error("separar_protocolo_m5: fdopen failed"); }
    return f;
#endif
}

/** Opções de execução do motor nativo Mistral 5 Nano lidas de `argv`. */
struct OpcoesMistral5 {
    std::string pesos;
    uint32_t contexto=65536u;
    uint32_t vagas=1u;
    uint32_t gdn_mxfp4=0u;
    bool gdn_mxfp4_explicito=false;
    bool delta_e8m0=true;
    bool delta_e8m0_explicito=false;
    std::string kv_cache="fp8";
    std::string modo="serve";
    std::string torre_visao;
    uint32_t imagem_linhas_max=0u;
    bool usar_mtp=true;
    uint32_t mtp_profundidade=1u;
    bool mtp_adaptativo=false;
    bool mtp_hibrido=true;
    bool usar_lookup=true;
    bool dedup_moe_m4=true;
    bool usar_triagem=true;
    bool usar_prefill_wmma=true;
    bool prefixo_por_vaga=false;
    bool perfil=false;
};

/**
 * Converte string decimal não-negativa estrita em `uint64_t` (recusa sinal, lixo ou overflow).
 *
 * @param s texto decimal
 * @param valor_out resultado validado
 * @return bool verdadeiro se válido
 */
bool analisar_u64_estrito(const std::string& s,uint64_t& valor_out) {
    if(s.empty()) return false;
    uint64_t acc=0ull;
    for(const char c:s) {
        if(c<'0' || c>'9') return false;
        const uint64_t d=uint64_t(c-'0');
        if(acc>(UINT64_MAX-d)/10ull) return false;
        acc=acc*10ull+d;
    }
    valor_out=acc;
    return true;
}

/**
 * Converte string inteira com sinal estrita em `int64_t` (recusa lixo ou overflow).
 *
 * @param s texto inteiro
 * @param valor_out resultado validado
 * @return bool verdadeiro se válido
 */
bool analisar_i64_estrito(const std::string& s,int64_t& valor_out) {
    if(s.empty()) return false;
    size_t i=0u;
    bool neg=false;
    if(s[0]=='-') { neg=true; i=1u; }
    if(i>=s.size()) return false;
    uint64_t mag=0ull;
    if(!analisar_u64_estrito(s.substr(i),mag)) return false;
    if(neg) {
        if(mag>uint64_t(INT64_MAX)+1ull) return false;
        valor_out=(mag==uint64_t(INT64_MAX)+1ull) ? INT64_MIN : -int64_t(mag);
    } else {
        if(mag>uint64_t(INT64_MAX)) return false;
        valor_out=int64_t(mag);
    }
    return true;
}

/**
 * Analisa `argv` do motor Mistral 5 Nano em modo `serve` em modo estritamente fail-loud.
 *
 * @param argc número de argumentos
 * @param argv argumentos (`chave=valor`)
 * @return OpcoesMistral5 opções validadas
 * @throws std::runtime_error opção desconhecida, repetida, malformada ou fora da faixa
 */
OpcoesMistral5 ler_opcoes_mistral5(int argc,char** argv) {
    OpcoesMistral5 o;
    bool viu_pesos=false,viu_modo=false,viu_ctx=false,viu_vagas=false,viu_kv=false;
    bool viu_mtp=false,viu_mtp_prof=false,viu_mtp_adapt=false,viu_mtp_hib=false,viu_lookup=false,viu_dedup=false;
    bool viu_triagem=false,viu_prefill_wmma=false,viu_prefixo=false,viu_perfil=false;
    for(int i=1;i<argc;++i) {
        const std::string arg=argv[i];
        const size_t eq=arg.find('=');
        if(eq==std::string::npos) {
            throw std::runtime_error("mistral5: invalid argument without '=': "+arg);
        }
        const std::string k=arg.substr(0,eq),v=arg.substr(eq+1);
        if(k=="pesos") {
            if(viu_pesos || v.empty()) throw std::runtime_error("mistral5: pesos= repeated or empty");
            o.pesos=v; viu_pesos=true;
        } else if(k=="modo") {
            if(viu_modo) throw std::runtime_error("mistral5: modo= repeated");
            o.modo=v; viu_modo=true;
        } else if(k=="contexto") {
            if(viu_ctx) throw std::runtime_error("mistral5: contexto= repeated");
            uint64_t c=0ull;
            if(!analisar_u64_estrito(v,c) || c==0ull || (c%16ull)!=0ull ||
               c>uint64_t(dimensoes_mistral5::CONTEXTO_MAX_NATIVO))
                throw std::runtime_error("mistral5: invalid contexto: "+v);
            o.contexto=uint32_t(c); viu_ctx=true;
        } else if(k=="serve_lote") {
            if(viu_vagas) throw std::runtime_error("mistral5: serve_lote= repeated");
            uint64_t n=0ull;
            if(!analisar_u64_estrito(v,n) || n<1ull || n>8ull)
                throw std::runtime_error("mistral5: serve_lote accepts 1..8: "+v);
            o.vagas=uint32_t(n); viu_vagas=true;
        } else if(k=="gdn_mxfp4") {
            if(o.gdn_mxfp4_explicito) throw std::runtime_error("mistral5: gdn_mxfp4= repeated");
            uint64_t m=0ull;
            if(!analisar_u64_estrito(v,m) || (m!=0ull && m!=6ull))
                throw std::runtime_error("mistral5: gdn_mxfp4 accepts 0 (Normal) or 6 (--fast): "+v);
            o.gdn_mxfp4=uint32_t(m); o.gdn_mxfp4_explicito=true;
        } else if(k=="mxfp4_delta_e8m0") {
            if(o.delta_e8m0_explicito) throw std::runtime_error("mistral5: mxfp4_delta_e8m0= repeated");
            if(v=="1" || v=="sim" || v=="true") o.delta_e8m0=true;
            else if(v=="0" || v=="nao" || v=="false") o.delta_e8m0=false;
            else throw std::runtime_error("mistral5: invalid mxfp4_delta_e8m0: "+v);
            o.delta_e8m0_explicito=true;
        } else if(k=="kv_cache") {
            if(viu_kv) throw std::runtime_error("mistral5: kv_cache= repeated");
            if(v!="fp8") {
                throw std::runtime_error("mistral5: only kv_cache=fp8 is supported by ExecutorMistral5HIP (got: "+v+")");
            }
            o.kv_cache=v; viu_kv=true;
        } else if(k=="torre_visao") {
            if(!o.torre_visao.empty() || v.empty()) throw std::runtime_error("mistral5: torre_visao= repeated or empty");
            o.torre_visao=v;
        } else if(k=="imagem_linhas_max") {
            if(o.imagem_linhas_max!=0u) throw std::runtime_error("mistral5: imagem_linhas_max= repeated");
            uint64_t lim=0ull;
            if(!analisar_u64_estrito(v,lim) || lim==0ull || lim>16384ull)
                throw std::runtime_error("mistral5: invalid imagem_linhas_max: "+v);
            o.imagem_linhas_max=uint32_t(lim);
        } else if(k=="mtp") {
            if(viu_mtp) throw std::runtime_error("mistral5: mtp= repeated");
            if(v=="1" || v=="sim" || v=="true") o.usar_mtp=true;
            else if(v=="0" || v=="nao" || v=="false") o.usar_mtp=false;
            else throw std::runtime_error("mistral5: invalid mtp: "+v);
            viu_mtp=true;
        } else if(k=="mtp_profundidade") {
            if(viu_mtp_prof) throw std::runtime_error("mistral5: mtp_profundidade= repeated");
            uint64_t pr=0ull;
            if(!analisar_u64_estrito(v,pr) || pr<1ull || pr>3ull)
                throw std::runtime_error("mistral5: mtp_profundidade accepts 1..3: "+v);
            o.mtp_profundidade=uint32_t(pr);
            viu_mtp_prof=true;
        } else if(k=="mtp_adaptativo") {
            if(viu_mtp_adapt) throw std::runtime_error("mistral5: mtp_adaptativo= repeated");
            if(v=="1" || v=="sim" || v=="true") o.mtp_adaptativo=true;
            else if(v=="0" || v=="nao" || v=="false") o.mtp_adaptativo=false;
            else throw std::runtime_error("mistral5: invalid mtp_adaptativo: "+v);
            viu_mtp_adapt=true;
        } else if(k=="mtp_hibrido") {
            if(viu_mtp_hib) throw std::runtime_error("mistral5: mtp_hibrido= repeated");
            if(v=="1" || v=="sim" || v=="true") o.mtp_hibrido=true;
            else if(v=="0" || v=="nao" || v=="false") o.mtp_hibrido=false;
            else throw std::runtime_error("mistral5: invalid mtp_hibrido: "+v);
            viu_mtp_hib=true;
        } else if(k=="lookup") {
            if(viu_lookup) throw std::runtime_error("mistral5: lookup= repeated");
            if(v=="1" || v=="sim" || v=="true") o.usar_lookup=true;
            else if(v=="0" || v=="nao" || v=="false") o.usar_lookup=false;
            else throw std::runtime_error("mistral5: invalid lookup: "+v);
            viu_lookup=true;
        } else if(k=="dedup_moe") {
            if(viu_dedup) throw std::runtime_error("mistral5: dedup_moe= repeated");
            if(v=="1" || v=="sim" || v=="true") o.dedup_moe_m4=true;
            else if(v=="0" || v=="nao" || v=="false") o.dedup_moe_m4=false;
            else throw std::runtime_error("mistral5: invalid dedup_moe: "+v);
            viu_dedup=true;
        } else if(k=="triagem") {
            if(viu_triagem) throw std::runtime_error("mistral5: triagem= repeated");
            if(v=="1" || v=="sim" || v=="true") o.usar_triagem=true;
            else if(v=="0" || v=="nao" || v=="false") o.usar_triagem=false;
            else throw std::runtime_error("mistral5: invalid triagem: "+v);
            viu_triagem=true;
        } else if(k=="prefill_wmma") {
            if(viu_prefill_wmma) throw std::runtime_error("mistral5: prefill_wmma= repeated");
            if(v=="1" || v=="sim" || v=="true") o.usar_prefill_wmma=true;
            else if(v=="0" || v=="nao" || v=="false") o.usar_prefill_wmma=false;
            else throw std::runtime_error("mistral5: invalid prefill_wmma: "+v);
            viu_prefill_wmma=true;
        } else if(k=="lote_prefixo_reaproveitado") {
            if(viu_prefixo) throw std::runtime_error("mistral5: lote_prefixo_reaproveitado= repeated");
            if(v!="vaga") throw std::runtime_error("mistral5: lote_prefixo_reaproveitado accepts only 'vaga': "+v);
            o.prefixo_por_vaga=true;
            viu_prefixo=true;
        } else if(k=="perfil") {
            if(viu_perfil) throw std::runtime_error("mistral5: perfil= repeated");
            if(v=="1" || v=="sim" || v=="true") o.perfil=true;
            else if(v=="0" || v=="nao" || v=="false") o.perfil=false;
            else throw std::runtime_error("mistral5: invalid perfil: "+v);
            viu_perfil=true;
        } else {
            throw std::runtime_error("mistral5: unknown option: "+k);
        }
    }
    if(o.modo!="serve") throw std::runtime_error("mistral5: only modo=serve is supported");
    if(!o.torre_visao.empty() && o.imagem_linhas_max==0u)
        throw std::runtime_error("mistral5: torre_visao= requires imagem_linhas_max=");
    if(o.imagem_linhas_max>0u && o.torre_visao.empty())
        throw std::runtime_error("mistral5: imagem_linhas_max= requires torre_visao=");
    return o;
}

/**
 * Bloco zerado único de 30,19 MiB compartilhado entre vagas para resetar os estados recorrentes GDP via D2D
 * (`~0,15 ms` a ~200 GB/s em vez de `~65 ms` no `hipMemset` do ROCm Windows em `gfx1151`).
 */
struct BlocoZerosGDPMistral5 {
    float* s_zeros = nullptr;
    float* conv_zeros = nullptr;
    BlocoZerosGDPMistral5() = default;
    BlocoZerosGDPMistral5(const BlocoZerosGDPMistral5&) = delete;
    BlocoZerosGDPMistral5& operator=(const BlocoZerosGDPMistral5&) = delete;
    ~BlocoZerosGDPMistral5() {
        if (s_zeros) (void)hipFree(s_zeros);
        if (conv_zeros) (void)hipFree(conv_zeros);
    }
    void inicializar() {
        const size_t bs = size_t(EstadoVagaMistral5HIP::FLOATS_S_TOTAL) * sizeof(float);
        const size_t bc = size_t(EstadoVagaMistral5HIP::FLOATS_CONV_TOTAL) * sizeof(float);
        if (hipMalloc(reinterpret_cast<void**>(&s_zeros), bs) != hipSuccess || hipMemset(s_zeros, 0, bs) != hipSuccess ||
            hipMalloc(reinterpret_cast<void**>(&conv_zeros), bc) != hipSuccess || hipMemset(conv_zeros, 0, bc) != hipSuccess) {
            throw std::runtime_error("mistral5: failed to allocate zeroed GDP reset template");
        }
    }
};

/**
 * Zera in-place os estados recorrentes GDP (30,19 MiB) via cópia D2D de `zeros` (~0,15 ms) e reseta contadores.
 *
 * @param vaga estado pré-alocado da vaga
 * @param zeros bloco zerado de referência para D2D rápido
 * @return void
 * @throws std::runtime_error falha HIP no `hipMemcpyAsync`
 */
void resetar_vaga_mistral5_inplace(EstadoVagaMistral5HIP& vaga,const BlocoZerosGDPMistral5& zeros) {
    using namespace dimensoes_mistral5;
    if(vaga.contaminada) {
        throw std::runtime_error("mistral5: slot contaminated by an earlier HIP failure");
    }
    if(hipMemcpyAsync(vaga.gdp_estado_s_bloco,zeros.s_zeros,size_t(EstadoVagaMistral5HIP::FLOATS_S_TOTAL)*sizeof(float),
                      hipMemcpyDeviceToDevice,vaga.stream_exec)!=hipSuccess ||
       hipMemcpyAsync(vaga.gdp_conv_bloco,zeros.conv_zeros,size_t(EstadoVagaMistral5HIP::FLOATS_CONV_TOTAL)*sizeof(float),
                      hipMemcpyDeviceToDevice,vaga.stream_exec)!=hipSuccess ||
       hipStreamSynchronize(vaga.stream_exec)!=hipSuccess) {
        vaga.contaminada=true;
        throw std::runtime_error("mistral5: D2D reset of GDP states failed");
    }
    vaga.posicao_atual=0u;
    vaga.pode_adiantar=false;
    vaga.mtp_kv_posicao=0u;
    vaga.ultimo_oculto_pronto=false;
    vaga.mtp_ema_aceitos=2.5f;
    vaga.mtp_pular_restantes=0u;
    vaga.mtp_pausa_atual=4u;
    vaga.mtp_rodadas_baixas=0u;
    vaga.escolha_mtp={};
    vaga.historico_tokens.clear();
    vaga.lookup_falhas_seguidas=0u;
    vaga.lookup_pular_restantes=0u;
    vaga.amostragem={};
}

/** Imagem Pixtral registrada numa vaga (grade pós-merge 2×2, hash de conteúdo e deslocamento no banco `buf_visao_emb`). */
struct ImagemVagaM5 {
    uint32_t inicio=0u;   ///< primeiro slot `[IMG]` no prompt
    uint32_t h_m=0u;      ///< linhas pós-merge
    uint32_t w_m=0u;      ///< colunas pós-merge
    uint32_t off_emb=0u;  ///< índice inicial em `vaga.buf_visao_emb` (ignorado quando `eh_prefixo == true`)
    uint64_t hash=0ull;   ///< hash de 64 bits da imagem (CRC-32 nos 32 bits baixos)
    bool eh_prefixo=false;///< verdadeiro para imagem inteira antes de `base_reaproveitada` (fonte `prefixo`)
    uint32_t span_prompt() const noexcept { return h_m * (w_m + 1u); }  ///< `h_m` linhas × (`w_m` `[IMG]` + 1 `[IMG_BREAK]`/`[IMG_END]`)
};

/** Assinatura de imagem salva no snapshot de prefixo de uma vaga Mistral 5 (`inicio < posicao_guarda`). */
struct ImagemGuardadaM5 {
    uint32_t inicio=0u;
    uint32_t h_m=0u;
    uint32_t w_m=0u;
    uint64_t hash=0ull;
    bool operator==(const ImagemGuardadaM5& o) const noexcept {
        return inicio==o.inicio && h_m==o.h_m && w_m==o.w_m && hash==o.hash;
    }
};

/**
 * Snapshot GPU + host do prefixo salvo por vaga (`lote_prefixo_reaproveitado=vaga`) do Mistral 5 Nano.
 *
 * @llmdoc Guarda os `30,19 MiB` de estado recorrente mutável (`gdp_s` 24 MiB, `gdp_conv` 6,19 MiB e `oculto_ultimo`
 *   6 KiB para o MTP), mais `historico_tokens[0..G)` e as assinaturas de imagens no host. As 9 camadas de KV DSA
 *   (`8` tronco + `1` MTP) permanecem in-place nos buffers da própria vaga (`[0..G-1]` no tronco e `[0..G-2]` no MTP)
 *   sem cópia adicional, pois `dsa_preparar_fp8_m16` grava estritamente por posição individual.
 */
struct PrefixoSalvoMistral5HIP {
    float* gdp_s=nullptr;             ///< [32, 24, 64, 128] FP32 (24 MiB)
    float* gdp_conv=nullptr;          ///< [32, 16896, 3] FP32 (6,19 MiB)
    uint16_t* oculto_ultimo=nullptr;  ///< [3072] BF16 estado oculto do token `G - 1` (6 KiB)
    bool alocado=false;
    uint32_t posicao_guarda=0u;
    uint64_t fnv_guarda=0ull;
    std::vector<int32_t> historico_tokens;
    std::vector<ImagemGuardadaM5> imagens_guarda;

    PrefixoSalvoMistral5HIP() = default;
    PrefixoSalvoMistral5HIP(const PrefixoSalvoMistral5HIP&) = delete;
    PrefixoSalvoMistral5HIP& operator=(const PrefixoSalvoMistral5HIP&) = delete;
    ~PrefixoSalvoMistral5HIP() { liberar(); }

    /** Aloca os `30,19 MiB` do snapshot recorrente na GPU. @throws std::runtime_error erro HIP */
    void inicializar() {
        liberar();
        const size_t bs=size_t(EstadoVagaMistral5HIP::FLOATS_S_TOTAL)*sizeof(float);
        const size_t bc=size_t(EstadoVagaMistral5HIP::FLOATS_CONV_TOTAL)*sizeof(float);
        const size_t bo=size_t(dimensoes_mistral5::OCULTO)*sizeof(uint16_t);
        if(hipMalloc(reinterpret_cast<void**>(&gdp_s),bs)!=hipSuccess ||
           hipMalloc(reinterpret_cast<void**>(&gdp_conv),bc)!=hipSuccess ||
           hipMalloc(reinterpret_cast<void**>(&oculto_ultimo),bo)!=hipSuccess) {
            liberar();
            throw std::runtime_error("mistral5: failed to allocate per-slot prefix snapshot buffers");
        }
        alocado=true;
    }

    /** Invalida logicamente o prefixo guardado (sem liberar os buffers GPU pré-alocados). */
    void invalidar() noexcept {
        posicao_guarda=0u;
        fnv_guarda=0ull;
        historico_tokens.clear();
        imagens_guarda.clear();
    }

    /** Libera os buffers GPU do snapshot sem lançar. */
    void liberar() noexcept {
        if(oculto_ultimo) { (void)hipFree(oculto_ultimo); oculto_ultimo=nullptr; }
        if(gdp_conv) { (void)hipFree(gdp_conv); gdp_conv=nullptr; }
        if(gdp_s) { (void)hipFree(gdp_s); gdp_s=nullptr; }
        alocado=false;
        invalidar();
    }
};

/**
 * FNV-1a de 64 bits sobre bytes, continuando de `anterior` (idêntico a `prefixo_kv._fnv1a64_bytes`).
 *
 * @param dados ponteiro para os bytes
 * @param n quantidade de bytes
 * @param anterior estado inicial do FNV-1a (padrão offset basis `0xCBF29CE484222325`)
 * @return uint64_t hash atualizado
 */
uint64_t fnv1a64_bytes_m5(const uint8_t* dados,size_t n,uint64_t anterior=0xCBF29CE484222325ull) noexcept {
    uint64_t h=anterior;
    for(size_t i=0u;i<n;++i) {
        h^=uint64_t(dados[i]);
        h*=0x100000001B3ull;
    }
    return h;
}

/**
 * Calcula `fnv1a64_prefixo` de `[0, G)` conforme `napkin/server/motor/prefixo_kv.py:165-202` e `visao.chave_identidade`.
 *
 * @param ids IDs de `[0, G)` em ordem (int32 little-endian)
 * @param g quantidade de tokens `G`
 * @param todas_imagens todas as imagens declaradas na requisição (para `deslocamento_requisicao = sum(h*w - max(h,w))`)
 * @param imagens_antes_g imagens com `inicio < G`, em ordem crescente de `inicio`
 * @return uint64_t hash de 64 bits idêntico ao lado Python
 */
uint64_t fnv1a64_prefixo_m5(const int32_t* ids,uint32_t g,const std::vector<ImagemVagaM5>& todas_imagens,
                            const std::vector<ImagemGuardadaM5>& imagens_antes_g) noexcept {
    uint64_t h=fnv1a64_bytes_m5(reinterpret_cast<const uint8_t*>(ids),size_t(g)*sizeof(int32_t));
    if(todas_imagens.empty()) return h;
    const uint8_t sep[4]={0xFFu,0xFFu,0xFFu,0xFFu};
    h=fnv1a64_bytes_m5(sep,sizeof(sep),h);
    int64_t deslocamento_req=0ll;
    for(const auto& im:todas_imagens) {
        deslocamento_req+=int64_t(im.h_m)*int64_t(im.w_m)-int64_t(std::max(im.h_m,im.w_m));
    }
    h=fnv1a64_bytes_m5(reinterpret_cast<const uint8_t*>(&deslocamento_req),sizeof(deslocamento_req),h);
    for(const auto& im:imagens_antes_g) {
        struct __attribute__((packed)) RegistroImg {
            uint32_t inicio;
            uint32_t t;
            uint32_t h;
            uint32_t w;
            uint64_t hash;
        };
        static_assert(sizeof(RegistroImg)==24u,"RegistroImg must match <IIIIQ");
        const RegistroImg reg{im.inicio,1u,im.h_m,im.w_m,im.hash};
        h=fnv1a64_bytes_m5(reinterpret_cast<const uint8_t*>(&reg),sizeof(reg),h);
    }
    return h;
}

/**
 * Regra de fronteiras de salvamento idêntica a `prefixo_kv.deve_guardar_fronteira_prefixo` (`MAX_GUARDAS = 4`).
 *
 * @param pos posição acumulada na vaga após o bloco atual
 * @param base base reaproveitada na admissão (múltiplo de 2048)
 * @param guarda guarda final `G = (total / 2048) * 2048`
 * @return bool verdadeiro se o snapshot de prefixo deve ser gravado nesta posição
 */
bool deve_guardar_fronteira_prefixo_m5(uint32_t pos,uint32_t base,uint32_t guarda) noexcept {
    constexpr uint32_t SUB=2048u;
    constexpr uint32_t MAX_GUARDAS=4u;
    if(pos<=base || pos>guarda || (pos%SUB)!=0u) return false;
    if(pos==guarda) return true;
    const uint32_t blocos_2k=(guarda-base)/SUB;
    const uint32_t passo_blocos=std::max<uint32_t>(1u,(blocos_2k+MAX_GUARDAS-1u)/MAX_GUARDAS);
    const uint32_t passo_tokens=passo_blocos*SUB;
    return ((pos-base)%passo_tokens)==0u;
}

/**
 * Última fronteira de salvamento dentro de um bloco (idêntica a `prefixo_kv.ultima_fronteira_prefixo`).
 *
 * @param ini posição da vaga antes do bloco
 * @param fim posição da vaga depois do bloco
 * @param base base reaproveitada na admissão (múltiplo de 2048)
 * @param guarda guarda final `G`
 * @return uint32_t maior posição em `(ini, fim]` a guardar, ou `0`
 */
uint32_t ultima_fronteira_prefixo_m5(uint32_t ini,uint32_t fim,uint32_t base,uint32_t guarda) noexcept {
    for(uint32_t pos=(std::min(fim,guarda)/2048u)*2048u;pos>ini;pos-=2048u) {
        if(deve_guardar_fronteira_prefixo_m5(pos,base,guarda)) return pos;
    }
    return 0u;
}

/**
 * Registra no host o prefixo `[0, pos)` cujo estado recorrente já está em `prefixo`.
 *
 * @param vaga vaga cujo prefill passou por `pos`
 * @param prefixo prefixo da vaga
 * @param pos posição da fronteira (`> 0`, múltiplo de 2048)
 * @param imagens lista de imagens registradas na sessão
 * @return void
 */
void registrar_prefixo_vaga_mistral5(const EstadoVagaMistral5HIP& vaga,PrefixoSalvoMistral5HIP& prefixo,
                                     uint32_t pos,const std::vector<ImagemVagaM5>& imagens) {
    prefixo.imagens_guarda.clear();
    for(const auto& im:imagens) {
        if(im.inicio<pos) prefixo.imagens_guarda.push_back({im.inicio,im.h_m,im.w_m,im.hash});
    }
    prefixo.historico_tokens.assign(vaga.historico_tokens.begin(),vaga.historico_tokens.begin()+ptrdiff_t(pos));
    prefixo.posicao_guarda=pos;
    prefixo.fnv_guarda=fnv1a64_prefixo_m5(prefixo.historico_tokens.data(),pos,imagens,prefixo.imagens_guarda);
}

/**
 * Salva o snapshot recorrente da vaga (`30,19 MiB`) em `prefixo` na fronteira `pos` via D2D assíncrono + sync.
 *
 * @param vaga vaga cujo prefill acabou de atingir `pos`
 * @param prefixo destino pré-alocado da vaga
 * @param pos posição da fronteira (`> 0`, múltiplo de 2048)
 * @param tem_imagens_req se a requisição inteira declara ao menos uma imagem
 * @param imagens lista de imagens registradas na sessão
 * @return void
 * @throws std::runtime_error falha HIP (marca `vaga.contaminada = true` e invalida `prefixo`)
 */
void salvar_prefixo_vaga_mistral5(EstadoVagaMistral5HIP& vaga,PrefixoSalvoMistral5HIP& prefixo,
                                  uint32_t pos,const std::vector<ImagemVagaM5>& imagens) {
    if(!prefixo.alocado || pos==0u || vaga.historico_tokens.size()<pos || !vaga.ultimo_oculto_pronto) {
        throw std::runtime_error("mistral5: invalid state while saving per-slot prefix snapshot");
    }
    const size_t bs=size_t(EstadoVagaMistral5HIP::FLOATS_S_TOTAL)*sizeof(float);
    const size_t bc=size_t(EstadoVagaMistral5HIP::FLOATS_CONV_TOTAL)*sizeof(float);
    const size_t bo=size_t(dimensoes_mistral5::OCULTO)*sizeof(uint16_t);
    if(hipMemcpyAsync(prefixo.gdp_s,vaga.gdp_estado_s_bloco,bs,hipMemcpyDeviceToDevice,vaga.stream_exec)!=hipSuccess ||
       hipMemcpyAsync(prefixo.gdp_conv,vaga.gdp_conv_bloco,bc,hipMemcpyDeviceToDevice,vaga.stream_exec)!=hipSuccess ||
       hipMemcpyAsync(prefixo.oculto_ultimo,vaga.buf_oculto_ultimo,bo,hipMemcpyDeviceToDevice,vaga.stream_exec)!=hipSuccess ||
       hipStreamSynchronize(vaga.stream_exec)!=hipSuccess) {
        vaga.contaminada=true;
        prefixo.invalidar();
        throw std::runtime_error("mistral5: D2D save of per-slot prefix snapshot failed");
    }
    registrar_prefixo_vaga_mistral5(vaga,prefixo,pos,imagens);
}

/**
 * Restaura a vaga para a fronteira `G = prefixo.posicao_guarda` via D2D (`30,19 MiB`) preservando KV DSA `[0..G-1]`
 * e KV MTP `[0..G-2]`, repondo `buf_oculto_ultimo`, `historico_tokens` e contadores adaptativos.
 *
 * @param vaga vaga a restaurar
 * @param prefixo snapshot válido guardado anteriormente na mesma vaga
 * @return void
 * @throws std::runtime_error vaga contaminada ou falha HIP
 */
void restaurar_vaga_do_prefixo_mistral5(EstadoVagaMistral5HIP& vaga,const PrefixoSalvoMistral5HIP& prefixo) {
    if(vaga.contaminada) {
        throw std::runtime_error("mistral5: slot contaminated by an earlier HIP failure");
    }
    if(!prefixo.alocado || prefixo.posicao_guarda==0u || prefixo.historico_tokens.size()!=prefixo.posicao_guarda) {
        throw std::runtime_error("mistral5: cannot restore from empty per-slot prefix snapshot");
    }
    const size_t bs=size_t(EstadoVagaMistral5HIP::FLOATS_S_TOTAL)*sizeof(float);
    const size_t bc=size_t(EstadoVagaMistral5HIP::FLOATS_CONV_TOTAL)*sizeof(float);
    const size_t bo=size_t(dimensoes_mistral5::OCULTO)*sizeof(uint16_t);
    if(hipMemcpyAsync(vaga.gdp_estado_s_bloco,prefixo.gdp_s,bs,hipMemcpyDeviceToDevice,vaga.stream_exec)!=hipSuccess ||
       hipMemcpyAsync(vaga.gdp_conv_bloco,prefixo.gdp_conv,bc,hipMemcpyDeviceToDevice,vaga.stream_exec)!=hipSuccess ||
       hipMemcpyAsync(vaga.buf_oculto_ultimo,prefixo.oculto_ultimo,bo,hipMemcpyDeviceToDevice,vaga.stream_exec)!=hipSuccess ||
       hipStreamSynchronize(vaga.stream_exec)!=hipSuccess) {
        vaga.contaminada=true;
        throw std::runtime_error("mistral5: D2D restore of per-slot prefix snapshot failed");
    }
    const uint32_t g=prefixo.posicao_guarda;
    vaga.posicao_atual=g;
    vaga.pode_adiantar=false;
    vaga.mtp_kv_posicao=g-1u;
    vaga.ultimo_oculto_pronto=true;
    vaga.mtp_ema_aceitos=2.5f;
    vaga.mtp_pular_restantes=0u;
    vaga.mtp_pausa_atual=4u;
    vaga.mtp_rodadas_baixas=0u;
    vaga.escolha_mtp={};
    vaga.historico_tokens=prefixo.historico_tokens;
    vaga.lookup_falhas_seguidas=0u;
    vaga.lookup_pular_restantes=0u;
    vaga.amostragem={};
}

/** Estado de sessão de protocolo LOTE-MUX v1 associado a cada vaga `EstadoVagaMistral5HIP`. */
struct SessaoVagaMistral5 {
    EstadoVagaMistral5HIP vaga;
    PrefixoSalvoMistral5HIP prefixo;
    uint32_t total_prompt=0u;
    uint32_t recebidos=0u;
    uint32_t base_reaproveitada=0u;
    uint32_t guarda_alvo=0u;
    uint32_t max_saida=0u;
    int32_t ultimo_token=-1;
    bool ativa=false;
    bool assinatura_imagens_conferida=false;
    bool viu_imagem_pixels=false;
    std::vector<ImagemVagaM5> imagens;
    uint32_t linhas_visao_usadas=0u;
    uint32_t linhas_visao_declaradas=0u;
};

/**
 * Converte string hexadecimal sem prefixo em `uint64_t` (recusa vazia, caracteres inválidos ou overflow).
 *
 * @param s texto hexadecimal
 * @param out valor decodificado
 * @return bool verdadeiro se válido
 */
bool analisar_hex64_estrito(const std::string& s,uint64_t& out) {
    if(s.empty() || s.size()>16u) return false;
    uint64_t acc=0ull;
    for(const char c:s) {
        uint64_t d=0ull;
        if(c>='0' && c<='9') d=uint64_t(c-'0');
        else if(c>='a' && c<='f') d=10ull+uint64_t(c-'a');
        else if(c>='A' && c<='F') d=10ull+uint64_t(c-'A');
        else return false;
        acc=(acc<<4)|d;
    }
    out=acc;
    return true;
}

/**
 * Valida e calcula o vetor `visao_idx` (`-1` para texto/separadores ou índice em `buf_visao_emb` para `[IMG]`) de um bloco.
 *
 * @param s sessão da vaga
 * @param pos_base posição inicial no prompt
 * @param ids tokens do bloco
 * @param n_tokens quantidade de tokens do bloco
 * @param out_idx vetor preenchido quando há sobreposição com alguma imagem
 * @param motivo_erro mensagem descritiva se algum token violar o contrato visual
 * @return int `1` se há embeddings visuais válidos, `0` se texto puro válido, `-1` se inválido (`motivo_erro` preenchido)
 * @llmdoc Exige `ID_IMG = 10` em cada coluna `[0..w_m-1]`, `ID_IMG_QUEBRA = 12` nas linhas intermediárias e
 *   `ID_IMG_FIM = 13` na última linha de cada imagem registrada, além de recusar qualquer token `10` fora de imagem.
 */
int mapear_visao_bloco_m5(const SessaoVagaMistral5& s,uint32_t pos_base,const int32_t* ids,uint32_t n_tokens,
                          std::vector<int32_t>& out_idx,std::string& motivo_erro) {
    out_idx.assign(n_tokens,-1);
    bool achou=false;
    for(uint32_t i=0u;i<n_tokens;++i) {
        const uint32_t pos=pos_base+i;
        bool dentro_img=false;
        for(const auto& img:s.imagens) {
            const uint32_t fim=img.inicio+img.span_prompt();
            if(pos>=img.inicio && pos<fim) {
                dentro_img=true;
                const uint32_t rel=pos-img.inicio;
                const uint32_t lin=rel/(img.w_m+1u);
                const uint32_t col=rel%(img.w_m+1u);
                if(col<img.w_m) {
                    if(ids[i]!=10) {
                        motivo_erro="expected [IMG] token (10) at image slot "+std::to_string(pos)+
                                    ", got "+std::to_string(ids[i]);
                        return -1;
                    }
                    out_idx[i]=int32_t(img.off_emb+lin*img.w_m+col);
                    achou=true;
                } else {
                    const int32_t sep_esp=(lin+1u<img.h_m) ? 12 : 13;
                    if(ids[i]!=sep_esp) {
                        motivo_erro="expected image separator token ("+std::to_string(sep_esp)+") at slot "+
                                    std::to_string(pos)+", got "+std::to_string(ids[i]);
                        return -1;
                    }
                }
                break;
            }
        }
        if(!dentro_img && ids[i]==10) {
            motivo_erro="unexpected [IMG] token (10) outside any registered image at slot "+std::to_string(pos);
            return -1;
        }
    }
    return achou ? 1 : 0;
}

/**
 * Executa o laço de atendimento LOTE-MUX v1 (`serve_lote`) do Mistral 5 Nano sobre `ExecutorMistral5HIP`.
 *
 * @param argc contagem de argumentos
 * @param argv argumentos recebidos pelo residente ou lançador
 * @param residentes bancos de peso entregues pelo residente (`quantidade_bancos == 1` com `TabelaPesosMistral5ABI`,
 *        ou `0` para carga autônoma via `pesos=`)
 * @return int 0 ok, 2 erro
 * @llmdoc Fala exatamente o contrato LOTE-MUX v1 de `napkin/server/motor/protocolo_lote.py`:
 *   prontidão `serve MTP pronto k=3 ... lote=<N>` no stderr, `entrar <s> <total> <maximo>` -> `entrou <s>`,
 *   `bloco <s> <posicao> <ids...>` -> `argmax <s> <id|omitido>`, `passo <s> <id> <posicao>` -> `argmax <s> <id>`,
 *   `mtp_lote <s> <ancora> <posicao> <limite> ...` -> `aceitos_lote <s> <n> <ids...>`, `fim <s>` -> `fim <s>`.
 *   Erros de validação de protocolo antes da GPU (`entrar`, `imagem`, sintaxe/bounds/tokens visuais de `bloco`/`passo`,
 *   `mtp_lote` malformado, `fim`) devolvem `recusado_seq <s> <motivo>` / `recusado <motivo>` preservando todas as
 *   vagas intactas; falhas de execução na GPU (logits não-finitos, erro HIP ou reset D2D falho) encerram a troca
 *   fail-loud (`rc=2`) conforme o contrato de `protocolo_lote.py:34-37,640-642` e `condutor_lote.py:949`, impedindo
 *   dessincronização em `mtp_lote` multi-vaga e vagas permanentemente envenenadas.
 */
int executar_motor_mistral5(int argc,char** argv,const InterfaceMotor& residentes) {
    try {
        std::FILE* protocolo=separar_protocolo_m5();
#if !defined(_WIN32)
        struct FecharProtM5 {
            std::FILE* f;
            ~FecharProtM5() { if(f) { std::fflush(f); std::fclose(f); } }
        } guarda_prot{protocolo};
#endif
        const OpcoesMistral5 o=ler_opcoes_mistral5(argc,argv);
        if(hipSetDevice(0)!=hipSuccess) throw std::runtime_error("mistral5: hipSetDevice(0) failed");

        PesosMistral5GPU pesos_proprios;
        PesosMistral5GPU pesos_view;
        const PesosMistral5GPU* pesos_ativos=nullptr;
        if(residentes.quantidade_bancos==1u && residentes.bancos!=nullptr) {
            if(residentes.bancos[0].bytes!=uint64_t(sizeof(TabelaPesosMistral5ABI)) ||
               residentes.bancos[0].endereco==0ull) {
                throw std::runtime_error("mistral5: BancoResidente[0] incompatible with TabelaPesosMistral5ABI");
            }
            const auto* abi=reinterpret_cast<const TabelaPesosMistral5ABI*>(residentes.bancos[0].endereco);
            pesos_view=importar_abi_mistral5(*abi);
            if(o.gdn_mxfp4_explicito) {
                const ModoCargaMistral5 esperado=(o.gdn_mxfp4!=0u) ? ModoCargaMistral5::FastMXFP4 : ModoCargaMistral5::NormalINT8;
                if(pesos_view.modo!=esperado) {
                    throw std::runtime_error("mistral5: argv gdn_mxfp4 differs from the mode loaded in the resident");
                }
            }
            if(o.delta_e8m0_explicito && pesos_view.delta_e8m0!=o.delta_e8m0) {
                throw std::runtime_error("mistral5: argv mxfp4_delta_e8m0 differs from the resident");
            }
            pesos_ativos=&pesos_view;
        } else if(residentes.quantidade_bancos==0u) {
            if(o.pesos.empty()) throw std::runtime_error("mistral5: pesos= required without a resident");
            const ModoCargaMistral5 modo_m5=(o.gdn_mxfp4!=0u)
                ? ModoCargaMistral5::FastMXFP4
                : ModoCargaMistral5::NormalINT8;
            pesos_proprios=carregar_pesos_mistral5_gpu(o.pesos,modo_m5,o.delta_e8m0);
            pesos_ativos=&pesos_proprios;
        } else {
            throw std::runtime_error("mistral5: quantidade_bancos inesperada: "+
                                     std::to_string(residentes.quantidade_bancos));
        }

        ExecutorMistral5HIP executor(*pesos_ativos,o.usar_mtp,o.perfil,o.usar_triagem,
                                     o.mtp_profundidade,o.mtp_adaptativo,o.dedup_moe_m4,o.mtp_hibrido,o.usar_lookup);
        std::unique_ptr<ExecutorTorrePixtralHIP> torre_pixtral;
        if(o.imagem_linhas_max>0u) {
            torre_pixtral=std::make_unique<ExecutorTorrePixtralHIP>(o.torre_visao,o.imagem_linhas_max);
            std::fprintf(stderr,"VISAO_PIXTRAL torre_carregada linhas_max=%u shard=%s\n",
                         o.imagem_linhas_max,o.torre_visao.c_str());
            std::fflush(stderr);
        }
        BlocoZerosGDPMistral5 zeros_gdp;
        zeros_gdp.inicializar();
        std::vector<SessaoVagaMistral5> sessoes(o.vagas);
        for(auto& s:sessoes) {
            s.vaga.inicializar(o.contexto,16u,o.imagem_linhas_max);
            if(o.prefixo_por_vaga) s.prefixo.inicializar();
        }
        executor.reservar_arena(o.contexto);

#if !defined(__HIP_DEVICE_COMPILE__)
        try {
            const auto mem_pronta=medir_memoria_processo(luid_do_dispositivo());
            std::fprintf(stderr,"%s\n",memoria_linha("troca_pronta",mem_pronta).c_str());
        } catch(const std::exception& e) {
            std::fprintf(stderr,"MEMORIA_TROCA_AVISO erro=%s\n",e.what());
        }
#endif

        // Linha de prontidão compatível com protocolo_lote.MARCA_PRONTO_LOTE ("serve MTP pronto k=3 ... lote=<N> [prefixo=vaga]")
        if(o.prefixo_por_vaga) {
            std::fprintf(stderr,"serve MTP pronto k=3 modelo=mistral-5-nano contexto=%u kv_cache=%s delta_e8m0=%d lote=%u prefixo=vaga\n",
                         o.contexto,o.kv_cache.c_str(),int(pesos_ativos->delta_e8m0),o.vagas);
        } else {
            std::fprintf(stderr,"serve MTP pronto k=3 modelo=mistral-5-nano contexto=%u kv_cache=%s delta_e8m0=%d lote=%u\n",
                         o.contexto,o.kv_cache.c_str(),int(pesos_ativos->delta_e8m0),o.vagas);
        }
        std::fflush(stderr);

        auto responder_recusado=[&](const std::string& motivo) {
            std::fprintf(stderr,"recusa_protocolo estado=sem_mudanca motivo=%s\n",motivo.c_str());
            std::fflush(stderr);
            std::fprintf(protocolo,"recusado %s\n",motivo.c_str());
            std::fflush(protocolo);
        };
        auto responder_recusado_seq=[&](uint32_t slot,const std::string& motivo) {
            std::fprintf(stderr,"recusa_protocolo estado=sem_mudanca seq=%u motivo=%s\n",slot,motivo.c_str());
            std::fflush(stderr);
            std::fprintf(protocolo,"recusado_seq %u %s\n",slot,motivo.c_str());
            std::fflush(protocolo);
        };

        std::string linha;
        while(std::getline(std::cin,linha)) {
            if(!linha.empty() && linha.back()=='\r') linha.pop_back();
            if(linha.empty()) continue;
            std::istringstream iss(linha);
            std::string cmd;
            if(!(iss>>cmd)) continue;

            // Os demais comandos podem usar a GPU em outra vaga: antes, o passo adiantado termina. Ele só é desfeito quando a
            // vaga dele muda de requisição.
            if(cmd!="mtp_lote") for(auto& s:sessoes) executor.esperar_passo_adiantado(s.vaga);

            if(cmd=="entrar") {
                std::string s_slot,s_total,s_max,extra;
                if(!(iss>>s_slot>>s_total>>s_max)) { responder_recusado("malformed entrar"); continue; }
                uint64_t slot=0ull,total=0ull,maximo=0ull;
                if(!analisar_u64_estrito(s_slot,slot) || slot>=o.vagas) {
                    responder_recusado("invalid slot in entrar"); continue;
                }
                megakernel::amostragem::ConfigAmostragemReq cfg_am{};
                uint32_t masc_am=0u;
                bool extra_invalido=false;
                std::string erro_am;
                std::vector<std::string> extras_reap;
                while(iss>>extra) {
                    std::string err_campo;
                    if(megakernel::amostragem::analisar_campo_amostragem(extra,cfg_am,masc_am,err_campo)) continue;
                    if(!err_campo.empty()) {
                        erro_am=err_campo;
                        extra_invalido=true;
                        break;
                    }
                    extras_reap.push_back(extra);
                }
                uint64_t base_reap=0ull,fnv_reap=0ull;
                if(!extra_invalido && !extras_reap.empty()) {
                    if(!o.prefixo_por_vaga) {
                        erro_am="prefix reuse unavailable in this exchange (no lote_prefixo_reaproveitado=vaga)";
                        extra_invalido=true;
                    } else if(extras_reap.size()!=2u ||
                              extras_reap[0].rfind("reaproveitar=",0)!=0 ||
                              extras_reap[1].rfind("fnv=",0)!=0) {
                        erro_am="entrar requires <total> <maximo> [reaproveitar=<G> fnv=<hex>]";
                        extra_invalido=true;
                    } else {
                        const std::string s_base=extras_reap[0].substr(13);
                        const std::string s_fnv=extras_reap[1].substr(4);
                        if(!analisar_u64_estrito(s_base,base_reap) || base_reap==0ull || (base_reap%2048ull)!=0ull) {
                            erro_am="reaproveitar requires a multiple of 2048 greater than zero";
                            extra_invalido=true;
                        } else if(s_fnv.size()!=16u || !analisar_hex64_estrito(s_fnv,fnv_reap)) {
                            erro_am="fnv requires 16 lowercase hexadecimal digits";
                            extra_invalido=true;
                        }
                    }
                }
                if(extra_invalido || !analisar_u64_estrito(s_total,total) || !analisar_u64_estrito(s_max,maximo) ||
                   total<1ull || maximo<1ull || total>uint64_t(o.contexto) || maximo>uint64_t(o.contexto) ||
                   total+maximo>uint64_t(o.contexto)) {
                    responder_recusado_seq(uint32_t(slot),erro_am.empty() ? "invalid parameters in entrar" : erro_am);
                    continue;
                }
                auto& s=sessoes[size_t(slot)];
                if(s.ativa) { responder_recusado_seq(uint32_t(slot),"slot occupied"); continue; }
                executor.descartar_passo_adiantado(s.vaga);
                if(base_reap>0ull) {
                    if(base_reap>=total) {
                        responder_recusado_seq(uint32_t(slot),"reaproveitar outside 1 to total-1");
                        continue;
                    }
                    if(base_reap!=uint64_t(s.prefixo.posicao_guarda)) {
                        responder_recusado_seq(uint32_t(slot),
                                               "reaproveitar="+std::to_string(base_reap)+" outside the saved prefix ("+
                                               std::to_string(s.prefixo.posicao_guarda)+")");
                        continue;
                    }
                    if(fnv_reap!=s.prefixo.fnv_guarda) {
                        responder_recusado_seq(uint32_t(slot),"prefix ids fnv differs from the saved prefix");
                        continue;
                    }
                    restaurar_vaga_do_prefixo_mistral5(s.vaga,s.prefixo);
                } else {
                    if(o.prefixo_por_vaga) s.prefixo.invalidar();
                    resetar_vaga_mistral5_inplace(s.vaga,zeros_gdp);
                }
                s.vaga.amostragem=cfg_am;
                s.imagens.clear();
                s.linhas_visao_usadas=0u;
                s.linhas_visao_declaradas=0u;
                s.viu_imagem_pixels=false;
                s.assinatura_imagens_conferida=false;
                s.total_prompt=uint32_t(total);
                s.base_reaproveitada=uint32_t(base_reap);
                s.recebidos=uint32_t(base_reap);
                s.guarda_alvo=o.prefixo_por_vaga ? ((uint32_t(total)/2048u)*2048u) : 0u;
                s.max_saida=uint32_t(maximo);
                s.ultimo_token=-1;
                s.ativa=true;
                std::fprintf(protocolo,"entrou %u\n",uint32_t(slot));
                std::fflush(protocolo);
            } else if(cmd=="imagem") {
                std::string s_slot,s_ini,s_t,s_h,s_w,s_hash,s_fonte;
                if(!(iss>>s_slot>>s_ini>>s_t>>s_h>>s_w>>s_hash>>s_fonte)) {
                    responder_recusado("malformed imagem"); continue;
                }
                uint64_t slot=0ull,ini=0ull,gt=0ull,gh=0ull,gw=0ull,hash_u64=0ull;
                if(!analisar_u64_estrito(s_slot,slot) || slot>=o.vagas) {
                    responder_recusado("invalid slot in imagem"); continue;
                }
                auto& s=sessoes[size_t(slot)];
                if(!s.ativa) { responder_recusado_seq(uint32_t(slot),"free slot"); continue; }
                auto recusar_img=[&](const std::string& motivo) {
                    s.ativa=false;
                    s.imagens.clear();
                    s.linhas_visao_usadas=0u;
                    s.linhas_visao_declaradas=0u;
                    s.viu_imagem_pixels=false;
                    s.assinatura_imagens_conferida=false;
                    responder_recusado_seq(uint32_t(slot),motivo);
                };
                if(s.recebidos>s.base_reaproveitada) {
                    recusar_img("imagem after prompt tokens"); continue;
                }
                if(!torre_pixtral) {
                    recusar_img("vision tower not loaded"); continue;
                }
                if(!analisar_u64_estrito(s_ini,ini) || !analisar_u64_estrito(s_t,gt) ||
                   !analisar_u64_estrito(s_h,gh) || !analisar_u64_estrito(s_w,gw) ||
                   !analisar_hex64_estrito(s_hash,hash_u64) ||  // CRC-32 dos pixels nos 32 bits baixos
                   gt!=1ull || gh==0ull || gw==0ull ||
                   ini>=uint64_t(s.total_prompt) || gh>uint64_t(o.imagem_linhas_max) ||
                   gw>uint64_t(o.imagem_linhas_max)) {
                    recusar_img("invalid geometry or hash in imagem"); continue;
                }
                const uint64_t linhas64=gh*gw;
                const uint64_t span64=gh*(gw+1ull);
                if(linhas64==0ull || linhas64>uint64_t(o.imagem_linhas_max) ||
                   uint64_t(s.linhas_visao_declaradas)+linhas64>uint64_t(o.imagem_linhas_max) ||
                   span64>uint64_t(s.total_prompt)-ini) {
                    recusar_img("above imagem_linhas_max or prompt length"); continue;
                }
                if(!s.imagens.empty() && ini<uint64_t(s.imagens.back().inicio)+uint64_t(s.imagens.back().span_prompt())) {
                    recusar_img("overlapping or out-of-order images"); continue;
                }
                if(s_fonte=="prefixo") {
                    std::string sobra;
                    if(iss>>sobra) {
                        recusar_img("imagem prefixo without fields after the source"); continue;
                    }
                    if(s.viu_imagem_pixels) {
                        recusar_img("imagem prefixo after an image with vectors in the same request"); continue;
                    }
                    if(s.base_reaproveitada==0u || ini+span64>uint64_t(s.base_reaproveitada)) {
                        recusar_img("imagem prefixo outside the reused base ("+std::to_string(s.base_reaproveitada)+")");
                        continue;
                    }
                    s.imagens.push_back({uint32_t(ini),uint32_t(gh),uint32_t(gw),0u,hash_u64,true});
                    s.linhas_visao_declaradas+=uint32_t(linhas64);
                    std::fprintf(protocolo,"imagem %u %u\n",uint32_t(slot),s.linhas_visao_declaradas);
                    std::fflush(protocolo);
                    continue;
                }
                if(s_fonte!="pixels") {
                    recusar_img("mistral5 supports only pixels or prefixo source in imagem"); continue;
                }
                std::string s_sec,s_off,s_bytes,extra;
                uint64_t off_b=0ull,tam_b=0ull;
                if(!(iss>>s_sec>>s_off>>s_bytes) || (iss>>extra) ||
                   !analisar_u64_estrito(s_off,off_b) || !analisar_u64_estrito(s_bytes,tam_b)) {
                    recusar_img("malformed pixels source in imagem"); continue;
                }
                const uint64_t esp_bytes=linhas64*uint64_t(dimensoes_pixtral::PATCHES_POR_TOKEN)*
                                         uint64_t(dimensoes_pixtral::ENTRADA_PATCH)*2ull;
                if(tam_b!=esp_bytes) {
                    recusar_img("pixel byte count mismatch for Pixtral"); continue;
                }
                std::vector<uint16_t> pixels;
                try {
                    pixels=ler_secao_pixels(s_sec,off_b,tam_b);
                } catch(const std::exception& e) {
                    recusar_img(std::string("pixel section read failed: ")+e.what()); continue;
                }
                const uint32_t crc_calc=crc32_bytes_pixtral(pixels.data(),pixels.size()*sizeof(uint16_t));
                if(crc_calc!=uint32_t(hash_u64)) {
                    recusar_img("CRC-32 mismatch in image pixels"); continue;
                }
                const uint32_t off_emb=s.linhas_visao_usadas;
                uint16_t* dst_emb=s.vaga.buf_visao_emb+uint64_t(off_emb)*uint64_t(dimensoes_mistral5::OCULTO);
                torre_pixtral->executar_imagem(pixels,uint32_t(gh),uint32_t(gw),dst_emb,s.vaga.stream_exec);
                s.imagens.push_back({uint32_t(ini),uint32_t(gh),uint32_t(gw),off_emb,hash_u64,false});
                s.linhas_visao_usadas+=uint32_t(linhas64);
                s.linhas_visao_declaradas+=uint32_t(linhas64);
                s.viu_imagem_pixels=true;
                std::fprintf(protocolo,"imagem %u %u\n",uint32_t(slot),s.linhas_visao_declaradas);
                std::fflush(protocolo);
            } else if(cmd=="bloco") {
                std::string s_slot,s_pos;
                if(!(iss>>s_slot>>s_pos)) { responder_recusado("malformed bloco"); continue; }
                uint64_t slot=0ull,pos=0ull;
                if(!analisar_u64_estrito(s_slot,slot) || slot>=o.vagas) {
                    responder_recusado("invalid slot in bloco"); continue;
                }
                auto& s=sessoes[size_t(slot)];
                if(!s.ativa) { responder_recusado_seq(uint32_t(slot),"free slot"); continue; }
                auto recusar_bloco=[&](const std::string& motivo) {
                    const bool antes_gpu=(s.recebidos==s.base_reaproveitada);
                    if(o.prefixo_por_vaga && !antes_gpu) s.prefixo.invalidar();
                    s.ativa=false;
                    s.imagens.clear();
                    s.linhas_visao_usadas=0u;
                    s.linhas_visao_declaradas=0u;
                    s.viu_imagem_pixels=false;
                    s.assinatura_imagens_conferida=false;
                    responder_recusado_seq(uint32_t(slot),motivo);
                };
                if(!analisar_u64_estrito(s_pos,pos) || pos!=uint64_t(s.recebidos)) {
                    recusar_bloco("invalid position in bloco"); continue;
                }
                if(!s.assinatura_imagens_conferida) {
                    if(s.base_reaproveitada>0u) {
                        std::vector<ImagemGuardadaM5> antes_base;
                        for(const auto& im:s.imagens) {
                            if(im.inicio<s.base_reaproveitada) antes_base.push_back({im.inicio,im.h_m,im.w_m,im.hash});
                        }
                        if(antes_base!=s.prefixo.imagens_guarda) {
                            recusar_bloco("reused prefix images differ from saved prefix"); continue;
                        }
                    }
                    s.assinatura_imagens_conferida=true;
                }
                const uint32_t restante=s.total_prompt-s.recebidos;
                std::vector<int32_t> ids;
                std::string tok_s;
                bool erro_tok=false;
                while(iss>>tok_s) {
                    if(ids.size()>=restante) { erro_tok=true; break; }
                    int64_t tid=0;
                    if(!analisar_i64_estrito(tok_s,tid) || tid<0 || tid>=dimensoes_mistral5::VOCABULARIO) {
                        erro_tok=true; break;
                    }
                    ids.push_back(int32_t(tid));
                }
                if(erro_tok || ids.empty()) {
                    recusar_bloco("invalid or excess tokens in bloco"); continue;
                }
                std::vector<int32_t> vis_idx_total;
                std::string motivo_vis;
                const int map_rc=mapear_visao_bloco_m5(s,s.recebidos,ids.data(),uint32_t(ids.size()),vis_idx_total,motivo_vis);
                if(map_rc<0) {
                    recusar_bloco(motivo_vis); continue;
                }
                for(size_t off=0u;off<ids.size();) {
                    const size_t rem=ids.size()-off;
                    size_t lim_chunk=rem;
                    const bool usar_wmma=(o.usar_prefill_wmma && rem>=16u);
                    // O bloco grande guarda o prefixo no meio; o passo pequeno só no fim, então é cortado na guarda.
                    if(!usar_wmma && o.prefixo_por_vaga && s.recebidos<s.guarda_alvo) {
                        lim_chunk=std::min<size_t>(lim_chunk,size_t(s.guarda_alvo-s.recebidos));
                    }
                    const uint32_t chunk=usar_wmma
                        ? uint32_t(std::min<size_t>(ArenaPrefillMistral5HIP::M_MAX,lim_chunk))
                        : uint32_t(std::min<size_t>(16u,lim_chunk));
                    const bool eh_ultimo=(s.recebidos+chunk==s.total_prompt);
                    bool tem_v=false;
                    if(map_rc>0) {
                        for(uint32_t k=0u;k<chunk;++k) if(vis_idx_total[off+k]>=0) { tem_v=true; break; }
                    }
                    uint32_t fronteira=0u;
                    if(usar_wmma) {
                        GuardaPrefixoBloco guarda_bloco;
                        if(o.prefixo_por_vaga) {
                            fronteira=ultima_fronteira_prefixo_m5(s.recebidos,s.recebidos+chunk,s.base_reaproveitada,s.guarda_alvo);
                        }
                        if(fronteira>0u) {
                            s.prefixo.invalidar();
                            guarda_bloco={fronteira-s.recebidos,s.prefixo.gdp_s,s.prefixo.gdp_conv,s.prefixo.oculto_ultimo};
                        }
                        s.ultimo_token=executor.executar_prefill_bloco(
                            s.vaga,ids.data()+off,chunk,eh_ultimo,nullptr,
                            tem_v ? (vis_idx_total.data()+off) : nullptr,guarda_bloco);
                    } else {
                        s.ultimo_token=executor.executar_passo_alvo(
                            s.vaga,ids.data()+off,chunk,nullptr,
                            tem_v ? (vis_idx_total.data()+off) : nullptr);
                    }
                    s.recebidos+=chunk;
                    off+=chunk;
                    if(fronteira>0u) {
                        registrar_prefixo_vaga_mistral5(s.vaga,s.prefixo,fronteira,s.imagens);
                    } else if(!usar_wmma && o.prefixo_por_vaga &&
                              deve_guardar_fronteira_prefixo_m5(s.recebidos,s.base_reaproveitada,s.guarda_alvo)) {
                        salvar_prefixo_vaga_mistral5(s.vaga,s.prefixo,s.recebidos,s.imagens);
                    }
                }
                if(s.recebidos==s.total_prompt) {
                    std::fprintf(protocolo,"argmax %u %d\n",uint32_t(slot),s.ultimo_token);
                } else {
                    std::fprintf(protocolo,"argmax %u omitido\n",uint32_t(slot));
                }
                std::fflush(protocolo);
            } else if(cmd=="passo") {
                std::string s_slot,s_id,s_pos,extra;
                if(!(iss>>s_slot>>s_id>>s_pos) || (iss>>extra)) { responder_recusado("malformed passo"); continue; }
                uint64_t slot=0ull,pos=0ull;
                int64_t tid=0;
                if(!analisar_u64_estrito(s_slot,slot) || slot>=o.vagas) {
                    responder_recusado("invalid slot in passo"); continue;
                }
                auto& s=sessoes[size_t(slot)];
                if(!s.ativa) { responder_recusado_seq(uint32_t(slot),"free slot"); continue; }
                auto recusar_passo=[&](const std::string& motivo) {
                    const bool antes_gpu=(s.recebidos==s.base_reaproveitada);
                    if(o.prefixo_por_vaga && !antes_gpu) s.prefixo.invalidar();
                    s.ativa=false;
                    s.imagens.clear();
                    s.linhas_visao_usadas=0u;
                    s.linhas_visao_declaradas=0u;
                    s.viu_imagem_pixels=false;
                    s.assinatura_imagens_conferida=false;
                    responder_recusado_seq(uint32_t(slot),motivo);
                };
                if(!analisar_i64_estrito(s_id,tid) || tid<0 || tid>=dimensoes_mistral5::VOCABULARIO ||
                   !analisar_u64_estrito(s_pos,pos) || pos!=uint64_t(s.recebidos) || s.recebidos>=s.total_prompt) {
                    recusar_passo("invalid parameters in passo"); continue;
                }
                if(!s.assinatura_imagens_conferida) {
                    if(s.base_reaproveitada>0u) {
                        std::vector<ImagemGuardadaM5> antes_base;
                        for(const auto& im:s.imagens) {
                            if(im.inicio<s.base_reaproveitada) antes_base.push_back({im.inicio,im.h_m,im.w_m,im.hash});
                        }
                        if(antes_base!=s.prefixo.imagens_guarda) {
                            recusar_passo("reused prefix images differ from saved prefix"); continue;
                        }
                    }
                    s.assinatura_imagens_conferida=true;
                }
                const int32_t id32=int32_t(tid);
                std::vector<int32_t> vis_idx;
                std::string motivo_vis;
                const int map_rc=mapear_visao_bloco_m5(s,s.recebidos,&id32,1u,vis_idx,motivo_vis);
                if(map_rc<0) {
                    recusar_passo(motivo_vis); continue;
                }
                s.ultimo_token=executor.executar_passo_alvo(s.vaga,&id32,1u,nullptr,(map_rc>0) ? vis_idx.data() : nullptr);
                s.recebidos+=1u;
                std::fprintf(protocolo,"argmax %u %d\n",uint32_t(slot),s.ultimo_token);
                std::fflush(protocolo);
            } else if(cmd=="mtp_lote") {
                struct EntradaMTP { uint32_t slot; int32_t ancora; uint32_t lim; };
                std::vector<EntradaMTP> entradas;
                std::vector<bool> usada(o.vagas,false);
                std::string s_slot,s_anc,s_pos,s_lim;
                bool ok_lote=true;
                while(iss>>s_slot) {
                    if(!(iss>>s_anc>>s_pos>>s_lim)) { ok_lote=false; break; }
                    uint64_t slot=0ull,pos=0ull,lim=0ull;
                    int64_t anc=0;
                    if(!analisar_u64_estrito(s_slot,slot) || slot>=o.vagas || usada[size_t(slot)] ||
                       !analisar_i64_estrito(s_anc,anc) || anc<0 || anc>=dimensoes_mistral5::VOCABULARIO ||
                       !analisar_u64_estrito(s_pos,pos) || !analisar_u64_estrito(s_lim,lim) || lim<1ull || lim>4ull) {
                        ok_lote=false; break;
                    }
                    const auto& s=sessoes[size_t(slot)];
                    const uint32_t passos_dec=s.vaga.posicao_atual-s.total_prompt;
                    if(!s.ativa || s.recebidos!=s.total_prompt || pos!=uint64_t(s.vaga.posicao_atual) ||
                       passos_dec+1u>=s.max_saida || s.vaga.posicao_atual>=o.contexto) {
                        ok_lote=false; break;
                    }
                    usada[size_t(slot)]=true;
                    const uint32_t restante_saida=s.max_saida-1u-passos_dec;
                    const uint32_t lim_efetivo=uint32_t(std::min<uint64_t>(lim,uint64_t(restante_saida)));
                    entradas.push_back({uint32_t(slot),int32_t(anc),lim_efetivo});
                }
                if(!ok_lote || entradas.empty()) {
                    responder_recusado("invalid mtp_lote"); continue;
                }
                for(size_t i=0u;i<sessoes.size();++i) {
                    if(entradas.size()>1u || i!=size_t(entradas[0].slot)) executor.esperar_passo_adiantado(sessoes[i].vaga);
                }
                std::string resp="aceitos_lote";
                struct SaidaMTP { int32_t ids[4]={0,0,0,0}; uint32_t n=0u; };
                std::vector<SaidaMTP> saidas(entradas.size());
                auto sozinha=[&](size_t i) {
                    auto& s=sessoes[entradas[i].slot];
                    s.vaga.pode_adiantar=(entradas.size()==1u && s.max_saida-1u-(s.vaga.posicao_atual-s.total_prompt)>=2u);
                    saidas[i].n=executor.executar_verificar_mtp_m4(s.vaga,entradas[i].ancora,entradas[i].lim,saidas[i].ids);
                };
                // Quem já tem o passo na fila só lê o resultado. As outras dividem passos do tronco, até 4 por vez; a que sobra
                // sozinha segue com o MTP inteiro.
                std::vector<size_t> juntas;
                for(size_t i=0u;i<entradas.size();++i) {
                    const auto& v=sessoes[entradas[i].slot].vaga;
                    if(v.passo_adiantado || v.plano_mtp.na_fila) sozinha(i);
                    else juntas.push_back(i);
                }
                for(size_t ini=0u;ini<juntas.size();) {
                    const size_t qtd=std::min<size_t>(juntas.size()-ini,4u);
                    if(qtd==1u) {
                        sozinha(juntas[ini]);
                    } else {
                        std::array<EstadoVagaMistral5HIP*,4> vagas{};
                        std::array<int32_t,4> ancoras{};
                        std::array<uint32_t,4> limites{},n_ac{};
                        int32_t ids[4][4]={};
                        for(size_t i=0u;i<qtd;++i) {
                            const auto& e=entradas[juntas[ini+i]];
                            vagas[i]=&sessoes[e.slot].vaga; ancoras[i]=e.ancora; limites[i]=e.lim;
                        }
                        executor.executar_passo_conjunto({vagas.data(),qtd},{ancoras.data(),qtd},{limites.data(),qtd},{ids,qtd},{n_ac.data(),qtd});
                        for(size_t i=0u;i<qtd;++i) {
                            auto& r=saidas[juntas[ini+i]];
                            r.n=n_ac[i];
                            std::copy_n(ids[i],4,r.ids);
                        }
                    }
                    ini+=qtd;
                }
                for(size_t i=0u;i<entradas.size();++i) {
                    const auto& r=saidas[i];
                    sessoes[entradas[i].slot].ultimo_token=r.ids[r.n-1u];
                    resp+=" "+std::to_string(entradas[i].slot)+" "+std::to_string(r.n);
                    for(uint32_t k=0u;k<r.n;++k) resp+=" "+std::to_string(r.ids[k]);
                }
                std::fprintf(protocolo,"%s\n",resp.c_str());
                std::fflush(protocolo);
                // O passo seguinte entra na fila enquanto a resposta viaja; se a requisição acabar aqui, ele é descartado.
                if(entradas.size()==1u) {
                    auto& s=sessoes[entradas[0].slot];
                    const uint32_t restante=s.max_saida-1u-(s.vaga.posicao_atual-s.total_prompt);
                    if(restante>1u && s.ultimo_token!=dimensoes_mistral5::TOKEN_FIM) {
                        executor.adiantar_passo_mtp(s.vaga,s.ultimo_token,std::min<uint32_t>(restante,4u));
                    }
                }
            } else if(cmd=="fim") {
                std::string s_slot,extra;
                if(!(iss>>s_slot)) break;  // `fim` sem argumentos encerra o laço do motor limpo
                if(iss>>extra) { responder_recusado("malformed fim"); continue; }
                uint64_t slot=0ull;
                if(!analisar_u64_estrito(s_slot,slot) || slot>=o.vagas) {
                    responder_recusado("invalid slot in fim"); continue;
                }
                auto& s=sessoes[size_t(slot)];
                executor.descartar_passo_adiantado(s.vaga);
                if(!s.ativa) { responder_recusado_seq(uint32_t(slot),"free slot"); continue; }
                if(s.recebidos<s.total_prompt) {
                    responder_recusado_seq(uint32_t(slot),"fim before consuming the prompt"); continue;
                }
                s.ativa=false;
                s.imagens.clear();
                s.linhas_visao_usadas=0u;
                s.linhas_visao_declaradas=0u;
                s.viu_imagem_pixels=false;
                s.assinatura_imagens_conferida=false;
                s.total_prompt=s.recebidos=s.base_reaproveitada=s.guarda_alvo=s.max_saida=0u;
                s.ultimo_token=-1;
                std::fprintf(protocolo,"fim %u\n",uint32_t(slot));
                std::fflush(protocolo);
            } else {
                responder_recusado("unknown command: "+cmd);
            }
        }
        return 0;
    } catch(const std::exception& e) {
        std::fprintf(stderr,"RESULTADO mistral5 failed with exception: %s\n",e.what());
        std::fflush(stderr);
        return 2;
    } catch(...) {
        std::fprintf(stderr,"RESULTADO mistral5 failed excecao_nao_padrao=sim\n");
        std::fflush(stderr);
        return 2;
    }
}

}  // namespace

extern "C" MK395_M5_EXPORTAR int mk395_motor_executar(const megakernel::host_win::InterfaceMotor* residentes) {
    if(!residentes || residentes->argc<2 || !residentes->argv) {
        std::fprintf(stderr,"RESULTADO engine rejected interface: null or without arguments argc=%d\n",
                     residentes ? residentes->argc : -1);
        megakernel::host_win::fechar_CRT_da_troca();
        return 2;
    }
    std::string relato;
    if(!megakernel::host_win::descritores_da_troca(*residentes,relato)) {
        std::fprintf(stderr,"RESULTADO engine rejected descriptors: %s\n",relato.c_str());
        megakernel::host_win::fechar_CRT_da_troca();
        return 2;
    }
    int rc=executar_motor_mistral5(residentes->argc,residentes->argv,*residentes);
    const hipError_t pend=hipPeekAtLastError();
    const hipError_t sinc=hipDeviceSynchronize();
    if(pend!=hipSuccess || sinc!=hipSuccess) {
        rc=2;
    } else if(rc!=0) {
        rc=megakernel::host_win::CODIGO_ERRO_HOST_LIMPO;
    }
    megakernel::host_win::fechar_CRT_da_troca();
    return rc;
}

#else
#include "../native/gfx1151/sessao_runtime.cpp"
#include "../native/gfx1151/engram/engram_sincrono.h"
#include "../native/gfx1151/grafo_abi.h"
#include "../native/gfx1151/calibracao.h"
#include "../native/gfx1151/programa_estatico_host.h"
#include "carregador_pesos.h"
#include "estado_vaga_qwen_hip.h"
#include "contrato_draft_sem_cabeca.h"
#include "modo_serve.h"
#include "lote_justaposto.h"
#include "radix_prefixo_hip.h"
#include "carimbo_parede_HOST.h"
#include "fronteira_prefill_E3.h"
#include "executor_prefill_grande_hip.h"
#include "draft_prefill_bloco_hip.h"
#include "banco_delta_e8m0_hip.h"
#include "multimodal_hip.h"
#include "fabricas_executores_hip.h"
#include "secao_pixels.h"
#if defined(_WIN32) || defined(MK395_COM_NPU_E3)
#include "../native/gfx1151/npu_e3_prefill/dono_HOST_prefill_e3.h"
#else
#include "dono_HOST_prefill_e3_stub.h"
#endif
#include "sessao_NPU_lote.h"
#include "draft_prefill_mtp.h"
#include "cabeca_draft_hip.h"
#include "pesos_residentes.h"
#include "../native/gfx1151/dimensoes_modelo.h"
#include <chrono>
#include <condition_variable>
#include <exception>
#include <iostream>
#include <map>
#include <memory>
#include <mutex>
#include <new>
#include <functional>
#include <set>
#include <sstream>
#include <thread>
#if defined(_WIN32)
#include <io.h>
#include <psapi.h>
#pragma comment(lib, "psapi.lib")
#else
#include <sys/resource.h>
#include <unistd.h>
#endif

using namespace megakernel;
using namespace megakernel::host_win;
using namespace megakernel::programa_estatico;

// As fontes da carga (leiaute_pesos.h, carregador_pesos.h e json_minimo.h) ficam com os literais
// do modelo atual. Estas asserções amarram ao cabeçalho único só as
// constantes escalares do leiaute_pesos.h (namespace megakernel::host_win), e a troca de modelo que mude uma delas
// falha aqui na compilação. As formas escritas como literal dentro das funções do leiaute_pesos.h (os mapas de
// deslocamento do in_proj e da entrada da atenção nas linhas 269 e 270, OCULTO e GDN_DIM_V ou ATENCAO_DIM nas formas
// do out_proj e do o_proj nas 285 e 297, o intermediário do MoE na 367, EXPERTS e OCULTO no router na 383) não cabem
// num static_assert: ficam listadas no inventário da frente DIMENSOES-MODELO (grupo G13, classe carga-intocada), e a
// carga as recusa com erro explícito ("forma inesperada").
static_assert(host_win::EXPERTS_BLOCOS == uint32_t(dimensoes_modelo::MOE_LINHAS_ROTEADOR) &&
                  host_win::EXPERT_COMPARTILHADO == uint32_t(dimensoes_modelo::MOE_INDICE_COMPARTILHADO) &&
                  host_win::CAMADA_MTP == uint32_t(dimensoes_modelo::CAMADA_MTP),
              "leiaute_pesos.h: expert blocks and MTP layer differ from dimensoes_modelo.h");
static_assert(host_win::GDN_LINHAS == uint64_t(dimensoes_modelo::GDN_LINHAS_ENTRADA) &&
                  host_win::QSA_ENTRADA_LINHAS == uint64_t(dimensoes_modelo::ATENCAO_LINHAS_ENTRADA) &&
                  host_win::HC_RAMOS == uint64_t(dimensoes_modelo::HC_RAMOS) &&
                  host_win::HC_H == uint64_t(dimensoes_modelo::OCULTO) &&
                  host_win::HC_BAIXO == uint64_t(dimensoes_modelo::HC_POSTO),
              "leiaute_pesos.h: GDN, attention or HC rows differ from dimensoes_modelo.h");

#if !defined(__HIP_DEVICE_COMPILE__)
#if defined(_WIN32)
#include "memoria_processo.h"  // só host: nada dos cabeçalhos do Windows/DXCore entra no objeto de código da GPU
#include "secao_pixels_win32.h"  // VISAO-PREFILL: fonte `pixels` da linha `imagem` (seção nomeada do Windows)
#else
#include "memoria_processo_posix.h"  // só host POSIX: hipMemGetInfo + sysfs amdgpu + /proc
#include "secao_pixels_posix.h"      // VISAO-PREFILL POSIX: shm_open + mmap
#endif
#endif
#if defined(__HIP_DEVICE_COMPILE__)
#define MK395_EXPORTAR  // passada de dispositivo: as funções do motor são de host e o dllexport não se aplica
#elif defined(_WIN32)
#define MK395_EXPORTAR __declspec(dllexport)
#else
#define MK395_EXPORTAR __attribute__((visibility("default")))
#endif

namespace {
/**
 * Falha explícita de chamada da ABI mk_* (código != 0).
 *
 * @param rc código devolvido
 * @param s sessão (para mk_erro)
 * @param onde texto da chamada
 * @return void
 * @throws std::runtime_error: rc != 0
 * @llmdoc Preserva o erro da sessão antes de qualquer avanço do HOST.
 */
void mk(int rc,void* s,const char* onde) {
    if(rc) throw std::runtime_error(std::string(onde)+": "+(mk_erro(s) ? mk_erro(s) : "no message"));
}
/**
 * Falha explícita de chamada HIP.
 *
 * @param r código devolvido
 * @param onde texto da chamada
 * @return void
 * @throws std::runtime_error: r != hipSuccess
 * @llmdoc Nenhum erro HIP é convertido em fallback ou conclusão do trabalho.
 */
void hip_ok(hipError_t r,const char* onde) {
    if(r!=hipSuccess) throw std::runtime_error(std::string(onde)+": "+hipGetErrorString(r));
}
#define HIPW(x) hip_ok((x),#x)

/** Caso finito admitido antes de HIP, sem reler arquivos na execução.
 * @llmdoc Rota única NPU entrada GDN camada0; sem A/B misto nesta versão. */
struct CasoPrefillLote {
    std::string identificador, pedidos;
    uint32_t tokens=0;
};

/** Opções da linha de comando (chave=valor).
 * @llmdoc Diagnósticos são seleções explícitas, desligadas no padrão. HC_camada3
 * não altera a semântica nem o volume do modo primeira_rota anterior. */
struct Opcoes {
    /// modo=serve: aceito por compatibilidade com os JSONs de motor já publicados (sem efeito nos executores nativos)
    uint32_t modo_serve=MODO_PRODUCAO_MEMO;
    std::string pesos, cabecalhos, config, modo="producao", bancos="completo", amostra, amostra_saida="amostra_int8.bin",
                draft_cabeca="inteira", draft_selecao,
                draft_selecao_manifesto, ///< opcional, só registro: vai às linhas `draft cabeca=…` e não é lido
                pedidos,    ///< modo=serve: arquivo opcional com o mesmo protocolo do stdin
                despejo,    ///< modo=serve: diretório do despejo de conferência (vazio = sem despejo)
                despejar;   ///< nomes do manifesto a despejar, separados por vírgula; '*' casa qualquer meio
    int32_t despejo_de=0, despejo_ate=-1;  ///< faixa de posições despejadas (ate < 0 = sem limite)
    /// despejo_residuo_prefill=<dir>: resíduo final F32 de cada chamada do prefill grande (prova de bits); vazio desliga
    std::string despejo_residuo_prefill;
    uint32_t execucoes=5,
             modo_producao=calibracao::MODO_CADEIA|calibracao::MODO_CADEIA_INV|calibracao::MODO_CADEIA_PRODUCAO,
             contexto=32768, lote=1, m=4, carregar=1, tokens=1, so_carga=0,
             series=0,  ///< modo=serve: 1 = séries passo a passo de cada executor no fim (SERIE), fora da medição
             cap=0;  ///< CAP da GDN pedido (0 = o do programa; diferente do programa é erro)
    uint32_t prefill_grande=0, prefill_CPU=30, prefill_blocos=80;  ///< rota externa explícita
    std::vector<uint32_t> draft_prefill_formas;  ///< formas largas do draft-prefill (múltiplos de 8 de 16 a 64); vazio = janelas M8
    std::string prefill_NPU, prefill_NPU_diretorio, prefill_NPU_fontes;  ///< cessão explícita E3, diretório dos artefatos e fontes (só registro)
    std::string prefill_NPU_camadas;  ///< lista 0..47 comum aos operadores explicitamente cedidos
    bool prefill_NPU_camadas_explicitas=false;  ///< distingue opção ausente de lista vazia inválida
    std::string prefill_NPU_camadas_entrada, prefill_NPU_camadas_saida;  ///< Onda 4C: listas independentes por operador
    bool prefill_NPU_camadas_entrada_explicitas=false, prefill_NPU_camadas_saida_explicitas=false;
    std::vector<std::pair<std::string,std::string>> prefill_NPU_opcoes_F4;  ///< opções F4 (B_unico, worker, engram_paralelo, espera_lote_assincrona, politica_lote, diagnostico)
    std::vector<uint32_t> prefill_prompt_tokens;  ///< prompts textuais conhecidos (1..4, um por `fim`); vazio mantém protocolo legado/congelado
    bool prefill_continuacao_GPU=false;  ///< opt-in: bloco GPU (1..2047) na posição seguinte durante a geração textual
    /// opt-in prefill_sessao=aberta (FRENTE-SESSAO): requisições textuais ilimitadas na mesma troca, o total de cada
    /// uma vem do cabeçalho `requisicao <total>`; excludente com prefill_prompt_tokens
    bool prefill_sessao_aberta=false;
    /// opt-in prefill_prefixo_reaproveitado (KVPREFIXO): base de cada requisição textual, alinhada ao
    /// prefill_prompt_tokens; vazio = reaproveitamento por lista desligado (partição e abertura de antes)
    std::vector<uint32_t> prefill_prefixo_reaproveitado;
    /// opt-in prefill_prefixo_reaproveitado=sessao (JUNCAO-KV-SESSAO): reaproveitamento do KV do prefixo na sessão
    /// aberta, com a base de cada requisição no cabeçalho `requisicao <total> reaproveitar=<base> fnv=<hex>`
    bool prefill_prefixo_sessao=false;
    /// opt-in draft_selecao_texto=sim (CABECA-PODADA-DRAFT, conjunto guiado pelo texto): a cabeça podada dos drafts
    /// unidos tem N = 36992 ou 69760 linhas, as 32768 ou 65536 da seleção e uma cauda de 4224 refeita por requisição
    bool draft_selecao_texto=false;
    /// opt-in prefill_estacionamento_bancos=<n> (texto MTP com prefill_grande): teto dos bancos do draft estacionado.
    uint32_t prefill_estacionamento_bancos=UINT32_MAX;
    uint32_t prefill_M8B_maximo=0;
    /// Pedaço M8B (4096..32768 múltiplo de 2048): fixa a arena M8B no pedaço.
    uint32_t prefill_pedaco_M8B=0;
    /// serve_lote=<N>: serve MTP de produção para N sequências justapostas (0 = fora do lote; 1..4 = N vagas).
    uint32_t serve_lote=0;
    /// lote_prefixo_reaproveitado=vaga: prefixo guardado por vaga + árvore Radix compartilhada.
    bool lote_prefixo_vaga=false;
    /// lote_radix_slots=<0..32>: slots pré-alocados na ArvorePrefixoRadixHIP (-1 = padrão 6).
    int32_t lote_radix_slots=-1;
    /// lote_kv_paginas=<0|256..262143>: páginas físicas do pool compartilhado KV QSA (-1 = automático, 0 = legado por vaga).
    int32_t lote_kv_paginas=-1;
    /// kv_cache=<bf16|fp8>: formato de k_cache e v_cache da QSA (bf16 = padrão δ=0; fp8 = opt-in OCP FP8 E4M3FN).
    std::string kv_cache="bf16";
    bool kv_cache_explicito=false;
    /// yarn_fator=<1.0..16.0>: extensão YaRN opt-in (1.0 = desligado δ=0; 2.0 = 262k -> 512k no Flash-Next).
    double yarn_fator=1.0;
    /// lote_estacionamento_sozinha=<teto>: bancos do draft-prefill estacionado para vaga sozinha.
    uint32_t lote_estacionamento_sozinha=0;
    /// imagem_linhas_max=<linhas>: capacidade de tokens de imagem por requisição (0 = texto puro).
    uint32_t imagem_linhas_max=0;
    /// torre_visao=<shard>: caminho do shard da torre de visão.
    std::string torre_visao;
    uint32_t engram_quente_stagings=0;                 ///< 0 = automático (serve_lote no lote, 1 fora); ou explícito 1..16
    std::string lote_verify_m16_wmma="j3j4";           ///< WMMA 16x16x16 no verify (sim|j3j4|nao)
    int32_t lote_lookup_min_ngram=7;                   ///< tamanho mínimo do N-gram do Prompt Lookup em B1 (padrão 7)
    int32_t lote_adaptativo_streak=3;                  ///< passos consecutivos 3/3 antes de ativar T = 8 neural (0 = sempre)
    std::string dflash2_pesos;                         ///< pasta opcional do checkpoint DFlash2 (config.json + model.safetensors)
    float dflash2_al_min=4.30f;                        ///< corte físico de breakeven AL_MIN da histerese DFlash2 <-> MTP3
    int gdn_mxfp4=0;                                   ///< Modo -fast: 0=INT8, 1=tudo, 2=sem_ab, 3=out (só out_proj MXFP4)
    bool mxfp4_delta_e8m0=false;                       ///< Compressão lossless Delta-E8M0 das escalas MXFP4 MoE (δ=0)
    bool mxfp4_delta_e8m0_explicito=false;             ///< true quando mxfp4_delta_e8m0= veio explicitamente no argv
    uint32_t prefill_NPU_tokens=0;  ///< total exato da intervenção; zero preserva o único bloco2k
    uint32_t prefill_total_tokens=0;  ///< zero mantém rotas atuais; opt-in comum usa blocos2048 nos dois braços
    bool prefill_total_explicito=false;  ///< recusa repetição inclusive quando o valor é zero
    std::string protocoloPrefill;  ///< protocolo inteiro admitido e recortado antes da primeira API HIP
    std::string prefill_lote;  ///< manifesto explícito; vazio preserva contratos anteriores
    std::vector<CasoPrefillLote> casosPrefillLote;  ///< plano finito, congelado antes da sessão
    std::string prefill_CPU_modo="antecipado", perfil_prefill="desligado";
    std::string sonda_NPU_GPU="desligado";  ///< opt-in exclusivo: nove marcas GPU do primeiro comando E3
    /// opt-in prefill_preparo_B=antecipado|antecipado_faixa_apos_X (candidata 1131 gdn0-npu-sobreposicao): ordem do
    /// preparo de B das densas E3; vazio = rota anterior (B depois da espera de entrada)
    std::string prefill_preparo_B;
    std::string diagnostico_prefill_MOE="desligado";  ///< primeiros escritores por classe de erro, opt-in
    uint64_t quente_linhas=0;  ///< S forçado do nível quente (0 = memória livre − 2 GiB)
};
/**
 * Maior linha `bloco` que o executor do prefill grande aceita.
 * @param o opções já validadas
 * @return uint32_t prefill_grande ou, com prefill_M8B=sim e prompt acima de 2048, o maior prefixo do prefill grande
 *   (com prefill_pedaco_M8B, o menor entre o pedaço e esse prefixo)
 * @llmdoc Dimensiona a área fixada dos tokens, o executor, os bancos do draft estacionado e o lote do draft-prefill;
 *   sem a rota M8B é prefill_grande, como antes.
 */
inline uint32_t capacidade_tokens_prefill(const Opcoes& o) {
    return std::max(o.prefill_grande,o.prefill_M8B_maximo);
}
/**
 * Diz se a troca conduz texto interativo pelo rodar_serve_texto.
 * @param o opções lidas
 * @return bool verdadeiro com prefill_prompt_tokens (tamanhos no argv) ou prefill_sessao=aberta (tamanho por cabeçalho)
 * @llmdoc Fonte única da escolha do caminho textual: validações das opções, reserva dos bancos do draft
 *   estacionado, fronteira E3 e condução usam esta função.
 */
inline bool texto_interativo(const Opcoes& o) {
    return !o.prefill_prompt_tokens.empty() || o.prefill_sessao_aberta;
}
/**
 * Diz se a troca reaproveita o KV do prefixo entre requisições (KVPREFIXO), pela lista de bases ou na sessão aberta.
 * @param o opções lidas
 * @return bool verdadeiro com prefill_prefixo_reaproveitado em lista ou =sessao
 * @llmdoc Fonte única da decisão de reservar o banco do prefixo guardado (GuardaPrefixoHIP) e de registrá-lo no laço.
 */
inline bool prefixo_reaproveitado_ligado(const Opcoes& o) {
    return !o.prefill_prefixo_reaproveitado.empty() || o.prefill_prefixo_sessao;
}
/** @llmdoc Cauda mínima que vai ao prefill grande; menor que isso segue em M1 (CAUDA_EXTERNA_MINIMA do condutor). */
constexpr uint32_t CAUDA_PREFILL_GRANDE_MINIMA=16;
/**
 * Calcula o prefixo do prefill grande de um prompt textual: os blocos de 2048 e a cauda de 16 tokens ou mais.
 * @param total tokens do prompt
 * @return uint32_t tokens que vão ao prefill grande; o resto (cauda menor que 16) segue em M1
 * @llmdoc Mesma partição do condutor (blocos de 2048 e cauda externa mínima de 16). Com prefill_M8B=sim, esse
 *   prefixo vai numa linha `bloco` só quando passa de 2048 ou, com prefill_pedaco_M8B, em linhas sucessivas de até
 *   um pedaço.
 */
inline uint32_t prefixo_grande_texto(uint32_t total) {
    const uint32_t cauda=total%2048;
    return total-cauda+(cauda>=CAUDA_PREFILL_GRANDE_MINIMA ? cauda : 0u);
}
/**
 * Monta a política estática E3 sem tocar dispositivos.
 * @param o opções explícitas da receita
 * @return prefill_grande::npu::PoliticaPrefillE3 política de operadores e divisões padrão
 * @throws std::runtime_error lista vazia, operador/camada desconhecido, repetição ou combinação inválida
 * @llmdoc A validação de capacidade/artefatos roda antes de mk_criar e do Engram.
 *   A lista é comum aos operadores cedidos; admissão E3 exige camada0 explícita.
 *   O total da intervenção é imutável e não amplia a capacidade de cada bloco.
 *   Um prompt textual usa o prefixo único legado (recibos NORMAL/MULTIBLOCO); dois a quatro
 *   prompts textuais viram o plano de lote, um prefixo múltiplo de2048 por requisição; com
 *   prefill_prefixo_reaproveitado (KVPREFIXO) o prefixo de cada requisição vai da base dela ao último múltiplo de 2048.
 *   prefill_preparo_B vira o modo do preparo de B das densas (vazio = NORMAL); valor fora
 *   de antecipado|antecipado_faixa_apos_X é erro explícito, sem padrão silencioso.
 *   Com prefill_sessao=aberta a política marca sessaoAberta e o plano vem de cada cabeçalho (com a base dele, se o
 *   prefixo for reaproveitado). Com serve_lote (NPU-LOTE-B4) também: o plano vem do prompt de cada vaga, aberto pelo
 *   protocolo do lote (abrir_requisicao_sessao com o total e a base da vaga).
 */
#if defined(_WIN32) || defined(MK395_COM_NPU_E3)
prefill_grande::npu::PoliticaPrefillE3 politica_prefill_E3(const Opcoes& o) {
    namespace npu=prefill_grande::npu;
    npu::PoliticaPrefillE3 politica;
    politica.sessaoAberta=o.prefill_sessao_aberta || o.serve_lote;
    politica.diretorioE3=std::filesystem::path(o.prefill_NPU_diretorio);
    politica.sondaGPUPrimeiroComando=o.sonda_NPU_GPU=="primeiro_comando";
    if(o.prefill_preparo_B=="antecipado") politica.modoPreparoB=npu::e3::ModoPreparoBE3::ANTECIPADO;
    else if(o.prefill_preparo_B=="antecipado_faixa_apos_X")
        politica.modoPreparoB=npu::e3::ModoPreparoBE3::ANTECIPADO_FAIXA_APOS_X;
    else if(!o.prefill_preparo_B.empty())
        throw std::runtime_error("prefill_preparo_B accepts only antecipado|antecipado_faixa_apos_X");
    politica.divisoes=npu::carregar_divisoes_plano_densas_E3(politica.diretorioE3);
    politica.tokensEntrada=o.prefill_prompt_tokens.size()==1 ? o.prefill_prompt_tokens.front()/2048*2048 :
        o.prefill_NPU_tokens ? o.prefill_NPU_tokens : 2048;
    for(const auto& caso:o.casosPrefillLote) politica.tokensRequisicoes.push_back(caso.tokens);
    if(o.prefill_prompt_tokens.size()>1) {
        // KVPREFIXO: com bases, cada requisição do lote cobre na NPU os blocos de 2048 de base até o fim do prefixo.
        const auto& bases=o.prefill_prefixo_reaproveitado;
        for(size_t i=0;i<o.prefill_prompt_tokens.size();++i)
            politica.tokensRequisicoes.push_back(o.prefill_prompt_tokens[i]/2048*2048-(bases.empty() ? 0u : bases[i]));
        politica.basesRequisicoes=bases;
    }
    if(o.prefill_NPU.empty() || o.prefill_NPU.back()==',')
        throw std::runtime_error("prefill_NPU requires a non-empty list of operators, without empty items");
    std::stringstream lista(o.prefill_NPU);
    for(std::string item;std::getline(lista,item,',');) {
        npu::OperadorPrefillE3 operador;
        if(item=="moe") operador=npu::OperadorPrefillE3::MOE;
        else if(item=="entrada") operador=npu::OperadorPrefillE3::DENSA_ENTRADA;
        else if(item=="saida") operador=npu::OperadorPrefillE3::DENSA_SAIDA;
        else throw std::runtime_error("prefill_NPU accepts moe,entrada,saida: "+item);
        if(politica.cedidos[size_t(operador)]) throw std::runtime_error("repeated prefill_NPU operator: "+item);
        politica.cedidos[size_t(operador)]=true;
    }
    auto parsear_camadas_lista=[&](const std::string& texto,const char* nome,
                                   std::array<bool,dimensoes_modelo::CAMADAS>& destino) {
        if(texto.empty() || texto.back()==',')
            throw std::runtime_error(std::string(nome)+" requires a non-empty list, without empty items");
        std::stringstream camadas(texto);
        for(std::string item;std::getline(camadas,item,',');) {
            if(item.empty() || item.find_first_not_of("0123456789")!=std::string::npos)
                throw std::runtime_error(std::string(nome)+" invalid: "+item);
            size_t camada=0;
            for(char digito:item) {
                camada=camada*10+size_t(digito-'0');
                if(camada>=destino.size())
                    throw std::runtime_error(std::string(nome)+" outside 0.."+std::to_string(destino.size()-1)+": "+item);
            }
            if(destino[camada]) throw std::runtime_error(std::string(nome)+" repeated: "+item);
            destino[camada]=true;
        }
    };
    const bool porOp=o.prefill_NPU_camadas_entrada_explicitas || o.prefill_NPU_camadas_saida_explicitas;
    if(porOp && o.prefill_NPU_camadas_explicitas)
        throw std::runtime_error("prefill_NPU_camadas cannot be combined with prefill_NPU_camadas_entrada/saida");
    politica.selecaoCamadasExplicita=o.prefill_NPU_camadas_explicitas || porOp;
    politica.selecaoCamadasPorOperador=porOp;
    if(porOp) {
        if(o.prefill_NPU_camadas_entrada_explicitas)
            parsear_camadas_lista(o.prefill_NPU_camadas_entrada,"prefill_NPU_camadas_entrada",
                                  politica.camadasPorOperador[size_t(npu::OperadorPrefillE3::DENSA_ENTRADA)]);
        if(o.prefill_NPU_camadas_saida_explicitas)
            parsear_camadas_lista(o.prefill_NPU_camadas_saida,"prefill_NPU_camadas_saida",
                                  politica.camadasPorOperador[size_t(npu::OperadorPrefillE3::DENSA_SAIDA)]);
    } else if(o.prefill_NPU_camadas_explicitas) {
        parsear_camadas_lista(o.prefill_NPU_camadas,"prefill_NPU_camadas",politica.camadas);
    }
    for(const auto& [chaveF4,valorF4]:o.prefill_NPU_opcoes_F4)
        npu::aplicar_opcao_prefill_NPU_F4(politica,chaveF4,valorF4);
    npu::validar_selecao_camadas_E3(politica);
    return politica;
}
#endif  // defined(_WIN32) || defined(MK395_COM_NPU_E3)

/** Admite o protocolo real inteiro e recorta apenas o prompt em blocos2048.
 * @param o opções explícitas, incluindo pedidos e total finito da intervenção
 * @param vocabulario vocabulário do config real, antes de criar a sessão
 * @return std::string protocolo congelado em memória, com todas as posições admitidas
 * @throws std::runtime_error prompt, cauda, passo, fim ou requisição fora do plano
 * @llmdoc Pré-voo comum, sem parser ou política NPU no braço GPU. Exige um único
 *   bloco original p0 com total exato; preserva os tokens teacher-forcing sem
 *   calcular modelo. O opt-in comum exige15M1, exceto32768 que só admite prompt/fim.
 *   O legado NPU mantém sua admissão de passos. Valida tudo antes de HIP/zeragem/
 *   Engram; o arquivo não é relido na execução. Não admite caudas de prompt. */
std::string preparar_protocolo_prefill(const Opcoes& o,int64_t vocabulario) {
    const uint32_t total=o.prefill_total_tokens ? o.prefill_total_tokens : o.prefill_NPU_tokens;
    if(total!=2048 && total!=4096 && total!=8192 && total!=16384 && total!=32768)
        throw std::runtime_error("prefill frozen requires an exact total of 2048/4096/8192/16384/32768");
    const uint32_t comandos=total/2048;
    if(o.pedidos.empty() || o.contexto!=32768 || o.quente_linhas!=100000000 ||
       o.draft_cabeca!="inteira" || vocabulario<=0)
        throw std::runtime_error("prefill frozen requires pedidos, contexto32768, S100000000 and the full head");
    std::ifstream entrada(o.pedidos);
    if(!entrada) throw std::runtime_error("unreadable frozen protocol: "+o.pedidos);
    std::string linha;
    if(!std::getline(entrada,linha)) throw std::runtime_error("frozen protocol without a real prompt");
    std::istringstream prompt(linha);
    std::string comando;
    int64_t posicao=-1;
    if(!(prompt>>comando>>posicao) || comando!="bloco" || posicao!=0)
        throw std::runtime_error("prefill frozen requires an original block at position 0");
    std::vector<int64_t> tokens;
    tokens.reserve(total);
    for(;;) {
        prompt>>std::ws;
        if(prompt.eof()) break;
        int64_t token=-1;
        if(!(prompt>>token) || token<0 || token>=vocabulario || token>INT32_MAX || tokens.size()>=total)
            throw std::runtime_error("frozen prompt outside the vocabulary or the declared total");
        tokens.push_back(token);
    }
    if(tokens.size()!=total || tokens.size()>o.contexto)
        throw std::runtime_error("frozen prompt does not cover the exact finite plan, without a tail");
    std::ostringstream protocolo;
    for(uint32_t bloco=0;bloco<comandos;++bloco) {
        const uint32_t inicio=bloco*2048;
        protocolo<<"bloco "<<inicio;
        for(uint32_t indice=inicio;indice<inicio+2048;++indice) protocolo<<' '<<tokens[indice];
        protocolo<<'\n';
    }
    int64_t proxima=total;
    bool terminou=false;
    while(std::getline(entrada,linha)) {
        if(!linha.empty() && linha.back()=='\r') linha.pop_back();
        if(terminou) throw std::runtime_error("frozen protocol contains data after the end of the only request");
        if(linha=="fim") { terminou=true;protocolo<<"fim\n";continue; }
        if(linha.rfind("passo ",0)!=0)
            throw std::runtime_error("prefill frozen admits only a full prompt, M1 steps and fim");
        const auto pedido=ler_pedido(linha);
        if(pedido.posicao!=proxima || proxima>=o.contexto || pedido.token<0 ||
           pedido.token>=vocabulario || pedido.token>INT32_MAX)
            throw std::runtime_error("frozen step out of order, context or vocabulary");
        protocolo<<"passo "<<pedido.token<<' '<<pedido.posicao<<'\n';
        ++proxima;
    }
    if(!entrada.eof() || entrada.bad() || !terminou)
        throw std::runtime_error("frozen protocol incomplete or without an explicit fim");
    if(o.prefill_total_tokens && proxima!=int64_t(total)+(total==32768 ? 0 : 15))
        throw std::runtime_error("prefill total requires 15 original M1 steps, except 32768 with only prompt/fim");
    return protocolo.str();
}

/** Lê manifesto finito e congela todos os protocolos usando o pré-voo215.
 * @param o opções de HOST, atualizadas somente após admitir o lote inteiro
 * @return void
 * @throws std::runtime_error manifesto, rota, total ou protocolo divergentes
 * @llmdoc Usa o JSON existente; não cria servidor/parser de modelo. Exige1..4
 *   casos NPU camada0, IDs únicos, mesma segmentação2048/15M1 e exceção32k.
 *   Não aceita stdin, mistura A/B ou renovação depois de criar recursos. */
void preparar_lote_prefill(Opcoes& o) {
    std::ifstream arquivo(o.prefill_lote);
    if(!arquivo) throw std::runtime_error("unreadable prefill_lote manifest");
    std::ostringstream conteudo;conteudo<<arquivo.rdbuf();
    if(arquivo.bad()) throw std::runtime_error("failed to read the prefill_lote manifest");
    const auto manifesto=json::analisar(conteudo.str());
    if(manifesto.chaves!=std::vector<std::string>{"versao","casos"} || manifesto["versao"].inteiro()!=1)
        throw std::runtime_error("prefill_lote requires a versao1 manifest with keys versao,casos in that order");
    const auto& casos=manifesto["casos"];
    if(casos.tipo!=json::Valor::Tipo::LISTA || casos.lista.empty() || casos.lista.size()>4)
        throw std::runtime_error("prefill_lote requires 1..4 finite cases");
    const int64_t vocabulario=ler_config(o.config)["vocab_size"].inteiro();
    std::vector<CasoPrefillLote> admitidos;
    std::set<std::string> identificadores;
    std::ostringstream protocolo;
    for(const auto& item:casos.lista) {
        if(item.chaves!=std::vector<std::string>{"identificador","tokens_prompt","pedidos","rota"} ||
           item["rota"].str()!="NPU_entrada_GDN_camada0")
            throw std::runtime_error("batch case requires identificador,tokens_prompt,pedidos,rota NPU_entrada_GDN_camada0");
        const auto total=item["tokens_prompt"].inteiro();
        if(total!=4096 && total!=8192 && total!=16384 && total!=32768)
            throw std::runtime_error("batch requires 4/8/16/32k cases; does not reopen 2k");
        CasoPrefillLote caso{item["identificador"].str(),item["pedidos"].str(),uint32_t(total)};
        if(caso.identificador.empty() || caso.identificador.find_first_not_of("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-_")!=std::string::npos ||
           !identificadores.insert(caso.identificador).second)
            throw std::runtime_error("empty, invalid or repeated batch identifier");
        Opcoes individual=o;
        individual.prefill_total_tokens=caso.tokens;individual.prefill_NPU_tokens=caso.tokens;
        individual.pedidos=caso.pedidos;
        protocolo<<preparar_protocolo_prefill(individual,vocabulario);
        admitidos.push_back(std::move(caso));
    }
    o.casosPrefillLote=std::move(admitidos);
    o.protocoloPrefill=protocolo.str();
}

/**
 * Lê as opções `chave=valor` do argv do motor nativo (sem argumento posicional HSACO).
 *
 * @param argc número de argumentos
 * @param argv executável/DLL em argv[0] seguido apenas de opções chave=valor
 * @return Opcoes validadas
 * @throws std::runtime_error: ausência de argumentos, argumento sem '=', chave desconhecida ou combinação inválida
 * @llmdoc Valida capacidades e artefatos E3 antes de criar a sessão ou alocar memória. Recusa qualquer argumento
 *   posicional sem '=' (como um caminho `.hsaco` legado) e exige `serve_lote=<1..4>` para execução 100% nativa na DLL.
 *   No texto, quente_linhas aceita de 1 a 100000000 (a igualdade com o S do programa MTP é conferida na carga) e
 *   prefill_estacionamento_bancos põe teto nos bancos do draft estacionado (MEMORIA262K: orçamento da GPU em 262144 tokens).
 */
Opcoes ler_opcoes(int argc,char** argv) {
    if(argc<2) throw std::runtime_error("usage: mk395_host pesos=<dir> [key=value ...]");
    Opcoes o;
    for(int i=1;i<argc;++i) {
        const std::string a=argv[i];const auto p=a.find('=');
        if(p==std::string::npos) throw std::runtime_error("option without '=': "+a);
        const std::string k=a.substr(0,p),v=a.substr(p+1);
        if(k=="pesos") o.pesos=v; else if(k=="cabecalhos") o.cabecalhos=v; else if(k=="config") o.config=v;
        else if(k=="amostra") o.amostra=v; else if(k=="amostra_saida") o.amostra_saida=v;
        else if(k=="contexto") o.contexto=uint32_t(std::stoul(v)); else if(k=="lote") o.lote=uint32_t(std::stoul(v));
        else if(k=="m") o.m=uint32_t(std::stoul(v)); else if(k=="carregar") o.carregar=uint32_t(std::stoul(v));
        else if(k=="modo") o.modo=v; else if(k=="bancos") o.bancos=v;
        else if(k=="execucoes") o.execucoes=uint32_t(std::stoul(v));
        else if(k=="modo_producao") o.modo_producao=uint32_t(std::stoul(v));
        else if(k=="draft_cabeca") o.draft_cabeca=v;
        else if(k=="draft_selecao") o.draft_selecao=v;
        else if(k=="draft_selecao_manifesto") o.draft_selecao_manifesto=v;
        else if(k=="draft_selecao_texto") {
            if(v!="sim") throw std::runtime_error("draft_selecao_texto only accepts sim");
            o.draft_selecao_texto=true;
        }
        else if(k=="pedidos") o.pedidos=v;
        else if(k=="tokens") o.tokens=uint32_t(std::stoul(v)); else if(k=="cap") o.cap=uint32_t(std::stoul(v));
        else if(k=="so_carga") o.so_carga=uint32_t(std::stoul(v));
        else if(k=="series") o.series=uint32_t(std::stoul(v));
        else if(k=="modo_serve") o.modo_serve=uint32_t(std::stoul(v));
        else if(k=="prefill_grande") o.prefill_grande=uint32_t(std::stoul(v));
        else if(k=="prefill_CPU") o.prefill_CPU=uint32_t(std::stoul(v));
        else if(k=="prefill_CPU_modo") o.prefill_CPU_modo=v;
        else if(k=="prefill_NPU") o.prefill_NPU=v;
        else if(k=="prefill_NPU_camadas") {
            if(o.prefill_NPU_camadas_explicitas) throw std::runtime_error("repeated prefill_NPU_camadas option");
            o.prefill_NPU_camadas_explicitas=true;o.prefill_NPU_camadas=v;
        }
        else if(k=="prefill_NPU_camadas_entrada") {
            if(o.prefill_NPU_camadas_entrada_explicitas)
                throw std::runtime_error("repeated prefill_NPU_camadas_entrada option");
            o.prefill_NPU_camadas_entrada_explicitas=true;o.prefill_NPU_camadas_entrada=v;
        }
        else if(k=="prefill_NPU_camadas_saida") {
            if(o.prefill_NPU_camadas_saida_explicitas)
                throw std::runtime_error("repeated prefill_NPU_camadas_saida option");
            o.prefill_NPU_camadas_saida_explicitas=true;o.prefill_NPU_camadas_saida=v;
        }
        else if(k=="prefill_NPU_diretorio") o.prefill_NPU_diretorio=v;
        else if(k=="prefill_NPU_fontes") o.prefill_NPU_fontes=v;
        else if(k=="prefill_NPU_B_unico" || k=="prefill_NPU_worker" || k=="prefill_NPU_engram_paralelo" ||
                k=="prefill_NPU_espera_lote_assincrona" || k=="prefill_NPU_politica_lote" ||
                k=="prefill_NPU_diagnostico") {
            for(const auto& itemF4:o.prefill_NPU_opcoes_F4)
                if(itemF4.first==k) throw std::runtime_error("repeated option: "+k);
            o.prefill_NPU_opcoes_F4.emplace_back(k,v);
        }
        else if(k=="prefill_lote") {
            if(!o.prefill_lote.empty() || v.empty()) throw std::runtime_error("prefill_lote requires a non-empty manifest, once");
            o.prefill_lote=v;
        }
        else if(k=="prefill_total_tokens") {
            if(o.prefill_total_explicito || (v!="0" && v!="2048" && v!="4096" && v!="8192" && v!="16384" && v!="32768"))
                throw std::runtime_error("prefill_total_tokens requires 0/2048/4096/8192/16384/32768, once");
            o.prefill_total_explicito=true;o.prefill_total_tokens=uint32_t(std::stoul(v));
        }
        else if(k=="prefill_prompt_tokens") {
            if(!o.prefill_prompt_tokens.empty() || v.empty() || v.back()==',' ||
               v.find_first_not_of("0123456789,")!=std::string::npos)
                throw std::runtime_error("prefill_prompt_tokens requires a list of 1 to 4 integers in 1..262143, once");
            std::stringstream lista(v);
            for(std::string item;std::getline(lista,item,',');) {
                if(item.empty() || item.size()>6 || o.prefill_prompt_tokens.size()>=4)
                    throw std::runtime_error("prefill_prompt_tokens requires a list of 1 to 4 integers in 1..262143, once");
                const auto total=std::stoull(item);
                // o teto do contexto escolhido (32768 ou 262144) é conferido depois de ler todas as opções
                if(!total || total>=prefill_recorrencias::CONTEXTO_MAXIMO_BLOCOS)
                    throw std::runtime_error("text prompt outside 1..262143");
                o.prefill_prompt_tokens.push_back(uint32_t(total));
            }
        }
        else if(k=="draft_prefill_formas") {
            if(!o.draft_prefill_formas.empty() || v.empty() || v.back()==',' ||
               v.find_first_not_of("0123456789,")!=std::string::npos)
                throw std::runtime_error("draft_prefill_formas requires a list of multiples of 8 from 16 to 64, once");
            std::stringstream lista(v);
            for(std::string item;std::getline(lista,item,',');) {
                const auto forma=item.empty() || item.size()>2 ? 0u : uint32_t(std::stoul(item));
                if(forma<=8 || !forma_draft_prefill_valida(forma) ||
                   std::find(o.draft_prefill_formas.begin(),o.draft_prefill_formas.end(),forma)!=o.draft_prefill_formas.end())
                    throw std::runtime_error("draft_prefill_formas requires a list of multiples of 8 from 16 to 64, without repetition");
                o.draft_prefill_formas.push_back(forma);
            }
        }
        else if(k=="draft_prefill_caminho") {
            if(v!="bloco") throw std::runtime_error("draft_prefill_caminho is fixed to bloco");
        }
        else if(k=="prefill_sessao") {
            if(o.prefill_sessao_aberta || v!="aberta")
                throw std::runtime_error("prefill_sessao accepts only aberta, once");
            o.prefill_sessao_aberta=true;
        }
        else if(k=="prefill_prefixo_reaproveitado") {
            if(!o.prefill_prefixo_reaproveitado.empty() || o.prefill_prefixo_sessao || v.empty())
                throw std::runtime_error("prefill_prefixo_reaproveitado requires a list of 1 to 4 bases that are multiples of 2048, or sessao, once");
            if(v=="sessao") o.prefill_prefixo_sessao=true;
            else {
                if(v.back()==',' || v.find_first_not_of("0123456789,")!=std::string::npos)
                    throw std::runtime_error("prefill_prefixo_reaproveitado requires a list of 1 to 4 bases that are multiples of 2048, or sessao, once");
                std::stringstream lista(v);
                for(std::string item;std::getline(lista,item,',');) {
                    if(item.empty() || item.size()>5 || o.prefill_prefixo_reaproveitado.size()>=4)
                        throw std::runtime_error("prefill_prefixo_reaproveitado requires a list of 1 to 4 bases that are multiples of 2048, or sessao, once");
                    const auto base=std::stoull(item);
                    if(base>=32768 || base%2048) throw std::runtime_error("reused prefix base is not a multiple of 2048 below 32768");
                    o.prefill_prefixo_reaproveitado.push_back(uint32_t(base));
                }
            }
        }
        else if(k=="prefill_continuacao") {
            if(o.prefill_continuacao_GPU || v!="GPU")
                throw std::runtime_error("prefill_continuacao accepts only GPU, once");
            o.prefill_continuacao_GPU=true;
        }
        else if(k=="prefill_pedaco_M8B") {
            const bool numerico=!v.empty() && v.size()<=5 && std::all_of(v.begin(),v.end(),[](char c){ return c>='0' && c<='9'; });
            const uint32_t pedaco=numerico ? uint32_t(std::stoul(v)) : 0u;
            if(o.prefill_pedaco_M8B || pedaco<4096 || pedaco>32768 || pedaco%2048)
                throw std::runtime_error("prefill_pedaco_M8B accepts only a multiple of 2048 from 4096 to 32768, once");
            o.prefill_pedaco_M8B=pedaco;
        }
        else if(k=="serve_lote") {
            if(o.serve_lote || v.size()!=1 || v[0]<'1' || v[0]>'4') throw std::runtime_error("serve_lote accepts only 1..4, once");
            o.serve_lote=uint32_t(v[0]-'0');
        }
        else if(k=="engram_quente_stagings") {
            const bool num=!v.empty() && v.size()<=2 && std::all_of(v.begin(),v.end(),[](char c){ return c>='0' && c<='9'; });
            const uint32_t kst=num ? uint32_t(std::stoul(v)) : 0u;
            if(kst<1 || kst>16) throw std::runtime_error("engram_quente_stagings requires an integer in [1, 16]");
            o.engram_quente_stagings=kst;
        }
        else if(k=="lote_verify_m16_wmma") {
            if(v=="sim" || v=="nao" || v=="j3j4") o.lote_verify_m16_wmma=v;
            else throw std::runtime_error("lote_verify_m16_wmma accepts only sim, j3j4 or nao");
        }
        else if(k=="lote_lookup_min_ngram") {
            o.lote_lookup_min_ngram=int32_t(std::stoi(v));
            if(o.lote_lookup_min_ngram<3 || o.lote_lookup_min_ngram>8)
                throw std::runtime_error("lote_lookup_min_ngram must be between 3 and 8");
        }
        else if(k=="lote_adaptativo_streak") {
            o.lote_adaptativo_streak=int32_t(std::stoi(v));
            if(o.lote_adaptativo_streak<0 || o.lote_adaptativo_streak>10)
                throw std::runtime_error("lote_adaptativo_streak must be between 0 and 10");
        }
        else if(k=="dflash2_pesos") {
            o.dflash2_pesos=v;
        }
        else if(k=="dflash2_al_min") {
            o.dflash2_al_min=std::stof(v);
            if(!(o.dflash2_al_min>=1.0f && o.dflash2_al_min<=8.0f))
                throw std::runtime_error("dflash2_al_min must be between 1.0 and 8.0");
        }
        else if(k=="gdn_mxfp4") {
            o.gdn_mxfp4=interpretar_gdn_mxfp4(v);
        }
        else if(k=="mxfp4_delta_e8m0") {
            if(o.mxfp4_delta_e8m0_explicito)
                throw std::runtime_error("mxfp4_delta_e8m0 given more than once");
            o.mxfp4_delta_e8m0=mxfp4_delta_e8m0::interpretar_delta_e8m0_texto(v.c_str(),"mxfp4_delta_e8m0");
            o.mxfp4_delta_e8m0_explicito=true;
        }
        else if(k=="lote_prefixo_reaproveitado") {
            if(o.lote_prefixo_vaga || v!="vaga") throw std::runtime_error("lote_prefixo_reaproveitado accepts only vaga, once");
            o.lote_prefixo_vaga=true;
        }
        else if(k=="lote_radix_slots") {
            const bool numerico=!v.empty() && v.size()<=2 && std::all_of(v.begin(),v.end(),[](char c){ return c>='0' && c<='9'; });
            const int32_t slots=numerico ? int32_t(std::stol(v)) : -1;
            if(o.lote_radix_slots>=0 || slots<0 || slots>32)
                throw std::runtime_error("lote_radix_slots accepts only an integer from 0 to 32, once");
            o.lote_radix_slots=slots;
        }
        else if(k=="lote_kv_paginas") {
            const bool numerico=!v.empty() && v.size()<=7 && std::all_of(v.begin(),v.end(),[](char c){ return c>='0' && c<='9'; });
            const int32_t paginas=numerico ? int32_t(std::stol(v)) : -1;
            if(o.lote_kv_paginas>=0 || paginas<0 || (paginas>0 && paginas<256) || paginas>262143)
                throw std::runtime_error("lote_kv_paginas accepts only 0 (legacy) or an integer from 256 to 262143, once");
            o.lote_kv_paginas=paginas;
        }
        else if(k=="kv_cache") {
            if(o.kv_cache_explicito || (v!="bf16" && v!="fp8"))
                throw std::runtime_error("kv_cache accepts only bf16 or fp8, once");
            o.kv_cache=v;
            o.kv_cache_explicito=true;
        }
        else if(k=="yarn_fator") {
            o.yarn_fator=std::stod(v);
            if(!(o.yarn_fator>=1.0 && o.yarn_fator<=16.0))
                throw std::runtime_error("yarn_fator must be between 1.0 and 16.0");
        }
        else if(k=="lote_estacionamento_sozinha") {
            const bool numerico=!v.empty() && v.size()<=4 && std::all_of(v.begin(),v.end(),[](char c){ return c>='0' && c<='9'; });
            const uint32_t bancos=numerico ? uint32_t(std::stoul(v)) : 0u;
            if(o.lote_estacionamento_sozinha || bancos<1 || bancos>4096)
                throw std::runtime_error("lote_estacionamento_sozinha accepts only an integer from 1 to 4096, once");
            o.lote_estacionamento_sozinha=bancos;
        }
        else if(k=="imagem_linhas_max") {
            const bool numerico=!v.empty() && v.size()<=6 && std::all_of(v.begin(),v.end(),[](char c){ return c>='0' && c<='9'; });
            const uint32_t linhas=numerico ? uint32_t(std::stoul(v)) : 0u;
            if(o.imagem_linhas_max || linhas<1 || linhas>262144)
                throw std::runtime_error("imagem_linhas_max accepts only an integer from 1 to 262144, once");
            o.imagem_linhas_max=linhas;
        }
        else if(k=="torre_visao") {
            if(!o.torre_visao.empty() || v.empty())
                throw std::runtime_error("torre_visao accepts only a non-empty shard path, once");
            o.torre_visao=v;
        }
        else if(k=="despejo_residuo_prefill") {
            if(!o.despejo_residuo_prefill.empty() || v.empty())
                throw std::runtime_error("despejo_residuo_prefill requires a non-empty directory, once");
            o.despejo_residuo_prefill=v;
        }
        else if(k=="prefill_estacionamento_bancos") {
            const bool numerico=!v.empty() && v.size()<=4 && std::all_of(v.begin(),v.end(),[](char c){ return c>='0' && c<='9'; });
            const uint32_t bancos=numerico ? uint32_t(std::stoul(v)) : UINT32_MAX;
            if(o.prefill_estacionamento_bancos!=UINT32_MAX || bancos>4096)
                throw std::runtime_error("prefill_estacionamento_bancos accepts only an integer from 0 to 4096, once");
            o.prefill_estacionamento_bancos=bancos;
        }
        // Compatibilidade de manifestos de produção: flags históricas já consolidadas sempre ligadas (ou removidas) no motor.
        else if((k=="prefill_publicacao_engram" && v=="fluxo") ||
                (k=="prefill_M8B" && v=="sim") ||
                (k=="prefill_tokens" && v=="fixados") ||
                (k=="prefill_zeragem" && v=="apos_entrada_camada0") ||
                (k=="prefill_engram_inicio" && v=="antes_ligacao") ||
                (k=="prefill_ligacao" && v=="reaproveitada") ||
                (k=="prefill_misturador_final" && v=="ultimo_ladrilho") ||
                (k=="prefill_fusoes" && v=="todos_blocos") ||
                (k=="lote_subconjuntos" && v=="j2j3") ||
                (k=="lote_zeragem" && v=="alcance") ||
                (k=="engram_nan_verificacao" && v=="passo_u64") ||
                ((k=="lote_redraft_fundido" || k=="lote_entradas_ampliadas" || k=="lote_verify_entradas_contiguas" ||
                  k=="lote_verify_m16" || k=="lote_draft_m16" || k=="lote_verify_m16_b1" || k=="lote_lookup_draft" ||
                  k=="lote_adaptativo_b1" || k=="draft_prefill_bloco_staging_fixado" ||
                  k=="draft_selecao_texto_rapida" || k=="engram_leitor_direto" || k=="engram_pool_persistente" ||
                  k=="lote_dedupar_zeragem" || k=="lote_parser_bloco_direto") && v=="sim") ||
                ((k=="lote_drafts_juntos" || k=="lote_adaptativo_parada_baixa" || k=="draft_selecao_conferir" ||
                  k=="prefill_observar_host" || k=="prefill_carimbos_gpu" ||
                  k=="lote_conferir_zeragem_subida") && v=="nao")) {
            // Valor canônico fixo no motor definitivo; sem campo de runtime.
        }
        else if(k=="prefill_NPU_tokens") {
            if(o.prefill_NPU_tokens || (v!="2048" && v!="4096" && v!="8192" && v!="16384" && v!="32768"))
                throw std::runtime_error("prefill_NPU_tokens requires an exact total of 2048/4096/8192/16384/32768, once");
            o.prefill_NPU_tokens=uint32_t(std::stoul(v));
        }
        else if(k=="perfil_prefill") o.perfil_prefill=v;
        else if(k=="sonda_NPU_GPU") o.sonda_NPU_GPU=v;
        else if(k=="prefill_preparo_B") {
            if(!o.prefill_preparo_B.empty() || (v!="antecipado" && v!="antecipado_faixa_apos_X"))
                throw std::runtime_error("prefill_preparo_B accepts only antecipado|antecipado_faixa_apos_X, once");
            o.prefill_preparo_B=v;
        }
        else if(k=="diagnostico_prefill_MOE") o.diagnostico_prefill_MOE=v;
        else if(k=="perfil_395") { if(v!="desligado") throw std::runtime_error("perfil_395 was removed in the pruning"); }
        else if(k=="prefill_blocos") o.prefill_blocos=uint32_t(std::stoul(v));
        else if(k=="quente_linhas") o.quente_linhas=std::stoull(v);
        else if(k=="despejo") o.despejo=v; else if(k=="despejar") o.despejar=v;
        else if(k=="despejo_posicoes") {
            const auto h=v.find('-');
            if(h==std::string::npos) throw std::runtime_error("despejo_posicoes=<from>-<to>");
            o.despejo_de=int32_t(std::stol(v.substr(0,h)));o.despejo_ate=int32_t(std::stol(v.substr(h+1)));
        }
        else throw std::runtime_error("unknown option: "+k);
    }
    if(!o.serve_lote)
        throw std::runtime_error("native execution requires modo=serve with serve_lote=<1..4>");
    const bool temCamadasNPU=o.prefill_NPU_camadas_explicitas || o.prefill_NPU_camadas_entrada_explicitas ||
        o.prefill_NPU_camadas_saida_explicitas;
    const bool NPUDensaValida=!o.prefill_NPU.empty() && o.prefill_NPU.find("moe")==std::string::npos &&
        temCamadasNPU && !o.prefill_NPU_diretorio.empty();
    if((!o.despejo.empty() || !o.despejar.empty()) && (o.modo!="serve" || o.despejo.empty() || o.despejar.empty()))
        throw std::runtime_error("despejo=<dir> and despejar=<nomes> go together and belong to modo=serve");
    if(o.prefill_grande && (o.modo!="serve" || o.so_carga || o.lote!=1 || o.prefill_grande>32768 ||
       o.prefill_grande>o.contexto || !o.prefill_blocos || o.prefill_blocos>4096))
        throw std::runtime_error("prefill_grande requires serve B1, capacity 1..32768 within the context and grid 1..4096");
    if(!o.despejo_residuo_prefill.empty() && !o.prefill_grande)
        throw std::runtime_error("despejo_residuo_prefill requires prefill_grande");
    // Rota M8B sempre ativa na produção de texto/lote (sem perfil, diagnóstico MoE ou prefill congelado).
    const bool m8bPermitido=(o.modo=="serve" && o.prefill_grande==2048 && (texto_interativo(o) || o.serve_lote) &&
        o.perfil_prefill=="desligado" && o.diagnostico_prefill_MOE=="desligado" &&
        o.prefill_lote.empty() && !o.prefill_total_tokens);
    if(o.prefill_pedaco_M8B && (!m8bPermitido || o.prefill_pedaco_M8B>o.contexto))
        throw std::runtime_error("prefill_pedaco_M8B requires a text/batch M2048 serve without diagnostics and a chunk within the context");
    if(m8bPermitido) {
#if defined(_WIN32) || defined(MK395_COM_NPU_E3)
        if(!o.prefill_NPU.empty() && politica_prefill_E3(o).cedidos[size_t(prefill_grande::npu::OperadorPrefillE3::MOE)])
            throw std::runtime_error("M8B rejects MoE handed to the NPU: the N-row MoE has no E3 artifact");
#else
        if(!o.prefill_NPU.empty())
            throw std::runtime_error("prefill_NPU unavailable in this build without XRT/NPU; use the GPU_declarada route (--no-npu)");
#endif
        if(o.prefill_sessao_aberta || o.serve_lote) o.prefill_M8B_maximo=o.prefill_pedaco_M8B;
        for(const uint32_t total:o.prefill_prompt_tokens) {
            const uint32_t prefixo=prefixo_grande_texto(total);
            if(prefixo>2048)
                o.prefill_M8B_maximo=std::max(o.prefill_M8B_maximo,
                    o.prefill_pedaco_M8B ? std::min(o.prefill_pedaco_M8B,prefixo) : prefixo);
        }
    }
    const bool contextoLoteValido = (o.contexto==32768 || o.contexto==65536 || o.contexto==131072 ||
                                     o.contexto==262144 || o.contexto==524288 ||
                                     o.contexto==prefill_recorrencias::CONTEXTO_MAXIMO_BLOCOS);
    const bool NPULoteExato=NPUDensaValida && o.sonda_NPU_GPU=="desligado";
    if(o.serve_lote==4 && (!contextoLoteValido ||
                          (o.prefill_NPU.empty() ? !o.prefill_NPU_diretorio.empty() : !NPULoteExato)))
        throw std::runtime_error("serve_lote=4 requires contexto 32768..1048576 and the GPU route without NPU inputs or the E3 NPU route");
    // Contexto por vaga 32768..1048576; S de 1 a 100000000.
    if(o.modo!="serve" || o.so_carga || o.lote!=1 ||
       o.prefill_grande!=2048 ||
       !contextoLoteValido ||
       !o.quente_linhas || o.quente_linhas>100000000 || o.draft_cabeca!="inteira" ||
       (!o.prefill_NPU.empty() && !NPULoteExato) || !o.prefill_prompt_tokens.empty() || o.prefill_continuacao_GPU || !o.pedidos.empty() ||
       !o.prefill_lote.empty() ||
       o.prefill_total_explicito || o.prefill_NPU_tokens || o.perfil_prefill!="desligado" ||
       o.diagnostico_prefill_MOE!="desligado" || !o.despejo.empty() ||
       !o.despejo_residuo_prefill.empty() || o.series ||
       o.prefill_sessao_aberta || !o.prefill_prefixo_reaproveitado.empty() || o.prefill_prefixo_sessao)
        throw std::runtime_error("serve_lote requires the production MTP serve (prefill_grande=2048, contexto 32768..1048576, S from 1 to 100000000, full head), the declared GPU route or the E3 NPU route, prompts through the protocol; without diagnostics, dump, profiling, proof, replay, open session or a single-slot prefix");
    if(o.lote_prefixo_vaga && !o.serve_lote)
        throw std::runtime_error("lote_prefixo_reaproveitado=vaga requires serve_lote");
    if(o.lote_radix_slots>=0 && (!o.serve_lote || !o.lote_prefixo_vaga))
        throw std::runtime_error("lote_radix_slots requires serve_lote with lote_prefixo_reaproveitado=vaga");
    if(o.lote_kv_paginas>=0 && !o.serve_lote)
        throw std::runtime_error("lote_kv_paginas requires serve_lote");
    if(o.kv_cache=="fp8" && !o.serve_lote)
        throw std::runtime_error("kv_cache=fp8 requires serve_lote");
    if(o.kv_cache=="fp8" && o.lote_kv_paginas==0)
        throw std::runtime_error("kv_cache=fp8 requires a shared KV page pool (not compatible with lote_kv_paginas=0)");
    if(o.lote_kv_paginas>0 && uint64_t(o.lote_kv_paginas)*16ull<uint64_t(o.contexto))
        throw std::runtime_error("lote_kv_paginas must hold at least one full slot context (" +
                                 std::to_string(o.contexto) + " tokens = " + std::to_string(o.contexto / 16u) +
                                 " pages)");
    if(o.lote_estacionamento_sozinha && !o.serve_lote)
        throw std::runtime_error("lote_estacionamento_sozinha requires serve_lote");
    {
        bool env_delta_def=false;
        const bool env_delta_val=host_win::delta_e8m0_ambiente_opcional(env_delta_def);
        if(!o.mxfp4_delta_e8m0_explicito && env_delta_def && o.serve_lote) {
            o.mxfp4_delta_e8m0=env_delta_val;
        }
    }
    if(o.mxfp4_delta_e8m0 && !o.serve_lote)
        throw std::runtime_error("mxfp4_delta_e8m0=sim requires serve_lote");
    if(o.mxfp4_delta_e8m0 && o.prefill_NPU.find("moe")!=std::string::npos)
        throw std::runtime_error("mxfp4_delta_e8m0=sim is incompatible with handing MoE to the E3 NPU");
    if(o.imagem_linhas_max && !o.serve_lote)
        throw std::runtime_error("imagem_linhas_max requires serve_lote");
    if(!o.serve_lote)
        throw std::runtime_error("native execution requires modo=serve with serve_lote=<1..4>");
    if(!o.torre_visao.empty() && !o.imagem_linhas_max)
        throw std::runtime_error("torre_visao requires imagem_linhas_max (the tower only serves the `pixels` source of imagem lines)");
    if(o.prefill_total_tokens) {
        if(o.modo!="serve" || o.so_carga || o.lote!=1 || o.prefill_grande!=2048 ||
           !o.despejo.empty() ||
           o.perfil_prefill!="desligado" || o.diagnostico_prefill_MOE!="desligado" ||
           o.series)
            throw std::runtime_error("prefill total requires a simple B1 M2048 serve, without dumps/profiling/series/proofs");
        if(o.prefill_NPU.empty()) {
            if(temCamadasNPU || o.prefill_NPU_tokens ||
               !o.prefill_NPU_diretorio.empty())
                throw std::runtime_error("GPU-only control does not admit NPU options");
        } else if(o.prefill_NPU_tokens!=o.prefill_total_tokens)
            throw std::runtime_error("NPU control requires an explicit prefill_NPU_tokens equal to prefill_total_tokens");
    }
    if((temCamadasNPU || o.prefill_NPU_tokens) && o.prefill_NPU.empty())
        throw std::runtime_error("prefill_NPU_camadas/tokens require operators in prefill_NPU");
    if(!o.prefill_NPU.empty()) {
        if(!o.prefill_grande || o.prefill_NPU_diretorio.empty())
            throw std::runtime_error("prefill_NPU requires prefill_grande and the E3 artifacts directory");
#if defined(_WIN32) || defined(MK395_COM_NPU_E3)
        (void)prefill_grande::npu::validar_politica_E3(politica_prefill_E3(o),o.prefill_grande);
#else
        throw std::runtime_error("prefill_NPU unavailable in this build without XRT/NPU; use the GPU_declarada route (--no-npu)");
#endif
    }
    if(o.sonda_NPU_GPU!="desligado" && o.sonda_NPU_GPU!="primeiro_comando")
        throw std::runtime_error("sonda_NPU_GPU requires desligado|primeiro_comando");
    if(o.sonda_NPU_GPU=="primeiro_comando" &&
       (o.prefill_NPU.empty() || o.prefill_grande!=2048 || o.perfil_prefill!="desligado" ||
        o.diagnostico_prefill_MOE!="desligado" || o.series ||
        !o.despejo.empty() || !o.amostra.empty()))
        throw std::runtime_error("sonda_NPU_GPU requires an admitted E3 M2048 and all other diagnostics off");
    if(!o.prefill_preparo_B.empty()) {
        if(o.prefill_NPU.empty()) throw std::runtime_error("prefill_preparo_B requires a dense E3 handed over in prefill_NPU");
#if defined(_WIN32) || defined(MK395_COM_NPU_E3)
        namespace npu=prefill_grande::npu;
        const auto politica=politica_prefill_E3(o);
        if(!politica.cedidos[size_t(npu::OperadorPrefillE3::DENSA_ENTRADA)] &&
           !politica.cedidos[size_t(npu::OperadorPrefillE3::DENSA_SAIDA)])
            throw std::runtime_error("prefill_preparo_B requires a dense E3 handed over (prefill_NPU with entrada or saida)");
#else
        throw std::runtime_error("prefill_preparo_B unavailable in this build without XRT/NPU");
#endif
    }
    if(o.prefill_CPU_modo!="serial" && o.prefill_CPU_modo!="antecipado")
        throw std::runtime_error("prefill_CPU_modo=serial|antecipado");
    if(o.perfil_prefill!="desligado" && o.perfil_prefill!="etapas" && o.perfil_prefill!="reserva" &&
       o.perfil_prefill!="registros" && o.perfil_prefill!="registros_sem_temporizacao" &&
       o.perfil_prefill!="registros_faixa_previa" && o.perfil_prefill!="etapas_amostradas" &&
       o.perfil_prefill!="etapas_amostradas_HOST_E3" && o.perfil_prefill!="subetapas_amostradas_HOST_E3")
        throw std::runtime_error("perfil_prefill=desligado|etapas|etapas_amostradas|etapas_amostradas_HOST_E3|subetapas_amostradas_HOST_E3|reserva|registros|registros_sem_temporizacao|registros_faixa_previa");
    if(o.perfil_prefill!="desligado" && !o.prefill_grande)
        throw std::runtime_error("perfil_prefill=etapas|etapas_amostradas|etapas_amostradas_HOST_E3|subetapas_amostradas_HOST_E3|reserva|registros|registros_sem_temporizacao|registros_faixa_previa requires the external prefill_grande route");
    if((o.perfil_prefill=="etapas_amostradas_HOST_E3" || o.perfil_prefill=="subetapas_amostradas_HOST_E3") && (o.prefill_NPU.empty() || o.prefill_NPU_tokens!=4096))
        throw std::runtime_error("HOST E3 telemetry requires the explicit 4096 intervention with E3 receipts");
    if(o.diagnostico_prefill_MOE!="desligado" && o.diagnostico_prefill_MOE!="primeira_rota" &&
       o.diagnostico_prefill_MOE!="HC_camada3" && o.diagnostico_prefill_MOE!="norma_HC_camada3" &&
       o.diagnostico_prefill_MOE!="projecao_QSA_HC_camada3" && o.diagnostico_prefill_MOE!="publicacao_local_QSA_HC_camada3" &&
       o.diagnostico_prefill_MOE!="fontes_combinar_QSA_HC_camada3" && o.diagnostico_prefill_MOE!="produtores_QSA_HC_camada3" &&
       o.diagnostico_prefill_MOE!="HC_atencao_produtores_QSA_camada3" && o.diagnostico_prefill_MOE!="HC_baixo_publicacao_camada3")
        throw std::runtime_error("diagnostico_prefill_MOE=desligado|primeira_rota|HC_camada3|norma_HC_camada3|projecao_QSA_HC_camada3|publicacao_local_QSA_HC_camada3|fontes_combinar_QSA_HC_camada3|produtores_QSA_HC_camada3|HC_atencao_produtores_QSA_camada3|HC_baixo_publicacao_camada3");
    if(o.diagnostico_prefill_MOE=="HC_camada3" && o.prefill_grande!=2048)
        throw std::runtime_error("HC_camada3 requires the prefill_grande2048 reservation and observes all tokens of the block");
    if(o.diagnostico_prefill_MOE=="norma_HC_camada3" && o.prefill_grande!=2048)
        throw std::runtime_error("norma_HC_camada3 requires the prefill_grande2048 reservation and observes all tokens of the block");
    if(o.diagnostico_prefill_MOE=="projecao_QSA_HC_camada3" && o.prefill_grande!=2048)
        throw std::runtime_error("projecao_QSA_HC_camada3 requires the prefill_grande2048 reservation and observes all tokens of the block");
    if(o.diagnostico_prefill_MOE=="HC_baixo_publicacao_camada3" && o.prefill_grande!=2048)
        throw std::runtime_error("HC_baixo_publicacao_camada3 requires reserva2048; publisher only camada3/p0/M2048");
    if(o.diagnostico_prefill_MOE=="HC_atencao_produtores_QSA_camada3" && o.prefill_grande!=2048)
        throw std::runtime_error("HC_atencao_produtores_QSA_camada3 requires reserva2048 and scope camada3/p0/M2048");
    if(o.diagnostico_prefill_MOE=="produtores_QSA_HC_camada3" && o.prefill_grande!=2048)
        throw std::runtime_error("produtores_QSA_HC_camada3 requires reserva2048; new boundaries only camada3/p0/M2048/janela64/partes9/tilesPorParte16");
    if(o.diagnostico_prefill_MOE=="fontes_combinar_QSA_HC_camada3" && o.prefill_grande!=2048)
        throw std::runtime_error("fontes_combinar_QSA_HC_camada3 requires M2048/janela64/tilesPorParte16/partes9");
    if(o.diagnostico_prefill_MOE=="publicacao_local_QSA_HC_camada3" && o.prefill_grande!=2048)
        throw std::runtime_error("publicacao_local_QSA_HC_camada3 requires the prefill_grande2048 reservation and observes all tokens/heads");
    if(o.diagnostico_prefill_MOE!="desligado" && o.perfil_prefill!="etapas" &&
       o.perfil_prefill!="etapas_amostradas_HOST_E3" && o.perfil_prefill!="subetapas_amostradas_HOST_E3")
        throw std::runtime_error("first-route-per-class diagnostic requires etapas, etapas_amostradas_HOST_E3 or subetapas_amostradas_HOST_E3 and its strong guard");
    if(o.draft_cabeca!="inteira")
        throw std::runtime_error("draft_cabeca=inteira");
    if(o.draft_selecao_texto && o.draft_selecao.empty())
        throw std::runtime_error("draft_selecao_texto=sim requires draft_selecao");
    if(!o.draft_prefill_formas.empty() && !o.prefill_grande)
        throw std::runtime_error("draft_prefill_formas requires prefill_grande");
    if(o.quente_linhas && o.modo!="serve") throw std::runtime_error("quente_linhas belongs to modo=serve");
    if(o.modo=="serve" && (o.bancos!="completo" || !o.carregar))
        throw std::runtime_error("modo=serve requires bancos=completo and carregar=1");
    if(!o.pedidos.empty() && (o.modo!="serve" || o.so_carga))
        throw std::runtime_error("pedidos=<arquivo> requires modo=serve with programa (without so_carga)");
    if(o.so_carga && o.modo!="serve") throw std::runtime_error("so_carga=1 belongs to modo=serve");
    if(o.series && (o.modo!="serve" || o.so_carga)) throw std::runtime_error("series=1 belongs to modo=serve with programa");
    if(o.modo!="producao" && o.modo!="programa" && o.modo!="serve")
        throw std::runtime_error("modo=producao|programa|serve (got "+o.modo+")");
    if(o.bancos!="completo" && o.bancos!="estado") throw std::runtime_error("bancos=completo|estado");
    if(!o.execucoes) throw std::runtime_error("execucoes >= 1");
    if(o.pesos.empty()) throw std::runtime_error("pesos=<dir> is required");
    if(o.cabecalhos.empty()) o.cabecalhos=o.pesos;
    if(o.config.empty()) o.config=(std::filesystem::path(o.pesos)/"config.json").string();
    if(o.prefill_total_tokens || o.prefill_NPU_tokens)
        o.protocoloPrefill=preparar_protocolo_prefill(o,ler_config(o.config)["vocab_size"].inteiro());
    return o;
}

/** Estatística de uma série de tempos. */
struct Serie {
    std::vector<double> v;
    /**
     * Resumo min/mediana/max.
     *
     * @param unidade sufixo
     * @return std::string "min=.. mediana=.. max=.."
     * @llmdoc Resume somente amostras já registradas; não produz medição nem estimativa.
     */
    std::string resumo(const char* unidade) const {
        if(v.empty()) return "sem_amostras";
        auto w=v;std::sort(w.begin(),w.end());
        char b[160];std::snprintf(b,sizeof b,"min=%.3f%s mediana=%.3f%s max=%.3f%s n=%zu",w.front(),unidade,
                                  w[w.size()/2],unidade,w.back(),unidade,w.size());
        return b;
    }
};

/** Estado do host do serve: sessão, bancos de peso, descritores próprios e os donos dos recursos do prefill. */
struct Host {
    void* s=nullptr;
    std::vector<Banco> bancos;
    std::vector<void*> proprios;  // buffers auxiliares fora da sessão (hipMalloc, ex.: origem zerada D2D)
    std::shared_ptr<void> dono;  ///< sessão HIP inteira, com deleter mk_destruir e leases reais
    prefill_grande::npu::DonoHOSTPrefillE3 donoE3;  ///< vivo no executar_motor e nos catches antes de liberar qualquer recurso
    std::shared_ptr<prefill_grande::PerfilEtapasPrefill> perfilPrefill;  ///< dono forte vivo também nos catches do executar_motor
    std::unique_ptr<moe_grande::DonoHOSTHCAtencao> donoHCAtencao;  ///< heap estável pré-Engram vivo nos catches
    std::unique_ptr<moe_grande::DonoHOSTPublicacaoHCAtencao> donoPublicacaoHCAtencao;  ///< destrói antes do pai516
    bool reciboE3Emitido=false;  ///< fechamento pode ser consultado no serve e no executar_motor; emite um único recibo
    bool trocaRecusada=false;  ///< a primeira linha da troca foi recusada (`recusado`): o fechamento E3 exige zero comandos
    uint32_t requisicoesLoteE3=0;  ///< zero conserva recibos legados; só lote explicita fechamento global
    bool sessaoAbertaE3=false;  ///< prefill_sessao=aberta: recibo SESSAO, plano acumulado (zero comandos admitido)
    uint32_t opsPorBlocoE3=1;   ///< operações densas NPU cedidas por bloco M2048 (Onda 4C)
    std::string camadasReciboE3="0";  ///< descrição da(s) camada(s) cedida(s) para os recibos de fechamento E3
    std::string operadorReciboE3="entrada_GDN";  ///< descrição do(s) operador(es) cedido(s) para os recibos E3

    /**
     * Aloca um buffer auxiliar do host no device fora da sessão (ex.: origem zerada da abertura).
     *
     * @param dados bytes
     * @param bytes tamanho (zerado se dados == nullptr)
     * @return uint64_t endereço device alinhado a 256
     * @throws std::runtime_error: falha de hipMalloc/hipMemcpy
     * @llmdoc Registra o ponteiro em proprios antes de publicar o conteúdo; ~Host só
     *   libera depois da fronteira E3, nunca por encerramento do processo como fence.
     */
    uint64_t copiar(const void* dados,size_t bytes) {
        void* p=nullptr;
        HIPW(hipMalloc(&p,std::max<size_t>(bytes,256)));
        proprios.push_back(p);
        if(dados) HIPW(hipMemcpy(p,dados,bytes,hipMemcpyHostToDevice)); else HIPW(hipMemset(p,0,std::max<size_t>(bytes,256)));
        return reinterpret_cast<uint64_t>(p);
    }
    /** Libera descritores próprios somente depois de passar a fronteira E3.
     * @return void
     * @throws Nenhuma no protocolo; retençãofatal não retorna com pendência.
     * @llmdoc OwnerHOST516 é retido antes de perfil, E3 e hipFree; pendência HIP
     *   do perfil também barra a própria entrada na liberação. Saída do SO nunca é fence. A espera do dono E3 aqui
     *   fica sem prazo: com plug E3, os caminhos do serve passam antes por um fechamento com prazo
     *   (encerrar_E3_com_prazo no concluir_E3_HOST ou nos catches do executar_motor), que solta o plug ao voltar ou sai com o
     *   código 70; sem plug, não há o que esperar. */
    ~Host() {
        if(donoHCAtencao) donoHCAtencao->reter_se_pendente();
        if(perfilPrefill) perfilPrefill->reter_se_pendente();
        (void)donoE3.encerrar_e_aguardar();
        for(void* p:proprios) (void)hipFree(p);
    }
};

/** Fronteira local declarada depois dos recursos do lote ou da invocação textual, com a espera do dono E3 limitada
 * a PRAZO_FRONTEIRA_E3 (fronteira_prefill_E3.h).
 * @llmdoc Registram a falha o lote com a NPU (servir_mtp_lote) e o serve textual (servir_mtp); a fronteira das provas de
 *   prefill_lote e prefill_prompt_tokens do servir não tem catch próprio e, no prazo esgotado, sai com
 *   `falha_original="nao_registrada"`. */
using FronteiraLotePrefill=FronteiraLotePrefillT<prefill_grande::npu::DonoHOSTPrefillE3>;

/**
 * FALHA-E3-DPU: publica no stderr a exceção que vai desenrolar o laço do serve, antes dos destrutores locais.
 * @param origem rótulo do laço que lançou (`texto` ou `rodar` no servir_mtp, `lote` no servir_mtp_lote)
 * @param falha exceção capturada
 * @return void
 * @throws Nenhuma: falha da própria publicação é engolida, para não substituir a causa que vai ser relançada
 * @llmdoc No serve textual (servir_mtp) e no lote com a NPU (servir_mtp_lote) a FronteiraLotePrefill é destruída
 *   durante o desenrolar e espera o dono E3 (com prazo, FronteiraLotePrefill); sem a NPU, o lote não tem fronteira, e o
 *   desenrolar passa pelos destrutores do serve, dos laços, do coordenador (threads das vagas) e dos executores antes
 *   dos catches do executar_motor. Esta linha `FALHA-SERVE-HOST` leva a causa e o carimbo de parede antes disso. Não chama HIP, não
 *   mede memória (marcar_memoria_troca sincroniza o dispositivo) e não muda a ordem.
 */
void relatar_falha_serve_HOST(const char* origem,std::exception_ptr falha) noexcept {
    try {
        std::fprintf(stderr,"FALHA-SERVE-HOST origem=%s %s erro=\"%s\"\n",origem,carimbo_parede_HOST().c_str(),
                     descrever_falha_HOST(falha).c_str());
        std::fflush(stderr);
    } catch(...) {}
}

/**
 * Liga a pendência HIP ao gate fatal do dono HOST que já existe fora do try.
 * @param contexto endereço real de Host, vivo no executar_motor e nos catches
 * @return void não retorna enquanto a pendência não tem cerca normal
 * @llmdoc Não depende de run XRT ou lista de capacidades do provider. Preserva
 *   sessão, bancos, descritores e coordenador antes de qualquer destrutor pai;
 *   não chama encerrar/free, não cria nova sync e não altera o caminho normal.
 */
void reter_prefill_pendente_HOST(void* contexto) {
    auto& h=*static_cast<Host*>(contexto);
    h.donoE3.reter_prefill_pendente(h.dono);
}

/**
 * Fecha a rota E3 antes de qualquer relato de sucesso ou liberação do HOST.
 * @param h dono real conservado no executar_motor
 * @return void somente sem capacidades vivas e sem falha registrada
 * @throws std::exception causa original preservada ou impedimento já liberado
 * @llmdoc Consulta a sonda GPU opt-in apenas neste término normal, antes de
 *   destruir E3 e depois das provas de consumo HIP/join do plano. Conserva a
 *   primeira exceção diagnóstica, fecha pelo caminho existente e relata falhas
 *   adicionais do fechamento separadamente antes de propagá-la. Fatal espera na
 *   variável de condição até PRAZO_FRONTEIRA_E3 (20 s, encerrar_E3_com_prazo) e, com o impedimento de pé, publica
 *   `FALHA-FRONTEIRA-E3 origem=concluir_E3_HOST` e encerra o processo com o código 70; não é curado por retorno
 *   do executar_motor. Mesmo depois de liberar uma retenção, o episódio impede FIM ok.
 *   Com h.trocaRecusada (primeira linha respondida `recusado`), o término válido é o oposto do normal: DESTRUIDA
 *   com plano previsto, commandID 0, nenhum comando consumido e ERT ainda NEW (recibo `RESULTADO NPU RECUSA`), e o
 *   perfil prefill opt-in tem de estar sem bloco iniciado; qualquer comando submetido continua sendo erro.
 *   Com h.sessaoAbertaE3 (prefill_sessao=aberta) o recibo é `RESULTADO NPU SESSAO`, com o plano acumulado dos
 *   cabeçalhos; uma sessão sem nenhum prefixo NPU (só prompts menores que 2048, ou nenhuma requisição) tem plano de
 *   zero comandos, aceito só com commandID 0 e nada consumido. A sessão nunca marca h.trocaRecusada: a recusa dela é
 *   por requisição e já devolveu a capacidade.
 */
void concluir_E3_HOST(Host& h) {
    std::exception_ptr falha_diagnostica;
    try { h.donoE3.coletar_sonda_GPU_normal(); }
    catch(...) { falha_diagnostica=std::current_exception(); }
    /** Relata uma falha sem substituir a primeira exceção conservada.
     * @param etapa origem da falha adicional
     * @param falha exceção efetivamente capturada
     * @return void
     * @throws nenhuma Não propaga as exceções capturadas.
     * @llmdoc Só descreve diagnóstico HOST; não espera, libera ou concede fence. */
    const auto relatar_falha=[](const char* etapa,std::exception_ptr falha) {
        if(!falha) return;
        try { std::rethrow_exception(falha); }
        catch(const std::exception& erro) {
            std::fprintf(stderr,"RESULTADO HOST E3 etapa=%s erro=\"%s\"\n",etapa,erro.what());
        } catch(...) {
            std::fprintf(stderr,"RESULTADO HOST E3 etapa=%s erro=excecao_nao_padrao\n",etapa);
        }
    };
    prefill_grande::npu::ResultadoHOSTPrefillE3 resultado;
    try {
        // A mesma espera do dono E3 que a fronteira limita (achado A2 do review de 04/12/2026): prazo esgotado com o
        // dono impedido publica `FALHA-FRONTEIRA-E3 origem=concluir_E3_HOST` e sai com o código 70.
        const auto fechado=encerrar_E3_com_prazo(h.donoE3,"concluir_E3_HOST",falha_diagnostica,&std::_Exit);
        if(!fechado) throw std::logic_error("the E3 owner's deadline exit returned in concluir_E3_HOST");
        resultado=*fechado;
    } catch(...) {
        const auto falha_fechamento=std::current_exception();
        std::fprintf(stderr,"RESULTADO HOST E3 fechamento=erro destruicao_nao_confirmada=sim\n");
        relatar_falha("fechamento",falha_fechamento);
        if(falha_diagnostica) std::rethrow_exception(falha_diagnostica);
        std::rethrow_exception(falha_fechamento);
    }
#if defined(_WIN32) || defined(MK395_COM_NPU_E3)
    if(resultado.ultimo_termino) {
        const auto desfecho=resultado.ultimo_termino->desfecho;
        const char* nome=desfecho==cadeia_NPU_E3::DesfechoFechamentoE3::DESTRUIDA ? "DESTRUIDA" :
            desfecho==cadeia_NPU_E3::DesfechoFechamentoE3::FALHA_LIBERACAO ? "FALHA_LIBERACAO" : "RETIDA_COM_USUARIO";
        std::fprintf(stderr,"RESULTADO HOST E3 fechamento=%s capacidades_retidas=%zu fatais=%zu diagnostico_incompleto=%u houve_impedimento=%u falha_diagnostica=%u\n",
            nome,resultado.capacidades_retidas,resultado.fatais,unsigned(resultado.diagnostico_incompleto),
            unsigned(resultado.houve_impedimento),unsigned(bool(falha_diagnostica)));
        const auto adicional=resultado.ultimo_termino->resultado.falha_diagnostico;
        if(adicional && adicional!=falha_diagnostica) relatar_falha("fechamento_diagnostico",adicional);
    }
#endif
    if(resultado.falha && resultado.falha!=falha_diagnostica) relatar_falha("fechamento",resultado.falha);
    if(falha_diagnostica) std::rethrow_exception(falha_diagnostica);
    if(resultado.falha) std::rethrow_exception(resultado.falha);
    if(resultado.impedimento || resultado.houve_impedimento || resultado.diagnostico_incompleto ||
       resultado.capacidades_retidas || resultado.fatais)
        throw std::runtime_error("E3 route was blocked: invalid prefill session");
#if defined(_WIN32) || defined(MK395_COM_NPU_E3)
    if(resultado.ultimo_termino && !h.reciboE3Emitido && h.trocaRecusada) {
        // Recusa limpa: a sessão E3 foi montada antes da primeira linha e nenhum comando NPU foi submetido.
        const auto& termino=*resultado.ultimo_termino;
        if(termino.resultado.falha_diagnostico) std::rethrow_exception(termino.resultado.falha_diagnostico);
        if(termino.desfecho!=cadeia_NPU_E3::DesfechoFechamentoE3::DESTRUIDA ||
           !termino.resultado.comandos_previstos ||
           termino.resultado.identidade_comando ||
           termino.resultado.comandos_consumidos ||
           termino.resultado.estado_ERT!=ERT_CMD_STATE_NEW)
            throw std::runtime_error("exchange refused with a submitted E3 command or a close state other than DESTRUIDA");
        std::fprintf(stderr,"RESULTADO NPU RECUSA comandos_previstos=%llu comandos_consumidos=0 commandID=0 estado_ERT=NEW fechamento=DESTRUIDA capacidades_retidas=%zu fatais=%zu diagnostico_incompleto=%u\n",
            (unsigned long long)termino.resultado.comandos_previstos,resultado.capacidades_retidas,resultado.fatais,
            unsigned(resultado.diagnostico_incompleto));
        std::fflush(stderr);
        h.reciboE3Emitido=true;
    }
    if(resultado.ultimo_termino && !h.reciboE3Emitido && h.sessaoAbertaE3) {
        const auto& termino=*resultado.ultimo_termino;
        if(termino.resultado.falha_diagnostico) std::rethrow_exception(termino.resultado.falha_diagnostico);
        // Sessão sem nenhum prefixo NPU: plano vazio é legítimo, desde que nada tenha sido submetido nem consumido.
        const bool semComando=!termino.resultado.comandos_previstos;
        if(termino.desfecho!=cadeia_NPU_E3::DesfechoFechamentoE3::DESTRUIDA ||
           (semComando ? (termino.resultado.identidade_comando || termino.resultado.comandos_consumidos) :
            (termino.resultado.identidade_comando!=termino.resultado.comandos_previstos ||
             termino.resultado.comandos_consumidos!=termino.resultado.comandos_previstos ||
             termino.resultado.estado_ERT!=ERT_CMD_STATE_COMPLETED)))
            throw std::runtime_error("E3 open session without an accumulated COMPLETED/consumed plan and a DESTRUIDA close");
        std::fprintf(stderr,"RESULTADO NPU SESSAO camada=%s operador=%s M=2048 ops_por_bloco=%u comandos_previstos=%llu comandos_consumidos=%llu commandID_final=%llu estado_ERT_codigo=%u fechamento=DESTRUIDA capacidades_retidas=%zu fatais=%zu diagnostico_incompleto=%u sincronizacoes_B=%llu\n",
            h.camadasReciboE3.c_str(),h.operadorReciboE3.c_str(),h.opsPorBlocoE3,
            (unsigned long long)termino.resultado.comandos_previstos,
            (unsigned long long)termino.resultado.comandos_consumidos,(unsigned long long)termino.resultado.identidade_comando,
            unsigned(termino.resultado.estado_ERT),resultado.capacidades_retidas,resultado.fatais,
            unsigned(resultado.diagnostico_incompleto),(unsigned long long)termino.resultado.sincronizacoes_B);
        std::fflush(stderr);
        h.reciboE3Emitido=true;
    }
    if(resultado.ultimo_termino && !h.reciboE3Emitido) {
        const auto& termino=*resultado.ultimo_termino;
        if(termino.resultado.falha_diagnostico) std::rethrow_exception(termino.resultado.falha_diagnostico);
        if(termino.desfecho!=cadeia_NPU_E3::DesfechoFechamentoE3::DESTRUIDA ||
           !termino.resultado.comandos_previstos ||
           termino.resultado.identidade_comando!=termino.resultado.comandos_previstos ||
           termino.resultado.comandos_consumidos!=termino.resultado.comandos_previstos ||
           termino.resultado.estado_ERT!=ERT_CMD_STATE_COMPLETED)
            throw std::runtime_error("E3 input without a whole COMPLETED/consumed plan and a DESTRUIDA close");
        const uint64_t ops=std::max<uint64_t>(1u,h.opsPorBlocoE3);
        const uint64_t blocosPrevistos=termino.resultado.comandos_previstos/ops;
        if(h.requisicoesLoteE3) {
            std::fprintf(stderr,"RESULTADO NPU LOTE requisicoes=%u camada=%s operador=%s M=2048 ops_por_bloco=%u comandos_previstos=%llu comandos_consumidos=%llu commandID_final=%llu estado_ERT=COMPLETED estado_ERT_codigo=%u fechamento=DESTRUIDA capacidades_retidas=%zu fatais=%zu diagnostico_incompleto=%u\n",
                h.requisicoesLoteE3,h.camadasReciboE3.c_str(),h.operadorReciboE3.c_str(),h.opsPorBlocoE3,
                (unsigned long long)termino.resultado.comandos_previstos,
                (unsigned long long)termino.resultado.comandos_consumidos,(unsigned long long)termino.resultado.identidade_comando,
                unsigned(termino.resultado.estado_ERT),resultado.capacidades_retidas,resultado.fatais,unsigned(resultado.diagnostico_incompleto));
        } else if(blocosPrevistos==1) {
            std::fprintf(stderr,"RESULTADO NPU NORMAL camada=%s operador=%s M=2048 p=0 ops_por_bloco=%u comandos_previstos=%llu commandID=%llu estado_ERT=COMPLETED estado_ERT_codigo=%u fechamento=DESTRUIDA capacidades_retidas=%zu fatais=%zu diagnostico_incompleto=%u sincronizacoes_B=%llu\n",
                h.camadasReciboE3.c_str(),h.operadorReciboE3.c_str(),h.opsPorBlocoE3,
                (unsigned long long)termino.resultado.comandos_previstos,
                (unsigned long long)termino.resultado.identidade_comando,unsigned(termino.resultado.estado_ERT),
                resultado.capacidades_retidas,resultado.fatais,unsigned(resultado.diagnostico_incompleto),
                (unsigned long long)termino.resultado.sincronizacoes_B);
        } else {
            std::fprintf(stderr,"RESULTADO NPU MULTIBLOCO camada=%s operador=%s M=2048 tokens=%llu ops_por_bloco=%u comandos_previstos=%llu comandos_consumidos=%llu commandID_final=%llu estado_ERT=COMPLETED estado_ERT_codigo=%u fechamento=DESTRUIDA capacidades_retidas=%zu fatais=%zu diagnostico_incompleto=%u sincronizacoes_B=%llu intervencao=sim numerica_longa=nao_inferida\n",
                h.camadasReciboE3.c_str(),h.operadorReciboE3.c_str(),
                (unsigned long long)(blocosPrevistos*2048),h.opsPorBlocoE3,
                (unsigned long long)termino.resultado.comandos_previstos,
                (unsigned long long)termino.resultado.comandos_consumidos,
                (unsigned long long)termino.resultado.identidade_comando,unsigned(termino.resultado.estado_ERT),
                resultado.capacidades_retidas,resultado.fatais,unsigned(resultado.diagnostico_incompleto),
                (unsigned long long)termino.resultado.sincronizacoes_B);
        }
        std::fflush(stderr);
        h.reciboE3Emitido=true;
    }
#endif
    if(h.perfilPrefill) {
        if(h.trocaRecusada) h.perfilPrefill->validar_sem_bloco();
        else h.perfilPrefill->validar();
    }
}

/**
 * Registra memória HIP bruta e reservas da sessão numa fronteira de inicialização.
 *
 * @param h host proprietário da sessão
 * @param fase nome da fronteira observada
 * @return uint64_t bytes livres informados pelo HIP, inclusive zero
 * @throws std::runtime_error se sincronização, consulta HIP ou estatísticas falharem
 * @llmdoc Diagnóstico fora do caminho quente; zero é preservado, nunca convertido em capacidade física.
 */
uint64_t registrar_memoria_GPU(Host& h,const char* fase) {
    const hipError_t sincronizacao=hipDeviceSynchronize();
    size_t livre=0,total=0;
    const hipError_t consulta=hipMemGetInfo(&livre,&total);
    EstatisticasArena arena{};
    const int estatisticas=mk_estatisticas_arena(h.s,&arena);
    std::printf("MEMORIA fase=%s sincronizacao_rc=%d consulta_rc=%d livre_bytes=%llu total_bytes=%llu "
                "arena_rc=%d logicos=%llu reservados=%llu mallocs=%llu reservas=%llu\n",fase,int(sincronizacao),
                int(consulta),(unsigned long long)livre,(unsigned long long)total,estatisticas,
                (unsigned long long)arena.bytes_logicos,(unsigned long long)arena.bytes_reservados,
                (unsigned long long)arena.tentativas_malloc,(unsigned long long)arena.reservas_logicas);
    std::fflush(stdout);
    hip_ok(sincronizacao,"memory diagnostic synchronization");
    hip_ok(consulta,"memory diagnostic query");
    mk(estatisticas,h.s,"memory diagnostic statistics");
    return livre;
}

/**
 * Aloca o nível quente dimensionado e publica seu vínculo, depois dos bancos das formas.
 *
 * @param h host proprietário da sessão
 * @param quente ligação do nível quente no manifesto
 * @param conta dimensionamento real com todas as demais formas residentes
 * @param vs vínculos do programa, na ordem dos ids
 * @param enderecos endereços dos bancos, na ordem dos ids
 * @return uint64_t bytes alinhados alocados
 * @throws std::runtime_error se a forma, alocação ou zeragem não cumprir o contrato
 * @llmdoc O endereço é único e pertence à sessão; outras formas recebem somente aliases do mesmo banco. O banco sai
 *   zerado inteiro (hipMemset dos bytes alinhados), então o NivelQuente construído sobre ele recebe ja_zerado com
 *   lote_dedupar_zeragem.
 */
uint64_t ligar_nivel_quente(Host& h,const Ligacao& quente,const engram::ContaNivelQuente& conta,
                           std::vector<VinculoGPU>& vs,std::vector<uint64_t>& enderecos) {
    if(!quente.proprio || conta.bytes!=quente.bytes || quente.buffer>=vs.size() || quente.buffer>=enderecos.size())
        throw std::runtime_error("hot tier incompatible with the manifest or the bindings");
    const uint64_t bytes=(conta.bytes+255)/256*256;
    registrar_memoria_GPU(h,"Engram_antes_alocar");
    const uint64_t endereco=mk_alocar(h.s,bytes);
    if(!endereco) throw std::runtime_error("mk_alocar("+quente.banco+", "+std::to_string(bytes)+" B of the hot tier): "+mk_erro(h.s));
    registrar_memoria_GPU(h,"Engram_apos_alocar_antes_zerar");
    HIPW(hipMemset(reinterpret_cast<void*>(endereco),0,size_t(bytes)));
    registrar_memoria_GPU(h,"Engram_apos_zerar");
    enderecos[quente.buffer]=endereco;
    vs[quente.buffer]={endereco,conta.bytes,quente.tipo,quente.imutavel ? 1u : 0u};
    std::printf("%s\n",conta.resumo().c_str());std::fflush(stdout);
    return bytes;
}

/**
 * Vínculos de um programa ligado: peso no banco carregado do plano, o resto num banco próprio da sessão, zerado.
 *
 * @param h host (sessão)
 * @param plano plano com os bancos de peso alocados
 * @param ls ligações da forma (estado_vaga_qwen_hip.h::ligar_programa)
 * @param vs recebe os vínculos na ordem dos ids
 * @param enderecos recebe o endereço de cada buffer
 * @param quente vínculo global.engram.nivel_quente a dimensionar pela memória livre (nullptr = tamanho do manifesto)
 * @param quente_linhas S forçado (0 = o calculado); só com `quente`
 * @param quente_minimo linhas de um passo (16·M_max); só com `quente`
 * @param conta recebe a conta do nível quente; só com `quente`
 * @param estados estados do decode por nome, com a ligação e o endereço; nas formas do prefill, os estados do programa
 *   reusam esses bancos (mesmo nome, tipo, elementos, bytes e imutabilidade), sem zerar (nullptr = bancos próprios)
 * @param quente_compartilhado endereço do nível quente já dimensionado no decode (0 = não compartilhar)
 * @param adiar_quente deixa o vínculo quente vazio para dimensioná-lo após alocar todas as formas
 * @return uint64_t bytes dos bancos próprios
 * @throws std::runtime_error: mk_alocar recusado, peso sem banco alocado, `quente` fora de `ls` ou os do
 *   engram::dimensionar_nivel_quente
 * @llmdoc Os bancos próprios saem do mk_alocar (a admissão só aceita vínculo dentro da sessão), alinhados a 256 B.
 *   Com `quente`, esse vínculo é pulado no laço e alocado por último, com S·160 B da conta medida com todo o resto já
 *   residente (D-MI300-32 item 4); o vínculo registra S·160 elementos, não os do manifesto. Com `adiar_quente`,
 *   apenas os demais bancos são ligados: quem chama aloca todas as formas antes de dimensionar o nível quente.
 *   Com `estados`, as entradas e temporários privados têm de caber na memória livre menos a reserva de 2 GiB,
 *   e o nível quente adiado não entra nessa soma. Nenhum estado compartilhado é realocado ou zerado aqui.
 */
uint64_t ligar_bancos(Host& h,const Plano& plano,const std::vector<Ligacao>& ls,std::vector<VinculoGPU>& vs,
                      std::vector<uint64_t>& enderecos,const Ligacao* quente=nullptr,uint64_t quente_linhas=0,
                      uint64_t quente_minimo=0,engram::ContaNivelQuente* conta=nullptr,
                      const std::map<std::string,std::pair<Ligacao,uint64_t>>* estados=nullptr,
                      uint64_t quente_compartilhado=0,bool adiar_quente=false) {
    vs.clear();enderecos.assign(ls.size(),0);
    uint64_t proprios=0;
    if(estados) {
        uint64_t adicionais=0;
        for(const auto& l:ls) if(l.proprio && l.categoria!="estado" && &l!=quente &&
                                !(l.nome=="global.engram.nivel_quente" && quente_compartilhado)) {
            if(l.bytes>UINT64_MAX-255 || adicionais>UINT64_MAX-((l.bytes+255)/256*256))
                throw std::runtime_error("serve shapes budget exceeds U64");
            adicionais+=(l.bytes+255)/256*256;
        }
        uint64_t livre=0,total=0;
        bool viaDXCore=false;
        engram::consultar_folga_gpu_real(livre,total,viaDXCore);
        constexpr uint64_t reserva=2ull<<30;
        if(livre<reserva || adicionais>uint64_t(livre)-reserva)
            throw std::runtime_error("prefill without memory for private banks and the 2 GiB reserve: additional="+
                                     std::to_string(adicionais)+" free="+std::to_string(livre));
        std::printf("serve budget_prefill private=%llu reserve=%llu free_before=%llu origin=%s\n",
                    (unsigned long long)adicionais,(unsigned long long)reserva,(unsigned long long)livre,
                    viaDXCore ? "dxcore" : "hip");
    }
    for(const auto& l:ls) {
        uint64_t end=0;
        const bool ehRawEstado=(l.categoria=="estado" && termina_com(l.nome,".raw_key_cache") &&
                                l.bytes>dimensoes_modelo::QSA_ANEL_RAW_BYTES);
        if(&l==quente) { vs.push_back({0,0,l.tipo,0}); continue; }
        if(estados && l.categoria=="estado") {
            const auto it=estados->find(l.nome);
            if(it==estados->end() || it->second.first.tipo!=l.tipo || it->second.first.elementos!=l.elementos ||
               it->second.first.bytes!=l.bytes || it->second.first.imutavel!=l.imutavel)
                throw std::runtime_error("incompatible state between prefill and decode: "+l.nome);
            end=it->second.second;
        } else if(l.nome=="global.engram.nivel_quente" && quente_compartilhado) end=quente_compartilhado;
        else if(l.proprio) {
            const uint64_t bytesLogicos=ehRawEstado ? dimensoes_modelo::QSA_ANEL_RAW_BYTES : l.bytes;
            const uint64_t bytes=(bytesLogicos+255)/256*256;
            end=mk_alocar(h.s,bytes);
            if(!end) throw std::runtime_error("mk_alocar("+l.banco+"): "+mk_erro(h.s));
            HIPW(hipMemset(reinterpret_cast<void*>(end),0,size_t(bytes)));
            proprios+=bytes;
        } else end=plano.bancos[size_t(l.banco_plano)].endereco;
        if(!end) throw std::runtime_error("weight without an allocated bank: "+l.banco);
        enderecos[l.buffer]=end;
        vs.push_back({end,ehRawEstado ? dimensoes_modelo::QSA_ANEL_RAW_ELEMENTOS : l.elementos,l.tipo,l.imutavel ? 1u : 0u});
    }
    HIPW(hipDeviceSynchronize());
    if(quente && !adiar_quente) {
        if(!conta || quente<ls.data() || quente>=ls.data()+ls.size() || !quente->proprio)
            throw std::runtime_error("ligar_bancos: hot tier outside the program's own bindings");
        *conta=engram::dimensionar_nivel_quente(2ull<<30,quente_linhas,quente_minimo);
        proprios+=ligar_nivel_quente(h,*quente,*conta,vs,enderecos);
    }
    return proprios;
}

/**
 * Separa o protocolo do resto da saída: o stdout original fica só para o protocolo e o descritor 1 passa a ser o
 * stderr (as linhas da sessão HIP, do host e de qualquer printf vão para lá).
 *
 * @return std::FILE* fluxo do protocolo (o stdout original)
 * @throws std::runtime_error: dup/dup2/fdopen recusados
 * @llmdoc Mantém o protocolo no descritor original e envia diagnósticos ao stderr.
 */
std::FILE* separar_protocolo() {
    std::fflush(stdout);
#if defined(_WIN32)
    const int fd=_dup(_fileno(stdout));
    if(fd<0 || _dup2(_fileno(stderr),_fileno(stdout))) throw std::runtime_error("_dup/_dup2 of the protocol stdout");
    std::FILE* f=_fdopen(fd,"w");
#else
    const int fd=::fcntl(fileno(stdout),F_DUPFD_CLOEXEC,0);
    if(fd<0 || dup2(fileno(stderr),fileno(stdout))<0) {
        if(fd>=0) ::close(fd);
        throw std::runtime_error("fcntl(F_DUPFD_CLOEXEC)/dup2 of the protocol stdout");
    }
    std::FILE* f=fdopen(fd,"w");
    if(!f) { ::close(fd); throw std::runtime_error("protocol fdopen"); }
#endif
    if(!f) throw std::runtime_error("protocol fdopen");
    return f;
}

/**
 * Memória do host: do processo e a livre do sistema.
 *
 * @return std::string "host_processo=..GiB host_pico=..GiB host_livre=..GiB host_total=..GiB"
 * @throws std::runtime_error: consulta recusada pelo sistema
 * @llmdoc Windows: conjunto de trabalho atual e de pico (GetProcessMemoryInfo) e memória física disponível e total
 *   (GlobalMemoryStatusEx). POSIX: pico do RSS (getrusage) e páginas físicas livres (sysconf).
 */
std::string memoria_host() {
    char b[200];
#if defined(_WIN32)
    PROCESS_MEMORY_COUNTERS pmc{};
    MEMORYSTATUSEX ms{};ms.dwLength=sizeof ms;
    if(!GetProcessMemoryInfo(GetCurrentProcess(),&pmc,sizeof pmc) || !GlobalMemoryStatusEx(&ms))
        throw std::runtime_error("GetProcessMemoryInfo/GlobalMemoryStatusEx");
    std::snprintf(b,sizeof b,"host_processo=%.2fGiB host_pico=%.2fGiB host_livre=%.2fGiB host_total=%.2fGiB",
                  pmc.WorkingSetSize/1073741824.0,pmc.PeakWorkingSetSize/1073741824.0,ms.ullAvailPhys/1073741824.0,
                  ms.ullTotalPhys/1073741824.0);
#else
    rusage u{};
    if(getrusage(RUSAGE_SELF,&u)) throw std::runtime_error("getrusage");
    const double pagina=double(sysconf(_SC_PAGESIZE));
    std::snprintf(b,sizeof b,"host_pico=%.2fGiB host_livre=%.2fGiB host_total=%.2fGiB",u.ru_maxrss/1048576.0,
                  sysconf(_SC_AVPHYS_PAGES)*pagina/1073741824.0,sysconf(_SC_PHYS_PAGES)*pagina/1073741824.0);
#endif
    return b;
}

/** Código do mk_destruir_verificado da sessão do serve (0 = sessão liberada; −1 = recusou e a sessão ficou viva). */
int codigo_destruicao_sessao=0;
/** Mensagem da recusa do mk_destruir_verificado (vazia quando liberou). */
std::string erro_destruicao_sessao;
/** Verdadeiro somente quando o fechamento da fronteira E3 terminou sem capacidades retidas nem impedimento. */
bool g_e3_fechado_limpo=true;

/**
 * Destrói a sessão pelo caminho verificado e guarda o código (o mk_destruir descarta o código).
 *
 * @param sessao sessão de mk_criar
 * @return void
 * @llmdoc Mesmo efeito do mk_destruir quando a sessão libera. Na recusa, a sessão (KV, estados, grafos, módulo)
 *   fica viva: num processo novo o SO a liberava no fim; na troca seria vazamento, e a linha motor_apos_sessao o
 *   mostra.
 */
void destruir_sessao_verificada(void* sessao) {
    codigo_destruicao_sessao=mk_destruir_verificado(sessao);
    if(codigo_destruicao_sessao) erro_destruicao_sessao=mk_erro(sessao) ? mk_erro(sessao) : "no message";
}

/**
 * Escreve no stdout do motor (o stderr da captura, depois do separar_protocolo) a memória do processo numa
 * fronteira interna da troca.
 *
 * @param etapa nome da fronteira (motor_inicio, motor_apos_adocao, motor_apos_servir, motor_apos_E3,
 *   motor_apos_sessao, motor_apos_host, motor_apos_modulos)
 * @return void
 * @llmdoc Diagnóstico de vazamento entre trocas (memoria_processo.h): sincroniza o dispositivo e mede fora de
 *   qualquer trecho medido da captura (antes da prontidão ou depois do fim do protocolo). Falha da medida vira linha
 *   MEMORIA_TROCA … erro=…, explícita, sem interromper o motor.
 */
void marcar_memoria_troca(const char* etapa) {
#if !defined(__HIP_DEVICE_COMPILE__)
    try { std::printf("%s\n",memoria_linha(etapa,medir_memoria_processo(luid_do_dispositivo())).c_str()); }
    catch(const std::exception& e) { std::printf("MEMORIA_TROCA etapa=%s erro=\"%s\"\n",etapa,e.what()); }
    std::fflush(stdout);
#else
    (void)etapa;
#endif
}

/**
 * Registra na sessão uma faixa device que pertence ao residente (MOTOR-RESIDENTE): vinculável e legível como um
 * banco do mk_alocar, mas nunca liberada pela sessão.
 *
 * @param sessao sessão de mk_criar
 * @param endereco início device (hipMalloc do residente)
 * @param bytes tamanho
 * @return void
 * @throws std::runtime_error: endereço nulo, tamanho zero, transbordo ou sobreposição com faixa já registrada
 * @llmdoc O sessao_runtime.cpp entra inteiro nesta unidade de tradução (include no topo): a
 *   faixa entra em Sessao::faixas pelo mesmo `chamada` do mk_alocar (mesma trava), sem
 *   passar pela Arena, então o ~Sessao não a libera. Só existe na DLL do motor.
 */
void registrar_faixa_externa(void* sessao,uint64_t endereco,uint64_t bytes) {
    mk(chamada(sessao,[&](Sessao& s) {
        megakernel::host::exigir(endereco && bytes && bytes<=UINT64_MAX-endereco,"External range null, empty or overflowing");
        for(const auto& f:s.faixas)
            megakernel::host::exigir(endereco+bytes<=f.first || f.first+f.second<=endereco,
                                     "External range overlaps the session range");
        s.faixas.push_back({endereco,bytes});
    }),sessao,"registrar_faixa_externa");
}

/**
 * Adota os bancos de peso do residente no lugar da alocação, zeragem e carga próprias (passos 1 e 2 do serve).
 *
 * @param h host (sessão criada; h.bancos = bancos de peso do plano, sem endereço)
 * @param plano plano montado pelo motor
 * @param do_plano h.bancos[i] = plano.bancos[do_plano[i]]
 * @param residentes interface da troca
 * @param aceitar_delta_e8m0 permite adotar bancos MoE E8M0 já comprimidos pelo residente (exige mxfp4_delta_e8m0=sim)
 * @return void
 * @throws std::runtime_error: residente sem um endereço para cada banco de peso do motor (o motor lê
 *   residentes.bancos[i] para cada um), banco do residente menor que o do plano do motor fora de Delta-E8M0 válido, e as de
 *   registrar_faixa_externa
 * @llmdoc Residente e motor saem da mesma receita e do mesmo commit: o leiaute não é conferido. O único limite é
 *   físico: os kernels e as cópias endereçam cada banco até o tamanho do plano do motor, salvo quando o residente
 *   comprimiu os bancos MoE E8M0 em Delta-E8M0 (confirmado pelo cabeçalho mágico de 16 B e exigindo aceitar_delta_e8m0).
 */
void adotar_bancos_residentes(Host& h,Plano& plano,const std::vector<uint32_t>& do_plano,const InterfaceMotor& residentes,
                              bool aceitar_delta_e8m0=false) {
    const auto a0=std::chrono::steady_clock::now();
    if(!residentes.bancos || residentes.quantidade_bancos<h.bancos.size())
        throw std::runtime_error("resident delivered "+std::to_string(residentes.quantidade_bancos)+" banks and the engine uses "+
                                 std::to_string(h.bancos.size()));
    uint64_t total=0;
    for(size_t i=0;i<h.bancos.size();++i) {
        const auto& r=residentes.bancos[i];
        if(!r.endereco) throw std::runtime_error("resident bank "+h.bancos[i].nome+" without an address");
        const bool eh_moe_e8m0_alvo = h.bancos[i].classe=="peso" && h.bancos[i].dtype=="E8M0" &&
                                      h.bancos[i].camada>=0 && h.bancos[i].camada<int(dimensoes_modelo::CAMADAS);
        if(r.bytes<h.bancos[i].bytes) {
            if(!eh_moe_e8m0_alvo || r.bytes<sizeof(mxfp4_delta_e8m0::CabecalhoBancoDeltaE8M0)) {
                throw std::runtime_error("overflow: resident bank "+h.bancos[i].nome+" has "+std::to_string(r.bytes)+
                                         " bytes and the engine plan addresses "+std::to_string(h.bancos[i].bytes));
            }
            mxfp4_delta_e8m0::CabecalhoBancoDeltaE8M0 hdr{};
            HIPW(hipMemcpy(&hdr,reinterpret_cast<const void*>(r.endereco),sizeof(hdr),hipMemcpyDeviceToHost));
            const size_t bytes_comp_esp =
                mxfp4_delta_e8m0::calcular_bytes_banco_delta_e8m0(hdr.num_superblocos,hdr.bytes_fluxo_exc);
            if(hdr.magica!=mxfp4_delta_e8m0::MAGICA_DELTA_E8M0 ||
               hdr.bytes_brutos!=h.bancos[i].bytes ||
               hdr.num_superblocos!=host_win::BancoDeltaE8M0SessaoHIP::NUM_SB_MOE_ESPERADO ||
               bytes_comp_esp>r.bytes) {
                throw std::runtime_error("overflow/invalid Delta-E8M0 header in resident bank "+h.bancos[i].nome);
            }
            if(!aceitar_delta_e8m0) {
                throw std::runtime_error("resident bank "+h.bancos[i].nome+
                                         " is in Delta-E8M0; the session requires mxfp4_delta_e8m0=sim");
            }
            h.bancos[i].bytes_delta_e8m0=bytes_comp_esp;
            plano.bancos[do_plano[i]].bytes_delta_e8m0=bytes_comp_esp;
        }
        registrar_faixa_externa(h.s,r.endereco,r.bytes);
        h.bancos[i].endereco=r.endereco;plano.bancos[do_plano[i]].endereco=r.endereco;total+=r.bytes;
    }
    std::printf("RESULTADO resident load ok bancos_peso=%zu bancos_bytes=%llu (%.3f GB) adocao=%.0fms\n",
                h.bancos.size(),(unsigned long long)total,total/1e9,
                std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-a0).count());
    std::fflush(stdout);
}

/**
 * Suporte de buffers e Engram de uma forma no modo=serve: escritas, leituras, zeragem D2D, dispersão de entradas e
 * preparação síncrona/no fluxo do Engram sobre os bancos da sessão HIP.
 *
 * @llmdoc Não existe mais captura nem replay persistente de módulo HSACO no NAPKIN: toda execução de grafo roda nos
 *   executores dedicados `hipGraph_t` compilados na biblioteca (`ExecutorVerifyLoteHIP`, `ExecutorDraftLoteHIP`,
 *   `ExecutorRedraftAvulsoHIP`, `ExecutorPublicarLoteHIP`, `ExecutorPrefillGrandeHIP` e `ExecutorDraftPrefillBlocoHIP`).
 *   `ExecutorHIP` provê a fachada `ExecutorServe` de acesso aos endereços de dispositivo, zeragem por cópia D2D a partir
 *   da origem zerada do host, escrita/leitura pela sessão (`mk_escrever`/`mk_ler` e `hipMemcpyAsync` no stream nulo),
 *   dispersão consolidada das entradas do verify (A1.3b), preparação do Engram (síncrona ou no fluxo) e despejo opcional
 *   de conferência (`despejo=`). Chamadas a `capturar`/`executar`/`enfileirar_execucao*` falham alto.
 */
/**
 * ENGRAM-ANTECIPADO: leitura HOST das linhas Engram de um passo em threads fixas, antes do preparar_passo.
 *
 * @llmdoc Só lê a tabela mapeada (TabelaPLE::pre_carregar e copiar_linha para um rascunho de 160 B): não toca o
 *   diretório do nível quente, o staging nem a GPU, então os bits do passo são os mesmos com ou sem ela. Serve para
 *   trazer as páginas do arquivo para a memória fora do caminho crítico (âncora durante os drafts) e em paralelo (os
 *   ids que só se conhecem depois dos drafts): no decode cada falta lida em série custa ~24 µs de parede (1,2 ms por
 *   verify na captura 583). Uma leitura por vez: iniciar espera a anterior; cada thread lê uma fatia contígua dos ids.
 *   A primeira exceção de uma leitura (id fora da tabela ou linha NaN, que o preparar_passo recusaria igual) volta no
 *   aguardar.
 */
/**
 * Kernel host-side de dispersão das ~50 entradas pequenas do verify (A1.3b) no stream nulo.
 *
 * @param pacote palavras u32 do pacote contíguo em memória fixada mapeada (visão GPU)
 * @param plano descritor imutável na GPU de {destino, offset_palavras, palavras}
 * @param n_destinos quantidade de entradas no plano
 * @return void
 * @llmdoc A1.3b: consolidado em 1 bloco de 256 threads na fila compute (0 chamadas SDMA, δ = 0).
 */
__global__ void __launch_bounds__(256) mk_dispersar_entradas_verify_host(
        const uint32_t* __restrict__ pacote,
        const megakernel::lote::EntradaDispersaoVerifyGPU* __restrict__ plano,
        uint32_t n_destinos) {
    const uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t stride = gridDim.x * blockDim.x;
    for (uint32_t idx = tid; idx < n_destinos; idx += stride) {
        const auto e = plano[idx];
        auto* dst = reinterpret_cast<uint32_t*>(e.destino);
        const uint32_t* src = pacote + e.offset_palavras;
        for (uint32_t k = 0; k < e.palavras; ++k) dst[k] = src[k];
    }
}

class LeitorAntecipadoEngram {
public:
    /**
     * Cria as threads leitoras.
     * @param tabela tabela FP8, viva enquanto o leitor existir
     * @throws std::system_error: thread não criada (as já criadas são encerradas)
     * @llmdoc min(8, núcleos/2) threads, no mínimo uma; ficam paradas até o primeiro iniciar.
     */
    explicit LeitorAntecipadoEngram(const engram::TabelaPLE& tabela):tabela_(tabela) {
        const size_t nucleos=std::max<size_t>(2,std::thread::hardware_concurrency());
        const size_t quantidade=std::min<size_t>(THREADS_MAXIMAS,nucleos/2);
        try {
            for(size_t i=0;i<quantidade;++i) threads_.emplace_back([this,i,quantidade] { trabalhar(i,quantidade); });
        } catch(...) { encerrar();throw; }
    }
    LeitorAntecipadoEngram(const LeitorAntecipadoEngram&)=delete;
    LeitorAntecipadoEngram& operator=(const LeitorAntecipadoEngram&)=delete;
    /** @return void @llmdoc Espera a leitura em curso terminar e junta as threads; não relança falha pendente. */
    ~LeitorAntecipadoEngram() { encerrar(); }
    /**
     * Começa a leitura das linhas de `ids`, sem esperar o fim.
     * @param ids ids globais (os de um prefixo ou do bloco inteiro), copiados aqui
     * @return void
     * @throws std::runtime_error: falha da leitura anterior (relançada antes de começar a nova)
     * @llmdoc Espera a leitura anterior terminar antes de trocar os ids.
     */
    void iniciar(std::vector<int64_t> ids) {
        std::unique_lock<std::mutex> trava(mutex_);
        pronto_.wait(trava,[&] { return !pendentes_; });
        relancar_falha();
        ids_=std::move(ids);
        pendentes_=threads_.size();
        ++geracao_;
        pedido_.notify_all();
    }
    /**
     * Espera a leitura em curso (se houver) terminar.
     * @return void
     * @throws std::runtime_error: a primeira falha das threads nessa leitura
     * @llmdoc Sem leitura em curso volta na hora.
     */
    void aguardar() {
        std::unique_lock<std::mutex> trava(mutex_);
        pronto_.wait(trava,[&] { return !pendentes_; });
        relancar_falha();
    }

private:
    static constexpr size_t THREADS_MAXIMAS=8;
    const engram::TabelaPLE& tabela_;
    std::vector<std::thread> threads_;
    std::mutex mutex_;
    std::condition_variable pedido_, pronto_;
    std::vector<int64_t> ids_;
    uint64_t geracao_=0;
    size_t pendentes_=0;
    bool parar_=false;
    std::exception_ptr falha_;

    /**
     * Relança e limpa a falha guardada; chamado com o mutex travado.
     * @return void
     * @throws a exceção guardada
     * @llmdoc A falha vale para uma leitura só.
     */
    void relancar_falha() {
        if(!falha_) return;
        const auto falha=falha_;
        falha_=nullptr;
        std::rethrow_exception(falha);
    }
    /**
     * Para as threads depois da leitura em curso e as junta.
     * @return void
     * @llmdoc Usado pelo destrutor e pela construção que falhou no meio.
     */
    void encerrar() {
        {
            std::unique_lock<std::mutex> trava(mutex_);
            pronto_.wait(trava,[&] { return !pendentes_; });
            parar_=true;
        }
        pedido_.notify_all();
        for(auto& t:threads_) if(t.joinable()) t.join();
    }
    /**
     * Laço de uma thread: a cada geração nova lê a sua fatia dos ids.
     * @param indice posição da thread
     * @param quantidade threads do leitor
     * @return void
     * @llmdoc Fatia [n·i/T, n·(i+1)/T): pre_carregar das páginas e cópia de cada linha para um rascunho (toca as
     *   páginas e confere NaN como a cópia do preparar_passo). Exceção vira a falha da leitura.
     */
    void trabalhar(size_t indice,size_t quantidade) {
        uint64_t vista=0;
        uint8_t rascunho[engram::LARGURA];
        for(;;) {
            std::vector<int64_t> fatia;
            {
                std::unique_lock<std::mutex> trava(mutex_);
                pedido_.wait(trava,[&] { return parar_ || geracao_!=vista; });
                if(parar_) return;
                vista=geracao_;
                const size_t n=ids_.size();
                fatia.assign(ids_.begin()+ptrdiff_t(n*indice/quantidade),ids_.begin()+ptrdiff_t(n*(indice+1)/quantidade));
            }
            std::exception_ptr falha;
            try {
                tabela_.pre_carregar(fatia.data(),fatia.size());
                for(const int64_t id:fatia) tabela_.copiar_linha(id,rascunho);
            } catch(...) { falha=std::current_exception(); }
            {
                std::lock_guard<std::mutex> trava(mutex_);
                if(falha && !falha_) falha_=falha;
                --pendentes_;
            }
            pronto_.notify_all();
        }
    }
};
class ExecutorHIP : public ExecutorServe {
public:
    /**
     * @param h host (sessão)
     * @param ls ligações do manifesto da forma
     * @param enderecos endereço de dispositivo de cada buffer
     * @param tabela tabela FP8 da PLE (nullptr sem Engram)
     * @param quente nível quente (nullptr sem Engram)
     * @param eos EOS do n-gram
     * @param zeros origem zerada no device (Host::copiar(nullptr, …), alocada antes do nível quente)
     * @param zeros_bytes bytes da origem (≥ o maior estado do programa)
     * @param conferir_origem_zerada roda conferir_zeragem na construção; o serve em lote passa false
     * @throws std::runtime_error: os de conferir_zeragem
     * @llmdoc Conserva somente referências a ligações e endereços da sessão; nenhum peso é copiado.
     */
    ExecutorHIP(Host& h,const std::vector<Ligacao>& ls,const std::vector<uint64_t>& enderecos,
                const engram::TabelaPLE* tabela,engram::NivelQuente* quente,int64_t eos,
                const void* zeros,size_t zeros_bytes,bool conferir_origem_zerada=true)
        :h_(h),ls_(ls),end_(enderecos),tabela_(tabela),quente_(quente),eos_(eos),
         zeros_(zeros),zeros_bytes_(zeros_bytes) {
        for(const auto& l:ls) {
            if(l.nome=="global.engram.ids") ids_=end_[l.buffer];
            if(l.nome=="global.engram.slots") slots_=end_[l.buffer];
        }
        if(conferir_origem_zerada) conferir_zeragem();
    }
    ~ExecutorHIP() {
        if(pacoteDispersaoHost_ || planoDispersaoGpu_) (void)hipStreamSynchronize(nullptr);
        if(pacoteDispersaoHost_) (void)hipHostFree(pacoteDispersaoHost_);
        if(planoDispersaoGpu_) (void)hipFree(planoDispersaoGpu_);
    }
    /** @copydoc ExecutorServe::possui_enderecos_dispositivo */
    bool possui_enderecos_dispositivo() const noexcept override { return true; }
    /** @copydoc ExecutorServe::capacidade_entradas_lote */
    std::pair<size_t,size_t> capacidade_entradas_lote() const noexcept override {
        return {2u, 1u};
    }
    /**
     * A1.3b: consolida as ~50 entradas pequenas do verify em 1 único lançamento compute (mk_dispersar_entradas_verify_host).
     *
     * @param buffers ids dos buffers de destino no manifesto deste executor
     * @param origens ponteiros HOST de origem (copiados para o pacote fixado mapeado)
     * @param tamanhos tamanho em bytes de cada entrada (múltiplo de 4)
     * @return bool true (sempre enfileirado com sucesso)
     * @throws std::runtime_error contrato de destino violado ou erro HIP
     * @llmdoc Monta o plano GPU uma única vez na 1ª chamada; nas seguintes só copia ~616 B para a área fixada mapeada
     *   e lança 1 bloco de 256 threads no stream nulo (0 SDMA, δ = 0).
     */
    bool enfileirar_dispersao_entradas(const std::vector<uint32_t>& buffers,
                                       const std::vector<const void*>& origens,
                                       const std::vector<uint64_t>& tamanhos) override {
        if(buffers.size()!=origens.size() || buffers.size()!=tamanhos.size())
            throw std::runtime_error("input scatter: vectors of mismatched sizes");
        if(buffers.empty()) return true;
        uint32_t totalPalavras=0;
        const bool montarPlano=!planoDispersaoMontado_ || planoDispersaoBuffers_!=buffers ||
                               planoDispersaoTamanhos_!=tamanhos;
        std::vector<megakernel::lote::EntradaDispersaoVerifyGPU> planoHost;
        if(montarPlano) planoHost.reserve(buffers.size());
        for(size_t i=0;i<buffers.size();++i) {
            const auto& l=ls_.at(buffers[i]);
            if(l.categoria!="entrada" || !l.proprio || termina_com(l.nome,".qsa.tabela") ||
               !origens[i] || !tamanhos[i] || tamanhos[i]%4 || tamanhos[i]>l.bytes)
                throw std::runtime_error("input scatter outside the contract: "+l.nome);
            const uint32_t pal=uint32_t(tamanhos[i]/4);
            if(montarPlano) planoHost.push_back({end_.at(buffers[i]),totalPalavras,pal});
            totalPalavras+=pal;
        }
        const size_t totalBytes=size_t(totalPalavras)*4;
        if(totalBytes>pacoteDispersaoBytes_) {
            if(pacoteDispersaoHost_) {
                HIPW(hipStreamSynchronize(nullptr));
                HIPW(hipHostFree(pacoteDispersaoHost_));
            }
            pacoteDispersaoHost_=nullptr;pacoteDispersaoGpu_=nullptr;pacoteDispersaoBytes_=0;
            const size_t cap=(totalBytes+255)/256*256;
            HIPW(hipHostMalloc(reinterpret_cast<void**>(&pacoteDispersaoHost_),cap,hipHostMallocMapped));
            HIPW(hipHostGetDevicePointer(reinterpret_cast<void**>(&pacoteDispersaoGpu_),pacoteDispersaoHost_,0));
            pacoteDispersaoBytes_=cap;
        }
        if(montarPlano) {
            if(planoDispersaoGpu_) {
                HIPW(hipStreamSynchronize(nullptr));
                HIPW(hipFree(planoDispersaoGpu_));
            }
            planoDispersaoGpu_=nullptr;
            HIPW(hipMalloc(reinterpret_cast<void**>(&planoDispersaoGpu_),
                           planoHost.size()*sizeof(megakernel::lote::EntradaDispersaoVerifyGPU)));
            HIPW(hipMemcpy(planoDispersaoGpu_,planoHost.data(),
                           planoHost.size()*sizeof(megakernel::lote::EntradaDispersaoVerifyGPU),hipMemcpyHostToDevice));
            planoDispersaoBuffers_=buffers;
            planoDispersaoTamanhos_=tamanhos;
            planoDispersaoCount_=uint32_t(planoHost.size());
            planoDispersaoMontado_=true;
        }
        uint32_t off=0;
        for(size_t i=0;i<buffers.size();++i) {
            std::memcpy(pacoteDispersaoHost_+off,origens[i],size_t(tamanhos[i]));
            off+=uint32_t(tamanhos[i]/4);
        }
        hipLaunchKernelGGL(mk_dispersar_entradas_verify_host,dim3(1),dim3(256),0,nullptr,
                           pacoteDispersaoGpu_,planoDispersaoGpu_,planoDispersaoCount_);
        HIPW(hipGetLastError());
        return true;
    }
    /** @llmdoc Implementa literalmente o contrato herdado. @copydocExecutorServe::escrever */
    void escrever(uint32_t buffer,const void* dados,uint64_t bytes) override {
        const auto t0=marcar();
        mk(mk_escrever(h_.s,end_.at(buffer),dados,bytes),h_.s,"mk_escrever(serve)");
        escritas_passo_+=desde(t0);
    }
    /**
     * @copydoc ExecutorServe::enfileirar_escrita
     * @throws std::runtime_error: buffer fora das ligações, que não seja `entrada` própria do programa, maior que o
     *   buffer, ou falha de hipMemcpyAsync
     * @llmdoc Cópia host→device enfileirada no stream nulo, sem esperar o device, no padrão do zerar: a ordem do
     *   stream nulo a conclui antes dos executores nativos lerem o buffer, e o chamador mantém os
     *   dados vivos e inalterados até lá. Só aceita `entrada` própria (banco do programa por mk_alocar, nunca mapeado
     *   nem peso); tabelas de páginas da QSA ficam no escrever, cuja mk_escrever confere o congelamento. Mesma ordem
     *   do stream nulo das demais escritas (mk_escrever usa hipMemcpy no stream nulo), mesmos bytes.
     */
    void enfileirar_escrita(uint32_t buffer,const void* dados,uint64_t bytes) override {
        const auto t0=marcar();
        exigir_escrita_enfileirada(ls_.at(buffer),dados,bytes,"");
        HIPW(hipMemcpyAsync(reinterpret_cast<void*>(end_.at(buffer)),dados,size_t(bytes),hipMemcpyHostToDevice,nullptr));
        escritas_passo_+=desde(t0);
    }
    /**
     * @copydoc ExecutorServe::enfileirar_copia
     * @throws std::runtime_error: destino que não seja `entrada` própria (ou seja tabela de páginas da QSA), origem
     *   peso, destino igual à origem, bytes nulos ou maiores que algum dos dois buffers, ou falha de hipMemcpyAsync
     * @llmdoc hipMemcpyAsync device→device no stream nulo do lote, sem esperar o device; mesmo contrato de destino
     *   do enfileirar_escrita. Os bancos do programa vêm de mk_alocar separados, então origem e destino não se
     *   sobrepõem.
     */
    void enfileirar_copia(uint32_t destino,uint32_t origem,uint64_t bytes) override {
        const auto t0=marcar();
        exigir_copia_enfileirada(ls_.at(destino),destino,ls_.at(origem),origem,bytes,"");
        HIPW(hipMemcpyAsync(reinterpret_cast<void*>(end_.at(destino)),reinterpret_cast<const void*>(end_.at(origem)),
                            size_t(bytes),hipMemcpyDeviceToDevice,nullptr));
        escritas_passo_+=desde(t0);
    }
    /**
     * @copydoc ExecutorServe::enfileirar_leitura
     * @throws std::runtime_error: buffer peso, destino nulo, bytes nulos ou maiores que o buffer, ou falha de
     *   hipMemcpyAsync
     * @llmdoc hipMemcpyAsync device→HOST no stream nulo do lote; o destino é a memória fixada do LoteDecodeMTPHIP,
     *   então a cópia não bloqueia o HOST. Os bytes valem depois do mk_lote_concluir.
     */
    void enfileirar_leitura(uint32_t buffer,void* destino,uint64_t bytes) override {
        const auto t0=marcar();
        exigir_leitura_enfileirada(ls_.at(buffer),destino,bytes,"");
        HIPW(hipMemcpyAsync(destino,reinterpret_cast<const void*>(end_.at(buffer)),size_t(bytes),hipMemcpyDeviceToHost,nullptr));
        leitura_passo_+=desde(t0);
    }
    /**
     * @copydoc ExecutorServe::endereco_dispositivo
     * @llmdoc O endereço vinculado ao buffer (end_), o mesmo que enfileirar_leitura lê; peso é recusado porque a origem
     *   de uma cópia de entrada nunca é peso (mesmo contrato do enfileirar_copia).
     */
    uint64_t endereco_dispositivo(uint32_t buffer) const override {
        return exigir_endereco_dispositivo(ls_.at(buffer),end_.at(buffer),"");
    }
    /**
     * Zera um buffer inteiro do programa (o zerar da abertura da requisição) por cópia device→device da origem zerada,
     * enfileirada no stream nulo, sem esperar o device.
     *
     * @param buffer id do buffer no manifesto
     * @return void
     * @throws std::runtime_error: buffer maior que a origem zerada ou falha de hipMemcpyAsync
     * @llmdoc ABERTURA-REQ: o hipMemset do ROCm no Windows zera a ~0,45 GB/s no gfx1151 (2,2–2,9 s de GPU para os
     *   1,08 GB de estado do decode-m1, medido) e o hipMemsetD32 a ~1,7 GB/s (0,62–0,66 s); a cópia device→device de
     *   uma origem zerada leva ~20 ms de parede para os mesmos bytes (medido). Os bytes gravados são os mesmos (zero).
     *   Sem sincronização aqui: as cópias vão pelo stream nulo, que o preparar_passo do Engram (hipDeviceSynchronize) e
     *   a ordem do stream nulo concluem antes dos executores nativos lerem o estado; por isso a
     *   espera pelo fim do zerar aparece no Engram do primeiro passo. A origem só é conferida na construção
     *   (conferir_zeragem) quando o chamador pede. O primeiro zerar depois de um passo abre a abertura medida em
     *   depois_do_passo.
     */
    void zerar(uint32_t buffer) override {
        if(!abrindo_) { abrindo_=true;inicio_abertura_=Relogio::now();ab_={}; }
        const auto& l=ls_.at(buffer);
        const uint64_t bytesFisicos=(l.categoria=="estado" && termina_com(l.nome,".raw_key_cache") &&
                                     l.bytes>dimensoes_modelo::QSA_ANEL_RAW_BYTES)
            ? dimensoes_modelo::QSA_ANEL_RAW_BYTES
            : l.bytes;
        const size_t bytes=size_t((bytesFisicos+255)/256*256);
        if(bytes>zeros_bytes_) throw std::runtime_error("zero: buffer "+l.nome+" larger than the zeroed source");
        const auto t0=Relogio::now();
        HIPW(hipMemcpyAsync(reinterpret_cast<void*>(end_.at(buffer)),zeros_,bytes,hipMemcpyDeviceToDevice,nullptr));
        const auto t1=Relogio::now();
        ab_.enfileirar+=std::chrono::duration<double,std::milli>(t1-t0).count();
        ab_.bytes+=bytes;++ab_.buffers;
        fim_zerar_=t1;
    }
    /**
     * @copydoc ExecutorServe::zerar_inicio
     * @throws std::runtime_error: bytes nulos, fora do múltiplo de 256, maiores que o buffer ou que a origem zerada,
     *   ou falha de hipMemcpyAsync
     * @llmdoc O mesmo zerar (cópia device→device da origem zerada no stream nulo, sem esperar o device, contada na
     *   abertura medida), só com os primeiros `bytes` do buffer: as cópias, a ordem e a cerca são as de sempre.
     */
    void zerar_inicio(uint32_t buffer,uint64_t bytes) override {
        const auto& l=ls_.at(buffer);
        const uint64_t bytesFisicos=(l.categoria=="estado" && termina_com(l.nome,".raw_key_cache") &&
                                     l.bytes>dimensoes_modelo::QSA_ANEL_RAW_BYTES)
            ? dimensoes_modelo::QSA_ANEL_RAW_BYTES
            : l.bytes;
        if(!bytes || bytes%256 || bytes>bytesFisicos || bytes>zeros_bytes_)
            throw std::runtime_error("zerar_inicio outside the contract: "+l.nome+" bytes="+std::to_string(bytes));
        if(!abrindo_) { abrindo_=true;inicio_abertura_=Relogio::now();ab_={}; }
        const auto t0=Relogio::now();
        HIPW(hipMemcpyAsync(reinterpret_cast<void*>(end_.at(buffer)),zeros_,size_t(bytes),hipMemcpyDeviceToDevice,nullptr));
        const auto t1=Relogio::now();
        ab_.enfileirar+=std::chrono::duration<double,std::milli>(t1-t0).count();
        ab_.bytes+=bytes;++ab_.buffers;
        fim_zerar_=t1;
    }
    /**
     * Confere, na construção do executor que a pede, que a cópia da origem zerada zera de fato: o maior estado do
     * programa é preenchido com 0xFF, recebe o zerar e é relido inteiro da GPU.
     *
     * @return void
     * @throws std::runtime_error: origem nula, menor que o maior estado, falha HIP ou algum byte diferente de zero
     * @llmdoc Sem estado no programa não há o que conferir. A medição do diagnóstico mostrou o hipEvent em volta da
     *   cópia em ~0,1 ms para 1,08 GB (o evento do stream nulo não cerca a cópia), então a garantia de que os bytes
     *   chegam vem desta releitura, não do tempo.
     */
    void conferir_zeragem() {
        const Ligacao* maior=nullptr;
        for(const auto& l:ls_) if(l.categoria=="estado" && (!maior || l.bytes>maior->bytes)) maior=&l;
        if(!maior) return;
        const size_t bytes=size_t((maior->bytes+255)/256*256);
        if(!zeros_ || bytes>zeros_bytes_) throw std::runtime_error("zeroed source null or smaller than state "+maior->nome);
        void* p=reinterpret_cast<void*>(end_.at(maior->buffer));
        HIPW(hipMemset(p,0xFF,bytes));
        HIPW(hipDeviceSynchronize());
        HIPW(hipMemcpyAsync(p,zeros_,bytes,hipMemcpyDeviceToDevice,nullptr));
        HIPW(hipStreamSynchronize(nullptr));
        std::vector<uint8_t> v(bytes);
        mk(mk_ler(h_.s,end_.at(maior->buffer),v.data(),bytes),h_.s,"mk_ler(conferir_zeragem)");
        const auto nz=size_t(std::count_if(v.begin(),v.end(),[](uint8_t x){ return x!=0; }));
        if(nz) throw std::runtime_error("zeroing by copy left "+std::to_string(nz)+" non-zero bytes in "+maior->nome);
        std::printf("serve zeroing copia_d2d checked state=%s bytes=%zu not_zero=0\n",maior->nome.c_str(),bytes);
        std::fflush(stdout);
    }
    /** @llmdoc Implementa literalmente o contrato herdado. @copydocExecutorServe::ler */
    void ler(uint32_t buffer,void* dados,uint64_t bytes) override {
        const auto t0=marcar();
        mk(mk_ler(h_.s,end_.at(buffer),dados,bytes),h_.s,"mk_ler(serve)");
        leitura_passo_+=desde(t0);
    }
    /** @llmdoc Implementa literalmente o contrato herdado. @copydocExecutorServe::preparar_engram */
    void preparar_engram(int64_t token,const std::array<int64_t,2>& contexto) override {
        preparar_engram_bloco(std::vector<int64_t>{token},contexto);
    }
    /**
     * @copydoc ExecutorServe::preparar_engram_bloco
     * @llmdoc Uma sequência contígua de uma requisição (B1, inícios {0, M}): o hash intra-bloco usa os tokens
     *   anteriores do próprio bloco e o contexto externo para os dois primeiros. ENGRAM-ANTECIPADO: espera a
     *   antecipação em curso e, em bloco de mais de um token, lê antes as linhas de todos os ids em paralelo
     *   (LeitorAntecipadoEngram, só leitura da tabela); o preparar_passo segue igual, com as páginas já em memória.
     */
    void preparar_engram_bloco(const std::vector<int64_t>& tokens,const std::array<int64_t,2>& contexto) override {
        preparar_engram_bloco_em(tokens,contexto,false);
    }
    /**
     * @copydoc ExecutorServe::preparar_engram_bloco_no_fluxo
     * @llmdoc O mesmo corpo do preparar_engram_bloco (preparar_engram_bloco_em) com engram::preparar_passo_no_fluxo no
     *   stream nulo, o do lote do decode: a gravação fica na fila antes do verify, sem hipDeviceSynchronize nem espera.
     */
    void preparar_engram_bloco_no_fluxo(const std::vector<int64_t>& tokens,const std::array<int64_t,2>& contexto) override {
        preparar_engram_bloco_em(tokens,contexto,true);
    }
    /**
     * @copydoc ExecutorServe::antecipar_engram_bloco
     * @llmdoc Calcula os ids do prefixo como o preparar_passo (ids_ngram, inícios {0, tokens}) e entrega a leitura das
     *   linhas ao LeitorAntecipadoEngram, que volta sem esperar; o próximo preparar_engram_bloco espera o fim dela.
     */
    void antecipar_engram_bloco(const std::vector<int64_t>& tokens,const std::array<int64_t,2>& contexto) override {
        if(!tabela_) throw std::runtime_error("Engram prefetch without a table");
        auto ids=ids_do_bloco(tokens,contexto);
        if(quente_) {
            // Não despacha leitura nem cópia para hits já residentes no nível quente.
            ids.erase(std::remove_if(ids.begin(),ids.end(),[&](int64_t id){ return quente_->contem(id); }),ids.end());
            if(ids.empty()) return;
        }
        leitor_engram().iniciar(std::move(ids));
    }
    /** @llmdoc Liga o publicador separado, que compartilha normc/histórico com a verificação. */
    void configurar_publicacao(ExecutorHIP& publicador,uint32_t buffer_bonus) {
        publicador_=&publicador;bonus_publicacao_=buffer_bonus;
    }
    /** @llmdoc Implementa literalmente o contrato herdado. @copydocExecutorServe::publicar_ple */
    void publicar_ple(int32_t comprometidos) override {
        if(!publicador_ || comprometidos<1 || comprometidos>4) throw std::runtime_error("invalid PLE MTP publication");
        const int32_t bonus=comprometidos-1;
        publicador_->escrever(bonus_publicacao_,&bonus,4);publicador_->executar();publicador_->depois_do_passo(0);
    }
    /**
     * @copydoc ExecutorServe::enfileirar_publicacao_ple
     * @llmdoc Com bônus, a escrita vai por enfileirar_escrita do publicador (o `mtp.num_bonus` dele é `entrada`
     *   própria, alias do verify); sem bônus, só o lançamento, que lê o num_bonus do verify. Mesmo grafo do
     *   publicar_ple, no stream nulo do lote.
     */
    void enfileirar_publicacao_ple(const int32_t* bonus) override {
        if(!publicador_) throw std::runtime_error("queued PLE MTP publication without a publisher");
        if(bonus) {
            if(*bonus<0 || *bonus>3) throw std::runtime_error("queued PLE MTP publication with a bonus outside 0..3");
            publicador_->enfileirar_escrita(bonus_publicacao_,bonus,4);
        }
        publicador_->enfileirar_execucao();publicador_->depois_do_passo(0);
    }
    /**
     * Captura genérica não existe no motor nativo: todos os operadores do lote usam executores dedicados.
     *
     * @return void
     * @throws std::runtime_error sempre
     */
    void capturar() {
        throw std::runtime_error("generic executor unavailable: use the native batch executors");
    }
    /** @copydoc ExecutorServe::executar @throws std::runtime_error sempre (use executores nativos do lote) */
    void executar() override {
        throw std::runtime_error("generic executor unavailable: use the native batch executors");
    }
    /** @copydoc ExecutorServe::enfileirar_execucao @throws std::runtime_error sempre (use executores nativos do lote) */
    void enfileirar_execucao() override {
        throw std::runtime_error("generic executor unavailable: use the native batch executors");
    }
    /** @copydoc ExecutorServe::enfileirar_execucao_com_entradas */
    void enfileirar_execucao_com_entradas(const EscritaImediataMTP (&escritas)[2],const CopiaDispositivoMTP& copia) override {
        const size_t nc=(copia.origem || copia.bytes) ? 1u : 0u;
        enfileirar_execucao_com_entradas_n(escritas,2,nc ? &copia : nullptr,nc);
    }
    /** @copydoc ExecutorServe::enfileirar_execucao_com_entradas_n @throws std::runtime_error sempre */
    void enfileirar_execucao_com_entradas_n(const EscritaImediataMTP*,size_t,const CopiaDispositivoMTP*,size_t) override {
        throw std::runtime_error("generic executor unavailable: use the native batch executors");
    }
    /** @llmdoc Implementa literalmente o contrato herdado. @copydocExecutorServe::ultimo_kernel_ms */
    double ultimo_kernel_ms() const override { return ms.v.empty() ? 0.0 : ms.v.back(); }
    /**
     * Pede o despejo de conferência: depois de cada passo com posição em [de, ate], cada buffer cujo nome casa com a
     * lista é lido inteiro da GPU e gravado em `<dir>/p<posição>.<nome>.bin` (bytes crus, dtype do manifesto).
     *
     * @param dir diretório de destino (criado)
     * @param lista nomes separados por vírgula; um '*' no item casa qualquer meio (prefixo*sufixo)
     * @param de primeira posição despejada
     * @param ate última posição despejada (< 0 = sem limite)
     * @return size_t buffers selecionados
     * @throws std::runtime_error: nenhum buffer casa com algum item da lista ou o diretório não pode ser criado
     * @llmdoc É instrumento da investigação do primeiro token (conferência por camada contra a F5), fora do caminho do
     *   serve: sem `despejo=` o passo não lê nada além do argmax. Os temporários são os do próprio passo (um buffer
     *   por camada no manifesto), lidos com a GPU parada.
     */
    size_t pedir_despejo(const std::string& dir,const std::string& lista,int32_t de,int32_t ate) {
        std::filesystem::create_directories(dir);
        dir_=dir;de_=de;ate_=ate;
        size_t ini=0;
        while(ini<=lista.size()) {
            const size_t fim=std::min(lista.find(',',ini),lista.size());
            const std::string item=lista.substr(ini,fim-ini);
            ini=fim+1;
            if(item.empty()) continue;
            const size_t asterisco=item.find('*');
            const std::string antes=item.substr(0,asterisco),
                              depois=asterisco==std::string::npos ? std::string() : item.substr(asterisco+1);
            size_t achados=0;
            for(const auto& l:ls_) {
                const bool casa=asterisco==std::string::npos ? l.nome==item :
                    l.nome.size()>=antes.size()+depois.size() && l.nome.compare(0,antes.size(),antes)==0 &&
                    termina_com(l.nome,depois);
                if(!casa || l.categoria=="peso") continue;
                if(std::find(despejar_.begin(),despejar_.end(),&l)==despejar_.end()) despejar_.push_back(&l);
                ++achados;
            }
            if(!achados) throw std::runtime_error("despejar: no non-weight buffer matches "+item);
        }
        return despejar_.size();
    }
    /**
     * Troca só o destino do despejo, mantendo a seleção de buffers já conferida.
     *
     * @param dir diretório novo da requisição, criado pelo roteador do servir uma vez para todas as formas
     * @return void
     * @llmdoc Não acumula seleção nem grava nada; a gravação recusa arquivo já existente.
     */
    void mudar_diretorio_despejo(const std::string& dir) { dir_=dir; }
    /** Seleciona as posições M1 do caso ativo sem renovar buffers ou seleção.
     * @param de primeira posição admitida
     * @param ate última posição admitida, inclusiva
     * @return void
     * @throws std::runtime_error faixa negativa ou invertida
     * @llmdoc O HOST deriva a faixa do manifesto congelado. Serve apenas à tomada
     *   funcional do lote; não muda aritmética, estado, execução ou capturas MKG1. */
    void selecionar_faixa_despejo(int32_t de,int32_t ate) {
        if(de<0 || ate<de) throw std::runtime_error("invalid selective dump range");
        de_=de;ate_=ate;
    }
    /**
     * Fecha a decomposição do passo (sem o despejo) e, na conferência, despeja os buffers pedidos.
     *
     * @param posicao posição do token do passo na requisição
     * @return void
     * @throws std::runtime_error: leitura ou gravação do despejo recusada
     * @llmdoc Com `imprimir_passos` (series=1), cada passo fechado imprime `passo_host nome=<executor> posicao=<p>
     *   passo_ms=<parede do passo no host> kernel_ms=<hipEvent do último lançamento>` na hora: a medição sobrevive a
     *   um processo que cai antes do fim (as séries SERIE só saem no fim).
     */
    void depois_do_passo(int32_t posicao) override {
        if(abrindo_ && em_passo_) {
            // Primeiro passo da requisição: decomposição da abertura (zerar) e do passo, em ms de parede do host.
            const double total=desde(inicio_abertura_),zerar_parede=std::chrono::duration<double,std::milli>(fim_zerar_-inicio_abertura_).count(),
                         ate_passo=std::chrono::duration<double,std::milli>(inicio_passo_-fim_zerar_).count();
            // O zerar só enfileira as cópias: a espera pelo fim delas cai no Engram (hipDeviceSynchronize) do passo.
            std::printf("serve opening request=%llu position=%d buffers=%u bytes=%.1fMB zero_wall=%.3fms enqueue=%.3fms "
                        "zero_to_step=%.3fms engram_with_wait_of_zero=%.3fms "
                        "writes=%.3fms read=%.3fms step_host=%.3fms "
                        "opening_to_argmax=%.3fms\n",(unsigned long long)aberturas_,posicao,ab_.buffers,ab_.bytes/1e6,
                        zerar_parede,ab_.enfileirar,ate_passo,engram_passo_,escritas_passo_,leitura_passo_,
                        desde(inicio_passo_),total);
            std::fflush(stdout);
            abertura_ate_argmax.v.push_back(total);abertura_zerar.v.push_back(zerar_parede);
            abrindo_=false;++aberturas_;
        }
        if(em_passo_) {
            passo_host.v.push_back(desde(inicio_passo_));
            engram.v.push_back(engram_passo_);escritas.v.push_back(escritas_passo_);leitura.v.push_back(leitura_passo_);
            engram_passo_=escritas_passo_=leitura_passo_=0;em_passo_=false;
            if(!imprimir_passos.empty()) {
                std::printf("passo_host name=%s position=%d step_ms=%.4f kernel_ms=%.4f\n",imprimir_passos.c_str(),
                            posicao,passo_host.v.back(),ultimo_kernel_ms());
                std::fflush(stdout);
            }
        }
        if(despejar_.empty() || posicao<de_ || (ate_>=0 && posicao>ate_)) return;
        std::vector<char> v;
        for(const auto* l:despejar_) {
            v.resize(size_t(l->bytes));
            mk(mk_ler(h_.s,end_.at(l->buffer),v.data(),l->bytes),h_.s,"mk_ler(despejo)");
            const std::string arq=(std::filesystem::path(dir_)/("p"+std::to_string(posicao)+"."+l->nome+".bin")).string();
            if(std::filesystem::exists(arq)) throw std::runtime_error("dump already exists, write refused: "+arq);
            std::ofstream f(arq,std::ios::binary);
            f.write(v.data(),std::streamsize(v.size()));
            if(!f) throw std::runtime_error("dump write failed: "+arq);
            ++despejados;
        }
    }
    /**
     * Fecha a abertura depois de um prefill externo sem despejar buffers MKG1 antigos.
     * @param posicao última posição concluída pela rota externa
     * @return void
     * @llmdoc Registra parede real desde a zeragem até o argmax disponível; não
     *   atribui kernel/Engram externo às séries do replay M1 que não executou.
     */
    void depois_prefill_externo(int32_t posicao) override {
        if(abrindo_) {
            const double total=desde(inicio_abertura_);
            const double zerar=std::chrono::duration<double,std::milli>(fim_zerar_-inicio_abertura_).count();
            std::printf("serve opening request=%llu position=%d route=prefill_large buffers=%u bytes=%.1fMB "
                        "zero_wall=%.6fms opening_to_argmax=%.6fms\n",
                (unsigned long long)aberturas_,posicao,ab_.buffers,ab_.bytes/1e6,zerar,total);
            abertura_ate_argmax.v.push_back(total);abertura_zerar.v.push_back(zerar);
            abrindo_=false;++aberturas_;
        }
        engram_passo_=escritas_passo_=leitura_passo_=0;em_passo_=false;
        std::fflush(stdout);
    }

    uint64_t lancamentos=0, faltas=0, acertos=0, despejados=0;
    std::string imprimir_passos;  ///< series=1: nome impresso na linha `passo_host` de cada passo (vazio = não imprime)
    /// Séries por passo no host (Engram, escritas, leitura do argmax e passo total no host; ms/parede/sobra_replay
    /// mantidas para compatibilidade de relatório de imprimir_series).
    Serie ms, parede, sobra_replay, engram, escritas, leitura, passo_host;
    Serie abertura_ate_argmax, abertura_zerar;  ///< paredes medidas da abertura por requisição

private:
    /** Soma da abertura de uma requisição (zerar dos estados). */
    struct SomaAbertura {
        double enfileirar=0;  ///< ms de parede enfileirando as cópias
        uint64_t bytes=0;
        uint32_t buffers=0;
    };
    using Relogio=std::chrono::steady_clock;
    /**
     * Instante agora; o primeiro trabalho do passo abre o passo.
     *
     * @return Relogio::time_point agora
     * @llmdoc Só registra parede real do HOST; não estima tempo de operadores device.
     */
    Relogio::time_point marcar() {
        const auto t=Relogio::now();
        if(!em_passo_) { inicio_passo_=t;em_passo_=true; }
        return t;
    }
    /**
     * Milissegundos desde t0.
     *
     * @param t0 instante inicial
     * @return double ms
     * @llmdoc Usa relógio monotônico do HOST para os instantes realmente registrados.
     */
    static double desde(Relogio::time_point t0) {
        return std::chrono::duration<double,std::milli>(Relogio::now()-t0).count();
    }
    ExecutorHIP* publicador_=nullptr;
    uint32_t bonus_publicacao_=0;
    /**
     * Ids n-gram de um bloco contíguo de uma requisição, como o preparar_passo os calcula.
     * @param tokens tokens do bloco (1..64)
     * @param contexto dois tokens anteriores ao bloco
     * @return std::vector<int64_t> ids [tokens][16]
     * @throws std::runtime_error: os de engram::ids_ngram (forma do bloco)
     * @llmdoc Inícios {0, tokens}, uma requisição: os mesmos argumentos do preparar_engram_bloco.
     */
    std::vector<int64_t> ids_do_bloco(const std::vector<int64_t>& tokens,const std::array<int64_t,2>& contexto) const {
        const int32_t inicios[2]={0,int32_t(tokens.size())};
        std::vector<int64_t> ids(tokens.size()*engram::CABECAS);
        engram::ids_ngram(tabela_->constantes(),tokens.data(),tokens.size(),inicios,1,contexto.data(),eos_,ids.data());
        return ids;
    }
    /**
     * Leitor antecipado do Engram deste executor, criado no primeiro uso.
     * @return LeitorAntecipadoEngram& leitor sobre a tabela do executor
     * @throws std::runtime_error: executor sem tabela ou thread não criada
     * @llmdoc Só o executor que antecipa ou resolve blocos (verify M4, formas de prefill) cria as threads.
     */
    LeitorAntecipadoEngram& leitor_engram() {
        if(!tabela_) throw std::runtime_error("Engram prefetch reader without a table");
        if(!leitorEngram_) leitorEngram_=std::make_unique<LeitorAntecipadoEngram>(*tabela_);
        return *leitorEngram_;
    }
    /**
     * Corpo comum de preparar_engram_bloco e preparar_engram_bloco_no_fluxo.
     * @param tokens tokens do bloco
     * @param contexto dois tokens anteriores ao bloco
     * @param noFluxo false: engram::preparar_passo (GPU parada); true: engram::preparar_passo_no_fluxo no stream nulo
     * @return void
     * @throws std::runtime_error: executor sem tabela, nível quente ou vínculos, ou os do preparar escolhido
     * @llmdoc Leitura antecipada, ids, inícios {0, tokens} e contagens iguais nos dois modos; só muda a cerca e a espera
     *   da gravação (ENGRAM-FLUXO-DECODE).
     */
    void preparar_engram_bloco_em(const std::vector<int64_t>& tokens,const std::array<int64_t,2>& contexto,bool noFluxo) {
        if(!tabela_ || !quente_ || !ids_ || !slots_) throw std::runtime_error("Engram step without a table, hot tier or bindings");
        const auto t0=marcar();
        if(leitorEngram_) leitorEngram_->aguardar();
        const int32_t inicios[2]={0,int32_t(tokens.size())};
        auto* ids=reinterpret_cast<int64_t*>(ids_);
        auto* slots=reinterpret_cast<int32_t*>(slots_);
        const auto p=noFluxo ?
            engram::preparar_passo_no_fluxo(*tabela_,*quente_,tokens.data(),uint32_t(tokens.size()),inicios,1,
                                            contexto.data(),eos_,ids,slots,nullptr) :
            engram::preparar_passo(*tabela_,*quente_,tokens.data(),uint32_t(tokens.size()),inicios,1,contexto.data(),
                                   eos_,ids,slots);
        faltas+=p.contagem.faltas;acertos+=p.contagem.acertos;
        engram_passo_+=desde(t0);
    }
    Host& h_;
    const std::vector<Ligacao>& ls_;
    const std::vector<uint64_t>& end_;
    const engram::TabelaPLE* tabela_;
    engram::NivelQuente* quente_;
    int64_t eos_;
    uint64_t ids_=0, slots_=0;
    bool em_passo_=false;
    Relogio::time_point inicio_passo_{};
    double engram_passo_=0, escritas_passo_=0, leitura_passo_=0;
    bool abrindo_=false;  ///< entre o primeiro zerar da requisição e o fim do primeiro passo
    Relogio::time_point inicio_abertura_{}, fim_zerar_{};
    SomaAbertura ab_;
    const void* zeros_=nullptr;  ///< origem zerada do zerar (do Host, viva até o fim do processo)
    size_t zeros_bytes_=0;
    uint64_t aberturas_=0;
    std::vector<const Ligacao*> despejar_;
    std::string dir_;
    int32_t de_=0, ate_=-1;
    std::unique_ptr<LeitorAntecipadoEngram> leitorEngram_;  ///< ENGRAM-ANTECIPADO (nulo até o primeiro uso)
    uint32_t* pacoteDispersaoHost_=nullptr;                 ///< A1.3b: pacote contíguo fixado mapeado (HOST)
    uint32_t* pacoteDispersaoGpu_=nullptr;                  ///< A1.3b: visão GPU do pacote fixado
    size_t pacoteDispersaoBytes_=0;
    megakernel::lote::EntradaDispersaoVerifyGPU* planoDispersaoGpu_=nullptr; ///< A1.3b: descritor imutável na GPU
    std::vector<uint32_t> planoDispersaoBuffers_;
    std::vector<uint64_t> planoDispersaoTamanhos_;
    uint32_t planoDispersaoCount_=0;
    bool planoDispersaoMontado_=false;
};

/**
 * Fecha o lote aberto no stream nulo pela conclusão recuperável da sessão.
 *
 * @param h sessão
 * @param nome nome do lote na mensagem de erro (`draft-prefill`, `decode MTP`)
 * @param ultimoGPU recebe o intervalo GPU (hipEvent) do lote, em ms
 * @return FalhaLoteMTP relancavel com o ordinal do lançamento a refazer num TIMEOUT relançável; senão concluído
 * @throws std::runtime_error erro não relançável do lote (latch, controle/visitas, cerca), via mk
 * @llmdoc Única chamada de mk_lote_concluir_recuperavel do serve, usada pelos lotes do draft-prefill e do decode
 *   MTP; refazer cabe a concluir_lote_com_relancamento no dono das entradas.
 */
static FalhaLoteMTP concluir_lote_recuperavel(Host& h,const char* nome,double& ultimoGPU) {
    ResultadoSessao r{};
    FalhaLoteTF falha{};
    mk(mk_lote_concluir_recuperavel(h.s,0,&r,&falha),h.s,(std::string("mk_lote_concluir(")+nome+")").c_str());
    ultimoGPU=double(r.tempo_ms);
    return {falha.recuperavel!=0,falha.lancamento,falha.erro,falha.lancamentos};
}

/**
 * Lote HIP do draft-prefill: entradas do bloco em memória HOST fixada, uma abertura, uma cerca e uma auditoria.
 *
 * @llmdoc D-MI350-12: as microjanelas do bloco (até 257 por bloco M2048) não voltam ao HOST uma a uma. As
 *   entradas (um kernel por janela) e os lançamentos vão em ordem para o stream nulo e o mk_lote_concluir faz a
 *   única cerca. A memória fixada (hipHostMalloc, só HOST, ~50 KiB para M2048) torna as cópias H2D da
 *   janela de fronteira (tokens, comprimentos e hidden anterior) assíncronas de fato e as mantém vivas até a cerca;
 *   tokens e comprimentos das demais janelas vão nos argumentos do kernel de entradas. Uma requisição abre no máximo um lote
 *   por vez; o dono conclui antes de ler o último hidden ou liberar o resíduo do alvo. A conclusão é a recuperável:
 *   um TIMEOUT relançável volta como ordinal para enfileirar_draft_prefill_mtp refazer num lote novo.
 *   DRAFT-PREFILL-UNIDO: a memória fixada tem segmentos_ segmentos disjuntos de um bloco cada; iniciar usa o
 *   segmento 0 e cada anexar o seguinte, para os blocos da requisição irem num lote só (enfileirar_drafts_prefill_
 *   unidos_mtp). Cada sub-bloco de 2048 de uma chamada do alvo é um bloco do lote, e o lote junta o pendente com os
 *   estacionados (um por banco reservado): os segmentos vêm de segmentos_lote.
 */
class LoteDraftPrefillHIP final : public LoteDraftPrefillMTP {
public:
    /** @llmdoc Piso de blocos por lote unido, o valor histórico do caminho legado (3 estacionados mais o pendente). */
    static constexpr size_t SEGMENTOS_LEGADOS=4;
    /**
     * Calcula os segmentos do lote unido para o maior lote que o serve pode montar.
     * @param capacidadeTokens maior chamada do alvo da rota grande (capacidade_tokens_prefill)
     * @param estacionaveis bancos de estacionamento reservados (reservar_residuos_draft, já com o teto
     *   prefill_estacionamento_bancos ou lote_estacionamento_sozinha; 0 sem estacionamento)
     * @return size_t max(SEGMENTOS_LEGADOS, (estacionaveis + 1) · ceil(capacidadeTokens / 2048))
     * @throws Nenhuma
     * @llmdoc O lote unido leva no máximo os estacionados (um por banco) e o pendente, e cada um tem até
     *   ceil(capacidadeTokens / 2048) sub-blocos. Com linhas de 2048 isso é max(4, estacionaveis + 1): o prompt de
     *   mais de 4 blocos deixa de ser recusado por anexar. Na linha única do M8B (sem bancos) fica ceil(N / 2048),
     *   como antes; nos pedaços, (bancos + 1) · ceil(P / 2048). Com o teto de bancos, a linha sem banco livre drena
     *   os estacionados e o pendente num lote, que continua dentro dessa conta.
     */
    static size_t segmentos_lote(uint32_t capacidadeTokens,size_t estacionaveis) noexcept {
        return std::max<size_t>(SEGMENTOS_LEGADOS,(estacionaveis+1)*((size_t(capacidadeTokens)+2047)/2048));
    }
    /**
     * Reserva a memória HOST fixada para `segmentos` blocos do maior tamanho do serve.
     *
     * @param h sessão
     * @param capacidade maior bloco (tokens) de um plano do draft-prefill (prefill_grande; os sub-blocos M8B têm 2048)
     * @param segmentos blocos por lote unido; acima disso anexar recusa
     * @throws std::runtime_error: capacidade ou segmentos nulos, ou hipHostMalloc recusado
     * @llmdoc Não aloca memória de dispositivo; a reserva é HOST fixada, fora do orçamento do Engram. Cada segmento
     *   tem o leiaute de antes (tokens, comprimentos, hidden da fronteira) e começa em múltiplo de 256 bytes.
     */
    LoteDraftPrefillHIP(Host& h,uint32_t capacidade,size_t segmentos):h_(h),capacidade_(capacidade),segmentos_(segmentos) {
        if(!capacidade || !segmentos) throw std::runtime_error("draft-prefill batch without capacity or segments");
        const size_t bytes=size_t(capacidade)*2*sizeof(int32_t)+size_t(REDRAFT_LARGURA_HIDDEN)*sizeof(float);
        passoSegmento_=(bytes+255)/256*256;
        HIPW(hipHostMalloc(&bloco_,passoSegmento_*segmentos_,hipHostMallocDefault));
    }
    LoteDraftPrefillHIP(const LoteDraftPrefillHIP&)=delete;
    LoteDraftPrefillHIP& operator=(const LoteDraftPrefillHIP&)=delete;
    /**
     * Libera a memória fixada depois de esperar um lote ainda aberto (só em desenrolar de falha).
     * @return void
     * @llmdoc O stream nulo é esperado antes do hipHostFree para nenhuma cópia ler memória já liberada.
     */
    ~LoteDraftPrefillHIP() override {
        if(aberto_) (void)hipStreamSynchronize(nullptr);
        if(bloco_) (void)hipHostFree(bloco_);
    }
    /** @copydoc LoteDraftPrefillMTP::iniciar @llmdoc Cópia HOST para o segmento 0 e mk_lote_iniciar no stream nulo. */
    VistaLoteDraftPrefillMTP iniciar(const std::vector<int32_t>& tokens,const std::vector<int32_t>& comprimentos,
                                     const float* anterior) override {
        if(aberto_ || tokens.empty() || tokens.size()>capacidade_ || comprimentos.size()!=tokens.size())
            throw std::runtime_error("draft-prefill batch already open or outside the pinned capacity");
        const auto vista=copiar_segmento(0,tokens,comprimentos,anterior);
        mk(mk_lote_iniciar(h_.s,0),h_.s,"mk_lote_iniciar(draft-prefill)");
        aberto_=true;
        segmentosUsados_=1;
        return vista;
    }
    /** @copydoc LoteDraftPrefillMTP::anexar @llmdoc Só cópia HOST para o próximo segmento; nenhuma chamada HIP. */
    VistaLoteDraftPrefillMTP anexar(const std::vector<int32_t>& tokens,const std::vector<int32_t>& comprimentos,
                                    const float* anterior) override {
        if(!aberto_ || segmentosUsados_>=segmentos_ || tokens.empty() || tokens.size()>capacidade_ ||
           comprimentos.size()!=tokens.size())
            throw std::runtime_error("append to a closed draft-prefill batch, without a free segment or outside the capacity");
        return copiar_segmento(segmentosUsados_++,tokens,comprimentos,anterior);
    }
    /**
     * @copydoc LoteDraftPrefillMTP::concluir
     * @llmdoc Conclusão recuperável no stream nulo (concluir_lote_recuperavel); guarda o hipEvent do lote.
     */
    FalhaLoteMTP concluir() override {
        if(!aberto_) throw std::runtime_error("draft-prefill batch completion without an open batch");
        aberto_=false;
        return concluir_lote_recuperavel(h_,"draft-prefill",ultimo_GPU_ms_);
    }
    /** @copydoc LoteDraftPrefillMTP::ultimo_GPU_ms */
    double ultimo_GPU_ms() const override { return ultimo_GPU_ms_; }

private:
    /**
     * Copia as entradas de um bloco para um segmento da memória fixada.
     * @param segmento índice do segmento (< segmentos_)
     * @param tokens IDs do plano
     * @param comprimentos comprimento por token (mesmo tamanho)
     * @param anterior hidden HOST da fronteira ou nulo
     * @return VistaLoteDraftPrefillMTP ponteiros para dentro do segmento
     * @llmdoc Os mesmos bytes que o iniciar de antes copiava, no leiaute de antes, só deslocados para o segmento.
     */
    VistaLoteDraftPrefillMTP copiar_segmento(size_t segmento,const std::vector<int32_t>& tokens,
                                             const std::vector<int32_t>& comprimentos,const float* anterior) {
        int32_t* destinoTokens=reinterpret_cast<int32_t*>(static_cast<unsigned char*>(bloco_)+segmento*passoSegmento_);
        int32_t* destinoComprimentos=destinoTokens+capacidade_;
        float* destinoAnterior=reinterpret_cast<float*>(destinoComprimentos+capacidade_);
        std::memcpy(destinoTokens,tokens.data(),tokens.size()*sizeof(int32_t));
        std::memcpy(destinoComprimentos,comprimentos.data(),comprimentos.size()*sizeof(int32_t));
        if(anterior) std::memcpy(destinoAnterior,anterior,size_t(REDRAFT_LARGURA_HIDDEN)*sizeof(float));
        return {destinoTokens,destinoComprimentos,anterior ? destinoAnterior : nullptr};
    }

    Host& h_;
    size_t capacidade_;
    size_t segmentos_;              ///< blocos por lote unido
    size_t passoSegmento_=0;        ///< bytes entre segmentos (um bloco cada), múltiplo de 256
    size_t segmentosUsados_=0;      ///< segmentos do lote aberto
    void* bloco_=nullptr;           ///< memória HOST fixada: segmentos_ × (tokens, comprimentos e hidden da fronteira)
    bool aberto_=false;
    double ultimo_GPU_ms_=0;
};

/**
 * Lote HIP do decode MTP: memória HOST fixada do passo e a fronteira mk_lote_iniciar/mk_lote_concluir no stream nulo.
 *
 * @llmdoc As cópias do passo (escritas de token/hidden/comprimentos, cópias D2D entre drafts, leituras do aceite)
 *   saem da AreaFixadaDecodeMTP, alocada por hipHostMalloc, então são assíncronas de fato. O stream é o nulo, o mesmo
 *   do lote do draft-prefill: os grafos dos prefixos M1..M3 (re-draft e draft-prefill) e os do draft, verify e
 *   publicação sempre lançam nele com o lote ligado, sem alternar o mesmo executável entre streams. A conclusão é a
 *   recuperável (mk_lote_concluir_recuperavel): um TIMEOUT relançável volta como ordinal para o laço refazer.
 *   DRAFTS-ANTECIPADOS: o laço pode fechar o lote antes (fechar: mk_lote_fechar e envio sem espera) e concluí-lo só
 *   na linha `mtp` seguinte.
 */
class LoteDecodeMTPHIP final : public LoteDecodeMTP {
public:
    /**
     * Reserva a memória HOST fixada do passo.
     *
     * @param h sessão
     * @throws std::runtime_error: hipHostMalloc recusado
     * @llmdoc Não aloca memória de dispositivo (~200 KiB HOST fixados, fora do orçamento do Engram).
     */
    explicit LoteDecodeMTPHIP(Host& h):h_(h) {
        void* bloco=nullptr;
        HIPW(hipHostMalloc(&bloco,sizeof(AreaFixadaDecodeMTP),hipHostMallocDefault));
        area_=new(bloco) AreaFixadaDecodeMTP();
    }
    LoteDecodeMTPHIP(const LoteDecodeMTPHIP&)=delete;
    LoteDecodeMTPHIP& operator=(const LoteDecodeMTPHIP&)=delete;
    /**
     * Libera a memória fixada depois de esperar o stream nulo.
     * @return void
     * @llmdoc O stream nulo é esperado antes do hipHostFree para nenhuma cópia tocar memória já liberada: um lote ainda
     *   aberto (desenrolar de falha) ou as cópias das entradas antecipadas do verify, que ficam atrás da auditoria de um
     *   lote de drafts já concluído e descartado (ENTRADAS-VERIFY-ANTECIPADAS). As áreas auxiliares do B4 não são
     *   liberadas se a cerca falhar; a falha fica registrada no stderr da troca.
     */
    ~LoteDecodeMTPHIP() override {
        if(area_) {
            const auto estado=hipStreamSynchronize(nullptr);
            if(areasAuxiliares_.empty() || estado==hipSuccess) {
                for(void* area:areasAuxiliares_) (void)hipHostFree(area);
                (void)hipHostFree(area_);
            } else std::fprintf(stderr,"B4 batch pinned areas retained: %s\n",hipGetErrorString(estado));
        }
    }
    /**
     * Reserva uma área fixada no mesmo ciclo de vida da fila real.
     * @param bytes extensão da área
     * @return Endereço HOST fixado
     * @throws std::runtime_error Alocação HIP recusada
     * @llmdoc A área sobrevive ao coordenador e às cópias dele no fluxo nulo.
     */
    void* alocar_area_auxiliar(size_t bytes) {
        areasAuxiliares_.push_back(nullptr);
        HIPW(hipHostMalloc(&areasAuxiliares_.back(),bytes,hipHostMallocDefault));
        return areasAuxiliares_.back();
    }
    /** @copydoc LoteDecodeMTP::iniciar @llmdoc mk_lote_iniciar no stream nulo. */
    void iniciar() override {
        if(aberto_) throw std::runtime_error("MTP decode batch already open");
        mk(mk_lote_iniciar(h_.s,0),h_.s,"mk_lote_iniciar(decode MTP)");
        aberto_=true;
    }
    /**
     * @copydoc LoteDecodeMTP::concluir
     * @llmdoc Conclusão recuperável no stream nulo (concluir_lote_recuperavel); guarda o hipEvent do lote e devolve
     *   o ordinal do lançamento relançável que a sessão identificou.
     */
    FalhaLoteMTP concluir() override {
        if(!aberto_) throw std::runtime_error("MTP decode batch completion without an open batch");
        aberto_=false;
        return concluir_lote_recuperavel(h_,"decode MTP",ultimo_GPU_ms_);
    }
    /**
     * @copydoc LoteDecodeMTP::fechar
     * @llmdoc mk_lote_fechar no stream nulo (fim e leituras da auditoria enfileiradas) e envio sem espera do stream
     *   nulo (prefill_denso::enviar_fluxo_sem_espera, o hipStreamQuery que tira o lote do runtime): a GPU começa os
     *   lançamentos enquanto o HOST segue. A conclusão seguinte é a de sempre (concluir_lote_recuperavel).
     */
    void fechar() override {
        if(!aberto_) throw std::runtime_error("MTP decode batch close without an open batch");
        mk(mk_lote_fechar(h_.s,0),h_.s,"mk_lote_fechar(decode MTP)");
        megakernel::prefill_denso::enviar_fluxo_sem_espera(nullptr);
    }
    /** @copydoc LoteDecodeMTP::aberto */
    bool aberto() const override { return aberto_; }
    /** @copydoc LoteDecodeMTP::ultimo_GPU_ms */
    double ultimo_GPU_ms() const override { return ultimo_GPU_ms_; }
    /** @copydoc LoteDecodeMTP::area */
    AreaFixadaDecodeMTP& area() override { return *area_; }

private:
    Host& h_;
    AreaFixadaDecodeMTP* area_=nullptr;  ///< memória HOST fixada (hipHostMalloc), viva até o destrutor
    std::vector<void*> areasAuxiliares_;  ///< passagem e áreas privadas das vagas B4
    bool aberto_=false;
    double ultimo_GPU_ms_=0;
};

/**
 * CAP da recorrência da GDN do passo: o do programa, conferido contra o `cap=` pedido.
 *
 * @param o opções (cap = 0: o do programa)
 * @param ls ligações do programa
 * @return uint32_t CAP (o pedido, num programa sem GDN)
 * @throws std::runtime_error: os de cap_do_programa ou `cap=` diferente do programa
 * @llmdoc Com CAP diferente do anel do device a segunda dobra lê registros já dobrados (PRIMEIRO-TOKEN, STUBS §14).
 */
uint32_t cap_resolvido(const Opcoes& o,const std::vector<Ligacao>& ls) {
    const int32_t programa=cap_do_programa(ls);
    if(programa && o.cap && o.cap!=uint32_t(programa))
        throw std::runtime_error("cap="+std::to_string(o.cap)+" differs from the program GDN CAP ("+std::to_string(programa)+")");
    return programa ? uint32_t(programa) : o.cap;
}

/**
 * Séries passo a passo de um executor do serve (opção series=1), impressas depois do último passo.
 *
 * @param nome prefixo das séries (ex.: "m1", "draft_m1")
 * @param ex executor
 * @return void
 * @llmdoc Uma linha `SERIE <nome>.<série> n=<N> ms=<v0>,<v1>,...` por série (tempo_hipEvent, parede, sobra e passo
 *   do host), na ordem dos lançamentos. Fora de toda medição: só formata o que já foi medido.
 */
void imprimir_series(const char* nome,const ExecutorHIP& ex) {
    const std::pair<const char*,const Serie*> todas[]={{"tempo_hipEvent",&ex.ms},{"parede_replay",&ex.parede},
        {"sobra_replay",&ex.sobra_replay},{"passo_host",&ex.passo_host}};
    for(const auto& [serie,s]:todas) {
        std::string linha=std::string("SERIE ")+nome+"."+serie+" n="+std::to_string(s->v.size())+" ms=";
        char b[32];
        for(size_t i=0;i<s->v.size();++i) { std::snprintf(b,sizeof b,i ? ",%.4f" : "%.4f",s->v[i]);linha+=b; }
        std::printf("%s\n",linha.c_str());
    }
    std::fflush(stdout);
}

/**
 * Endereços de uma cópia compacta da cabeça podada dos drafts unidos e dos contadores da conferência dela.
 * @llmdoc Os destinos são os bancos global.draft.cabeca_podada.{peso,escala,mapa} dos drafts unidos de um B1 (servir_mtp)
 *   ou de uma vaga do lote (preparar_cabeca_podada_lote); a origem é a lm_head INT8 completa e as escalas F32 dela.
 *   `divergencias` aponta para U32[2] reservados pelo chamador.
 */
struct DestinoCabecaPodada {
    uint64_t pesoCompleto=0,escalaCompleta=0,pesoDestino=0,escalaDestino=0,mapaDestino=0,divergencias=0;
};

/**
 * Compacta no stream nulo `numLinhas` linhas da cabeça podada a partir da linha `primeira`, pelo mapa já gravado no
 * dispositivo, e, se pedido, confere a cópia por igualdade de bits.
 * @param d endereços da cópia compacta (pesos de origem e de destino alinhados a 16 B)
 * @param primeira primeira linha da faixa no banco compacto e no mapa
 * @param numLinhas linhas da faixa
 * @param conferir verdadeiro: zera os contadores, roda conferir_compactacao_faixa e espera o dispositivo
 * @param sincronizarAntes verdadeiro: espera o dispositivo antes de lançar a cópia
 * @return void
 * @throws std::runtime_error HIP recusou um lançamento ou a conferência achou byte de peso ou escala divergente
 * @llmdoc A1.4: preparar_pesos_faixa (cabeca_podada.h) copia linha a linha em uint4 os mesmos bytes que preparar_pesos
 *   copia byte a byte. Sem conferir nem sincronizarAntes, nada espera: a cópia fica na fila do stream nulo. Contrato
 *   de ordem: todo leitor dos bancos global.draft.cabeca_podada.* lança no stream nulo ou espera o stream nulo antes
 *   de lançar noutro stream. Os leitores são os executores dedicados do lote — ExecutorDraftLoteHIP e
 *   ExecutorRedraftAvulsoHIP (executor_draft_m16_hip.h) e ExecutorAdaptativoB1HIP (executor_verify_adaptativo_hip.h) —
 *   que recebem os bancos da vaga e a base comum (servir_lote_justaposto.h) e lançam seus grafos com hipGraphLaunch no
 *   stream nulo; o stream non-blocking deles só serve para a captura.
 *   Um executor novo que leia esses bancos, ou um destes que passe a lançar noutro stream, precisa esperar o stream
 *   nulo antes, ou a cauda da requisição anterior (ou uma cópia pela metade) é lida.
 */
inline void compactar_faixa_cabeca_podada(const DestinoCabecaPodada& d,uint64_t primeira,uint32_t numLinhas,bool conferir,
                                          bool sincronizarAntes) {
    if(sincronizarAntes) HIPW(hipDeviceSynchronize());
    const auto* mapa=reinterpret_cast<const int32_t*>(d.mapaDestino)+primeira;
    auto* dstPesos=reinterpret_cast<uint4*>(d.pesoDestino+primeira*dimensoes_modelo::OCULTO);
    auto* dstEscalas=reinterpret_cast<float*>(d.escalaDestino)+primeira;
    hipLaunchKernelGGL(::megakernel::draft_podado::preparar_pesos_faixa,dim3(80),dim3(256),0,nullptr,
        reinterpret_cast<const uint4*>(d.pesoCompleto),reinterpret_cast<const float*>(d.escalaCompleta),
        mapa,numLinhas,dstPesos,dstEscalas);
    HIPW(hipGetLastError());
    if(conferir) {
        HIPW(hipMemsetAsync(reinterpret_cast<void*>(d.divergencias),0,8,nullptr));
        hipLaunchKernelGGL(::megakernel::draft_podado::conferir_compactacao_faixa,dim3(80),dim3(256),0,nullptr,
            reinterpret_cast<const uint4*>(d.pesoCompleto),reinterpret_cast<const uint32_t*>(d.escalaCompleta),
            mapa,numLinhas,dstPesos,reinterpret_cast<const uint32_t*>(dstEscalas),
            reinterpret_cast<uint32_t*>(d.divergencias));
        HIPW(hipGetLastError());
        std::array<uint32_t,2> contagem{};
        HIPW(hipMemcpy(contagem.data(),reinterpret_cast<const void*>(d.divergencias),8,hipMemcpyDeviceToHost));
        HIPW(hipDeviceSynchronize());
        if(contagem[0] || contagem[1])
            throw std::runtime_error("pruned head of draft-passo-m1x3: compaction diverged in weights/scales");
    }
}

/**
 * Monta a cauda guiada pelo texto da cabeça podada no caminho rápido (A1.4), comum ao B1 e às vagas do lote.
 * @param d endereços da cópia compacta (pesos de origem e de destino alinhados a 16 B)
 * @param base seleção fixa da cabeça podada, IDs crescentes e sem repetição
 * @param cauda linhas da cauda (CAUDA_TEXTO)
 * @param primeiraCauda linha do banco onde a cauda começa (base.size() com a cópia inteira; 0 com somente_cauda)
 * @param vocabLogico limite exclusivo dos tokens aceitos no prompt
 * @param conferir draft_selecao_conferir: confere a cauda e espera o dispositivo em toda requisição
 * @return std::function<void(const std::vector<int32_t>&)> cauda da requisição, a partir dos tokens do prompt
 * @throws std::runtime_error vocabulário lógico fora do intervalo, pesos desalinhados a 16 B, memória fixada ou
 *   evento recusados pelo HIP
 * @llmdoc A cauda devolvida lança std::runtime_error para token fora de [0, vocabLogico) antes de qualquer trabalho
 *   na GPU. Escolhe os IDs do prompt fora da seleção por ocorrências decrescentes, ID crescente no empate, até `cauda`;
 *   grava-os crescentes e completa com cópias do último (ou do último da seleção, sem nenhum). É o mesmo conjunto e a
 *   mesma ordem do caminho legado (std::map + stable_sort por contagem): a ordem por (contagem decrescente, ID
 *   crescente) é total porque os IDs são distintos. Contagem por tabela direta O(P), mapa numa área fixada e
 *   hipMemcpyAsync só da cauda no stream nulo, seguida de compactar_faixa_cabeca_podada sobre as `cauda` linhas, sem
 *   espera. A área fixada só é regravada depois do evento da cópia anterior. A linha `draft cabeca_texto` do stderr
 *   só traz `pesos_divergentes=0 escalas_divergentes=0` quando a cauda foi conferida (conferir verdadeiro, e a
 *   divergência lança antes da linha); sem conferência, traz `conferida=nao`.
 */
inline std::function<void(const std::vector<int32_t>&)> montar_cauda_texto_podada(const DestinoCabecaPodada& d,
    const std::vector<int32_t>& base,uint64_t cauda,uint64_t primeiraCauda,int64_t vocabLogico,bool conferir) {
    if(vocabLogico<=0 || vocabLogico>int64_t(dimensoes_modelo::VOCABULARIO))
        throw std::runtime_error("guided tail of the draft head: logical vocabulary out of range");
    if(d.pesoCompleto%16!=0 || d.pesoDestino%16!=0)
        throw std::runtime_error("16 B alignment required for the uint4 copy of the pruned head (A1.4)");
    struct EstadoCaudaRapida {
        std::vector<uint8_t> na_base;
        std::vector<uint32_t> contagem;
        std::vector<int32_t> tocados;
        std::vector<std::pair<int32_t,uint32_t>> fora;
        int32_t* mapaCaudaFixado=nullptr;
        hipEvent_t eventoCauda=nullptr;
        bool eventoPendente=false;
        ~EstadoCaudaRapida() {
            if(eventoPendente && eventoCauda) (void)hipEventSynchronize(eventoCauda);
            if(eventoCauda) (void)hipEventDestroy(eventoCauda);
            if(mapaCaudaFixado) (void)hipHostFree(mapaCaudaFixado);
        }
    };
    auto st=std::make_shared<EstadoCaudaRapida>();
    st->na_base.assign(size_t(vocabLogico),0);
    st->contagem.assign(size_t(vocabLogico),0);
    for(const int32_t id:base) if(id>=0 && int64_t(id)<vocabLogico) st->na_base[size_t(id)]=1;
    HIPW(hipHostMalloc(reinterpret_cast<void**>(&st->mapaCaudaFixado),size_t(cauda)*sizeof(int32_t),hipHostMallocDefault));
    HIPW(hipEventCreateWithFlags(&st->eventoCauda,hipEventDisableTiming));
    return [st,base,cauda,primeiraCauda,vocabLogico,d,conferir](const std::vector<int32_t>& prompt) {
        st->tocados.clear();
        for(const int32_t t:prompt) {
            if(t<0 || int64_t(t)>=vocabLogico)
                throw std::runtime_error("guided tail of the draft head: token outside the logical vocabulary");
            if(!st->na_base[size_t(t)]) {
                if(st->contagem[size_t(t)]++==0) st->tocados.push_back(t);
            }
        }
        st->fora.clear();
        st->fora.reserve(st->tocados.size());
        for(const int32_t t:st->tocados) {
            st->fora.emplace_back(t,st->contagem[size_t(t)]);
            st->contagem[size_t(t)]=0;
        }
        const auto cmp=[](const std::pair<int32_t,uint32_t>& a,const std::pair<int32_t,uint32_t>& b) {
            return a.second!=b.second ? a.second>b.second : a.first<b.first;
        };
        const uint64_t usados=std::min<uint64_t>(cauda,st->fora.size());
        if(st->fora.size()>cauda) std::partial_sort(st->fora.begin(),st->fora.begin()+ptrdiff_t(cauda),st->fora.end(),cmp);
        else std::sort(st->fora.begin(),st->fora.end(),cmp);
        if(st->eventoPendente) {
            HIPW(hipEventSynchronize(st->eventoCauda));
            st->eventoPendente=false;
        }
        for(uint64_t i=0;i<usados;++i) st->mapaCaudaFixado[i]=st->fora[size_t(i)].first;
        std::sort(st->mapaCaudaFixado,st->mapaCaudaFixado+usados);
        const int32_t preenchimento=usados ? st->mapaCaudaFixado[usados-1] : base.back();
        for(uint64_t i=usados;i<cauda;++i) st->mapaCaudaFixado[i]=preenchimento;
        HIPW(hipMemcpyAsync(reinterpret_cast<int32_t*>(d.mapaDestino)+primeiraCauda,st->mapaCaudaFixado,
                            size_t(cauda)*sizeof(int32_t),hipMemcpyHostToDevice,nullptr));
        HIPW(hipEventRecord(st->eventoCauda,nullptr));
        st->eventoPendente=true;
        compactar_faixa_cabeca_podada(d,primeiraCauda,uint32_t(cauda),conferir,false);
        std::fprintf(stderr,"draft head_text prompt=%zu outside_selection=%zu tail=%llu used=%llu truncated=%llu %s%s\n",
            prompt.size(),st->fora.size(),(unsigned long long)cauda,(unsigned long long)usados,
            (unsigned long long)(st->fora.size()-usados),
            conferir ? "weights_mismatched=0 scales_mismatched=0" : "checked=no",marca_sequencia_stderr());
    };
}

/**
 * Reservas reais da rota externa, adquiridas antes do dimensionamento Engram.
 * @llmdoc Buffers pertencem à sessão, sem liberação própria ou nova alocação
 *   por pedido. Eventos são descritores HIP; a cadeia conclui antes de retornar.
 */
struct ReservaPrefillGrandeHIP {
    uint64_t arena=0, bytes=0, logits=0, diagnosticoRota=0;
    moe_grande::VistaHCMOE reservaHC{};  ///< tabelas/controle próprios, somente nos modos HC/norma explícitos
    uint64_t extrasE3=0, bytesExtrasE3=0;  ///< reserva E3 adquirida antes de dimensionar Engram
    hipEvent_t inicio=nullptr, fim=nullptr;
    /** @llmdoc Carimbos da abertura do bloco (só instrumentação): marcador próprio e palavras HOST fixadas/mapeadas
     *   onde o kernel de carimbo grava o relógio de parede da GPU; saem no destrutor. */
    hipEvent_t eventoCarimbo=nullptr;
    unsigned long long* carimbosHOST=nullptr;
    unsigned long long* carimbosDispositivo=nullptr;
    double nsPorTiqueGPU=0.0;  ///< 1e6 / hipDeviceAttributeWallClockRate (kHz)
    /** @llmdoc prefill_tokens=fixados: área HOST fixada (hipHostMalloc) de capacidade prefill_grande tokens I64, de
     *   onde sai o H2D dos tokens de cada bloco; reservada antes do Engram e viva até o fim do processo. */
    int64_t* tokensFixados=nullptr;
    std::vector<uint64_t> residuosDraftEstacionado;  ///< bancos dos draft-prefill estacionados (vazio: desligado)
    uint64_t bytesResiduoDraft=0;                    ///< capacidade de cada banco estacionado
    /**
     * Reserva todos os bancos e os eventos da rota explicitamente selecionada.
     * @param h sessão proprietária das alocações
     * @param o capacidade, grades e diagnóstico pedidos
     * @return reserva vazia quando a rota está explicitamente desligada
     * @throws std::runtime_error dimensionamento, alocação ou criação de evento recusados
     * @llmdoc Não usa contador de memória livre como substituto da alocação real.
     *   Registros conserva os 486 handles e a consulta pré-Engram, sem habilitar
     *   coleta temporal, tabela de etapas ou testemunhos de roteamento por classe.
     *   A variante sem temporização muda somente a aquisição dos eventos adicionais
     *   com hipEventDisableTiming; os dois eventos globais permanecem temporizados.
     *   A faixa prévia conserva essa aquisição, mas concentra registros antes da
     *   antecipação sob guarda, sem cercas novas ou liberação antecipada da pendência.
     *   Etapas amostradas reserva486handles temporizados, divide433/53registros
     *   e coleta52recortes; logits opt-in continuam realmente alocados pré-Engram.
     *   Produtores QSA preserva reservas499 e usa controle maior com três tabelas
     *   próprias alinhadas256, sem memset de tabelas; declara todos os bytes e
     *   os67lançamentos novos somente p0, além dos5diagnósticos históricos.
     *   Publicação535 ocupa5024bytes no mesmo banco de controle280320; o destino
     *   HOST5056bytes fica noheap sob a mesma retenção516, sem12ªalocaçãoGPU.
     *   Declara o mesmo kernelopt-in antesHIPmemset, mas semeia/relê64sentinelas
     *   em anteriores[0..63] do controleDISJUNTO, sem tocar a arena dos contadores.
     *   Conserva máscara independente8B. O kernelposterior salva snapshot, depois
     *   inicializa explicitamente64contadores e marca presença, nos dois blocos
     *   p0/p2048 deM2048 da atenção3. Nenhuma cerca ou produtor507 novo é criado.
     */
    ReservaPrefillGrandeHIP(Host& h,const Opcoes& o) {
        if(!o.prefill_grande) return;
        hipFuncAttributes modulo{};
        HIPW(hipFuncGetAttributes(&modulo,reinterpret_cast<const void*>(prefill_grande::expandir_embedding)));
        bytes=bytes_arena_prefill_grande(o.prefill_grande,o.contexto,o.prefill_blocos);
        if(o.prefill_M8B_maximo) {
            bytes=bytes_arena_prefill_com_M8B(o.prefill_grande,o.prefill_M8B_maximo,o.contexto,o.prefill_blocos);
            std::printf("serve arena_M8B reserve_pre_Engram=yes max=%u block_legacy=%u bytes=%llu\n",
                o.prefill_M8B_maximo,o.prefill_grande,(unsigned long long)bytes);
        }
        arena=mk_alocar(h.s,bytes);
        if(!arena) throw std::runtime_error(std::string("arena prefill grande: ")+mk_erro(h.s));
        if(!o.despejo.empty()) {
            logits=mk_alocar(h.s,prefill_grande::alinhar_bytes(static_cast<unsigned long long>(dimensoes_modelo::VOCABULARIO)*4));
            if(!logits) throw std::runtime_error(std::string("logits prefill grande: ")+mk_erro(h.s));
        }
        if(!o.prefill_NPU.empty()) {
#if defined(_WIN32) || defined(MK395_COM_NPU_E3)
            const auto politica=politica_prefill_E3(o);
            bytesExtrasE3=prefill_grande::alinhar_bytes(prefill_grande::npu::bytes_reserva_E3(politica,o.prefill_grande));
            extrasE3=mk_alocar(h.s,bytesExtrasE3);
            if(!extrasE3) throw std::runtime_error(std::string("prefill E3 reservation: ")+mk_erro(h.s));
            std::printf("serve reserve_E3_before_engram=%llu BO_XRT_E3=%llu max=%u\n",(unsigned long long)bytesExtrasE3,
                (unsigned long long)prefill_grande::npu::bytes_BO_reserva_E3(politica,o.prefill_grande),o.prefill_grande);
#else
            throw std::runtime_error("prefill_NPU unavailable in this build without XRT/NPU; use the GPU_declarada route (--no-npu)");
#endif
        }
        HIPW(hipEventCreate(&inicio));HIPW(hipEventCreate(&fim));
        HIPW(hipEventCreate(&eventoCarimbo));
        HIPW(hipHostMalloc(reinterpret_cast<void**>(&carimbosHOST),
            host_win::PALAVRAS_CARIMBO_GPU*sizeof(unsigned long long),hipHostMallocMapped|hipHostMallocCoherent));
        HIPW(hipHostGetDevicePointer(reinterpret_cast<void**>(&carimbosDispositivo),carimbosHOST,0));
        {
            int dispositivo=0,kHz=0;
            HIPW(hipGetDevice(&dispositivo));
            HIPW(hipDeviceGetAttribute(&kHz,hipDeviceAttributeWallClockRate,dispositivo));
            if(kHz<=0) throw std::runtime_error("GPU wall clock without a frequency for the opening stamps");
            nsPorTiqueGPU=1e6/double(kHz);
            // Só a reserva: o custo por bloco sai na linha `serve carimbos_abertura ligados=sim` do configurar_carimbos,
            // quando o serve liga os carimbos.
            std::printf("serve stamps_opening reserve_pre_Engram=yes words_HOST=%u clock_GPU_kHz=%d banks_of_model_touched=0 on=only_with_configure_stamps\n",
                host_win::PALAVRAS_CARIMBO_GPU,kHz);
        }
        {
            const uint32_t capacidadeTokens=capacidade_tokens_prefill(o);
            HIPW(hipHostMalloc(reinterpret_cast<void**>(&tokensFixados),size_t(capacidadeTokens)*sizeof(int64_t),
                               hipHostMallocDefault));
            std::printf("serve tokens_pinned reserve_pre_Engram=yes capacity=%u bytes=%llu\n",capacidadeTokens,
                (unsigned long long)(uint64_t(capacidadeTokens)*sizeof(int64_t)));
        }
        if(o.perfil_prefill!="desligado") {
            h.perfilPrefill=std::make_shared<prefill_grande::PerfilEtapasPrefill>(&h,reter_prefill_pendente_HOST,
                o.perfil_prefill=="reserva",
                o.perfil_prefill=="registros" || o.perfil_prefill=="registros_sem_temporizacao",
                o.perfil_prefill=="registros_sem_temporizacao" || o.perfil_prefill=="registros_faixa_previa",
                o.perfil_prefill=="registros_faixa_previa",
                o.perfil_prefill=="etapas_amostradas" || o.perfil_prefill=="etapas_amostradas_HOST_E3",
                o.perfil_prefill=="subetapas_amostradas_HOST_E3");
            if(o.diagnostico_prefill_MOE=="primeira_rota") {
                const auto bytesControle=prefill_grande::alinhar_bytes(sizeof(moe_grande::ControleDiagnosticoMOE));
                diagnosticoRota=mk_alocar(h.s,bytesControle);
                if(!diagnosticoRota) throw std::runtime_error(std::string("MoE diagnostic control: ")+mk_erro(h.s));
                std::printf("prefill_routing reserve_real_before_Engram=%llu bytes_logical=%zu first_writers_per_class=2 classes=ID_REPETIDO,PESO_INVALIDO padding_legacy_used=no zeroings_additional=0 copies_D2H_additional=0 fences_additional=0 perturbation_possible=yes summaries_GPU=input_BF16_2560,logits_F32_512 boundary=after_tail_in_count_routes_before_reuse operands_original=not_certified corruption_transient_previous=not_excluded\n",
                    (unsigned long long)bytesControle,sizeof(moe_grande::ControleDiagnosticoMOE));
            } else if(o.diagnostico_prefill_MOE=="HC_camada3") {
                const auto bytesControle=prefill_grande::alinhar_bytes(sizeof(moe_grande::ControleDiagnosticoHCMOE));
                const auto bytesTabela=prefill_grande::alinhar_bytes(prefill_grande::multiplicar_bytes(
                    o.prefill_grande,sizeof(moe_grande::RegistroHCMOE)));
                const auto controle=mk_alocar(h.s,bytesControle);
                if(!controle) throw std::runtime_error(std::string("HC_camada3 control: ")+mk_erro(h.s));
                const auto tabela=mk_alocar(h.s,bytesTabela);
                if(!tabela) throw std::runtime_error(std::string("HC_camada3 table: ")+mk_erro(h.s));
                reservaHC={reinterpret_cast<moe_grande::RegistroHCMOE*>(tabela),
                    reinterpret_cast<moe_grande::ControleDiagnosticoHCMOE*>(controle),
                    size_t(bytesTabela),size_t(bytesControle),o.prefill_grande,{}};
                diagnosticoRota=reinterpret_cast<uint64_t>(&reservaHC.controle->rotas);
                std::printf("prefill_HC modo=HC_camada3 reserve_pre_Engram=yes outside_arena_per_phases=yes alignment=256 capacity_tokens=%u record_bytes=%zu table_bytes_logical=%zu table_bytes_reserved=%llu control_bytes_logical=%zu control_bytes_reserved=%llu reserve_total_bytes=%llu kernels_additional_per_block=2 zeroings_additional=0 table_memset_bytes=0 control_memset_bytes_per_block=%zu copies_D2H_additional=0 control_D2H_bytes_per_block=%zu fences_additional=0 summaries_GPU=normed_BF16_10240,low_BF16_320,X_BF16_2560 layer=3 only_HC_MoE=yes association=vencedoresCAS_dynamic operands_original=not_certified corruption_transient=not_excluded perturbation_possible=yes neutrality=not_declared\n",
                    o.prefill_grande,sizeof(moe_grande::RegistroHCMOE),size_t(o.prefill_grande)*sizeof(moe_grande::RegistroHCMOE),
                    (unsigned long long)bytesTabela,sizeof(moe_grande::ControleDiagnosticoHCMOE),
                    (unsigned long long)bytesControle,(unsigned long long)prefill_grande::somar_bytes(bytesControle,bytesTabela),
                    sizeof(moe_grande::ControleDiagnosticoHCMOE),sizeof(moe_grande::ControleDiagnosticoHCMOE));
            } else if(o.diagnostico_prefill_MOE=="norma_HC_camada3") {
                const auto bytesControle=prefill_grande::alinhar_bytes(sizeof(moe_grande::ControleDiagnosticoNormaHCMOE));
                const auto bytesTabelaHC=prefill_grande::alinhar_bytes(prefill_grande::multiplicar_bytes(
                    o.prefill_grande,sizeof(moe_grande::RegistroHCMOE)));
                const auto bytesTabelaNorma=prefill_grande::alinhar_bytes(prefill_grande::multiplicar_bytes(
                    o.prefill_grande,sizeof(moe_grande::RegistroNormaHCMOE)));
                const auto bytesPeso=prefill_grande::alinhar_bytes(sizeof(moe_grande::RegistroPesoNormaHCMOE));
                const auto controle=mk_alocar(h.s,bytesControle);
                if(!controle) throw std::runtime_error(std::string("norma_HC_camada3 control: ")+mk_erro(h.s));
                const auto tabelaHC=mk_alocar(h.s,bytesTabelaHC);
                if(!tabelaHC) throw std::runtime_error(std::string("HC table of norm mode: ")+mk_erro(h.s));
                const auto tabelaNorma=mk_alocar(h.s,bytesTabelaNorma);
                if(!tabelaNorma) throw std::runtime_error(std::string("per-token norm table: ")+mk_erro(h.s));
                const auto peso=mk_alocar(h.s,bytesPeso);
                if(!peso) throw std::runtime_error(std::string("shared summary of the norm weight: ")+mk_erro(h.s));
                auto* controleNorma=reinterpret_cast<moe_grande::ControleDiagnosticoNormaHCMOE*>(controle);
                reservaHC={reinterpret_cast<moe_grande::RegistroHCMOE*>(tabelaHC),&controleNorma->HC,
                    size_t(bytesTabelaHC),size_t(bytesControle),o.prefill_grande,{},
                    reinterpret_cast<moe_grande::RegistroNormaHCMOE*>(tabelaNorma),
                    reinterpret_cast<moe_grande::RegistroPesoNormaHCMOE*>(peso),controleNorma,
                    size_t(bytesTabelaNorma),size_t(bytesPeso)};
                diagnosticoRota=reinterpret_cast<uint64_t>(&controleNorma->HC.rotas);
                const auto bytesTotais=prefill_grande::somar_bytes(prefill_grande::somar_bytes(bytesControle,bytesTabelaHC),
                    prefill_grande::somar_bytes(bytesTabelaNorma,bytesPeso));
                std::printf("prefill_norm modo=norma_HC_camada3 reserve_pre_Engram=yes outside_arena_per_phases=yes alignment=256 capacity_tokens=%u record_HC_bytes=%zu table_HC_bytes_logical=%zu table_HC_bytes_reserved=%llu record_norm_bytes=%zu table_norm_bytes_logical=%zu table_norm_bytes_reserved=%llu weight_bytes_logical=%zu weight_bytes_reserved=%llu control_bytes_logical=%zu control_bytes_reserved=%llu reserve_total_bytes=%llu kernels_diagnostics_per_block=4 kernels_HC_per_block=2 kernels_norm_per_block=2 zeroings_additional=0 tables_memset_bytes=0 control_memset_bytes_per_block=%zu copies_D2H_additional=0 control_D2H_bytes_per_block=%zu fences_additional=0 branches=4 elements_per_branch=2560 injection=F32_M_4 output_QSA=F32_M_2560_shared_between_branches weight_norm=F32_4_2560_sweep_single_per_call layer=3 only_HC_MoE=yes snapshots_HC_and_post_tail=preserved association=same_vencedoresCAS_dynamic operands_original=not_certified corruption_transient=not_excluded perturbation_possible=yes neutrality=not_declared\n",
                    o.prefill_grande,sizeof(moe_grande::RegistroHCMOE),size_t(o.prefill_grande)*sizeof(moe_grande::RegistroHCMOE),
                    (unsigned long long)bytesTabelaHC,sizeof(moe_grande::RegistroNormaHCMOE),
                    size_t(o.prefill_grande)*sizeof(moe_grande::RegistroNormaHCMOE),(unsigned long long)bytesTabelaNorma,
                    sizeof(moe_grande::RegistroPesoNormaHCMOE),(unsigned long long)bytesPeso,
                    sizeof(moe_grande::ControleDiagnosticoNormaHCMOE),(unsigned long long)bytesControle,
                    (unsigned long long)bytesTotais,sizeof(moe_grande::ControleDiagnosticoNormaHCMOE),
                    sizeof(moe_grande::ControleDiagnosticoNormaHCMOE));
            } else if(o.diagnostico_prefill_MOE=="projecao_QSA_HC_camada3") {
                const auto bytesControle=prefill_grande::alinhar_bytes(sizeof(moe_grande::ControleDiagnosticoProjecaoQSAHCMOE));
                const auto bytesTabelaHC=prefill_grande::alinhar_bytes(prefill_grande::multiplicar_bytes(
                    o.prefill_grande,sizeof(moe_grande::RegistroHCMOE)));
                const auto bytesTabelaNorma=prefill_grande::alinhar_bytes(prefill_grande::multiplicar_bytes(
                    o.prefill_grande,sizeof(moe_grande::RegistroNormaHCMOE)));
                const auto bytesPeso=prefill_grande::alinhar_bytes(sizeof(moe_grande::RegistroPesoNormaHCMOE));
                const auto bytesTabelaProjecao=prefill_grande::alinhar_bytes(prefill_grande::multiplicar_bytes(
                    o.prefill_grande,sizeof(moe_grande::RegistroProjecaoQSAHCMOE)));
                const auto bytesEscala=prefill_grande::alinhar_bytes(sizeof(moe_grande::RegistroEscalaProjecaoQSAHCMOE));
                const auto controle=mk_alocar(h.s,bytesControle);
                if(!controle) throw std::runtime_error(std::string("projecao_QSA_HC_camada3 control: ")+mk_erro(h.s));
                const auto tabelaHC=mk_alocar(h.s,bytesTabelaHC);
                if(!tabelaHC) throw std::runtime_error(std::string("HC table of projection mode: ")+mk_erro(h.s));
                const auto tabelaNorma=mk_alocar(h.s,bytesTabelaNorma);
                if(!tabelaNorma) throw std::runtime_error(std::string("norm table of projection mode: ")+mk_erro(h.s));
                const auto peso=mk_alocar(h.s,bytesPeso);
                if(!peso) throw std::runtime_error(std::string("norm weight summary in projection mode: ")+mk_erro(h.s));
                const auto tabelaProjecao=mk_alocar(h.s,bytesTabelaProjecao);
                if(!tabelaProjecao) throw std::runtime_error(std::string("per-token QSA projection table: ")+mk_erro(h.s));
                const auto escala=mk_alocar(h.s,bytesEscala);
                if(!escala) throw std::runtime_error(std::string("shared QSA projection scale: ")+mk_erro(h.s));
                auto* controleProjecao=reinterpret_cast<moe_grande::ControleDiagnosticoProjecaoQSAHCMOE*>(controle);
                reservaHC={reinterpret_cast<moe_grande::RegistroHCMOE*>(tabelaHC),&controleProjecao->norma.HC,
                    size_t(bytesTabelaHC),size_t(bytesControle),o.prefill_grande,{},
                    reinterpret_cast<moe_grande::RegistroNormaHCMOE*>(tabelaNorma),
                    reinterpret_cast<moe_grande::RegistroPesoNormaHCMOE*>(peso),&controleProjecao->norma,
                    size_t(bytesTabelaNorma),size_t(bytesPeso),
                    reinterpret_cast<moe_grande::RegistroProjecaoQSAHCMOE*>(tabelaProjecao),
                    reinterpret_cast<moe_grande::RegistroEscalaProjecaoQSAHCMOE*>(escala),controleProjecao,
                    size_t(bytesTabelaProjecao),size_t(bytesEscala)};
                diagnosticoRota=reinterpret_cast<uint64_t>(&controleProjecao->norma.HC.rotas);
                const auto bytesTotais=prefill_grande::somar_bytes(
                    prefill_grande::somar_bytes(prefill_grande::somar_bytes(bytesControle,bytesTabelaHC),
                        prefill_grande::somar_bytes(bytesTabelaNorma,bytesPeso)),
                    prefill_grande::somar_bytes(bytesTabelaProjecao,bytesEscala));
                const auto bytesLogicos=prefill_grande::somar_bytes(
                    prefill_grande::multiplicar_bytes(o.prefill_grande,sizeof(moe_grande::RegistroHCMOE)+
                        sizeof(moe_grande::RegistroNormaHCMOE)+sizeof(moe_grande::RegistroProjecaoQSAHCMOE)),
                    sizeof(moe_grande::RegistroPesoNormaHCMOE)+sizeof(moe_grande::RegistroEscalaProjecaoQSAHCMOE)+
                        sizeof(moe_grande::ControleDiagnosticoProjecaoQSAHCMOE));
                std::printf("prefill_projection_QSA modo=projecao_QSA_HC_camada3 reserve_pre_Engram=yes outside_arena_per_phases=yes alignment=256 capacity_tokens=%u record_HC_bytes=%zu table_HC_bytes_logical=%zu table_HC_bytes_reserved=%llu record_norm_bytes=%zu table_norm_bytes_logical=%zu table_norm_bytes_reserved=%llu weight_norm_bytes_logical=%zu weight_norm_bytes_reserved=%llu record_projection_bytes=%zu table_projection_bytes_logical=%zu table_projection_bytes_reserved=%llu scale_bytes_logical=%zu scale_bytes_reserved=%llu control_bytes_logical=%zu control_bytes_reserved=%llu reserve_total_bytes_logical=%llu reserve_total_bytes=%llu kernels_diagnostics_per_block=5 kernels_HC_per_block=2 kernels_norm_per_block=2 kernels_projection_per_block=1 zeroings_additional=0 tables_memset_bytes=0 control_memset_bytes_per_block=%zu copies_D2H_additional=0 control_D2H_bytes_per_block=%zu fences_additional=0 input=BF16_M_24_256_combined_with_gate scale=F32_2560_one_sweep_per_call weight_INT8_summary_NF=not_applicable integrity_weight=not_certified layer=3 snapshots_norm_HC_post_tail=preserved association=same_vencedoresCAS_dynamic operands_original=not_certified corruption_transient=not_excluded perturbation_possible=yes neutrality=not_declared\n",
                    o.prefill_grande,sizeof(moe_grande::RegistroHCMOE),size_t(o.prefill_grande)*sizeof(moe_grande::RegistroHCMOE),
                    (unsigned long long)bytesTabelaHC,sizeof(moe_grande::RegistroNormaHCMOE),
                    size_t(o.prefill_grande)*sizeof(moe_grande::RegistroNormaHCMOE),(unsigned long long)bytesTabelaNorma,
                    sizeof(moe_grande::RegistroPesoNormaHCMOE),(unsigned long long)bytesPeso,
                    sizeof(moe_grande::RegistroProjecaoQSAHCMOE),size_t(o.prefill_grande)*sizeof(moe_grande::RegistroProjecaoQSAHCMOE),
                    (unsigned long long)bytesTabelaProjecao,sizeof(moe_grande::RegistroEscalaProjecaoQSAHCMOE),
                    (unsigned long long)bytesEscala,sizeof(moe_grande::ControleDiagnosticoProjecaoQSAHCMOE),
                    (unsigned long long)bytesControle,(unsigned long long)bytesLogicos,(unsigned long long)bytesTotais,
                    sizeof(moe_grande::ControleDiagnosticoProjecaoQSAHCMOE),sizeof(moe_grande::ControleDiagnosticoProjecaoQSAHCMOE));
            } else if(o.diagnostico_prefill_MOE=="publicacao_local_QSA_HC_camada3" ||
                      o.diagnostico_prefill_MOE=="fontes_combinar_QSA_HC_camada3" ||
                      o.diagnostico_prefill_MOE=="produtores_QSA_HC_camada3" ||
                      o.diagnostico_prefill_MOE=="HC_atencao_produtores_QSA_camada3" ||
                      o.diagnostico_prefill_MOE=="HC_baixo_publicacao_camada3") {
                const bool observarPublicacao=o.diagnostico_prefill_MOE=="HC_baixo_publicacao_camada3";
                const bool observarAtencao=observarPublicacao || o.diagnostico_prefill_MOE=="HC_atencao_produtores_QSA_camada3";
                const bool observarProdutores=observarAtencao || o.diagnostico_prefill_MOE=="produtores_QSA_HC_camada3";
                if(observarAtencao) {
                    if(h.donoHCAtencao || !h.dono || !h.s)
                        throw std::runtime_error("ownerHOST516 requires a strong session and a single reservation; rebuild refused");
                    h.donoHCAtencao=std::make_unique<moe_grande::DonoHOSTHCAtencao>(&h,reter_prefill_pendente_HOST);
                    if(observarPublicacao)
                        h.donoPublicacaoHCAtencao=std::make_unique<moe_grande::DonoHOSTPublicacaoHCAtencao>(h.donoHCAtencao.get());
                }
                const bool observarFontes=observarProdutores || o.diagnostico_prefill_MOE=="fontes_combinar_QSA_HC_camada3";
                const auto bytesControle=prefill_grande::alinhar_bytes(observarPublicacao ?
                    moe_grande::BYTES_CONTROLE_PUBLICACAO_HC_ATENCAO : observarAtencao ?
                    sizeof(moe_grande::ControleDiagnosticoHCAtencao) : observarProdutores ?
                    sizeof(moe_grande::ControleDiagnosticoProdutoresQSA) : observarFontes ?
                    sizeof(moe_grande::ControleDiagnosticoFontesCombinarQSAHCMOE) : sizeof(moe_grande::ControleDiagnosticoPublicacaoLocalQSAHCMOE));
                const auto bytesTabelaHC=prefill_grande::alinhar_bytes(prefill_grande::multiplicar_bytes(
                    o.prefill_grande,sizeof(moe_grande::RegistroHCMOE)));
                const auto bytesTabelaNorma=prefill_grande::alinhar_bytes(prefill_grande::multiplicar_bytes(
                    o.prefill_grande,sizeof(moe_grande::RegistroNormaHCMOE)));
                const auto bytesPeso=prefill_grande::alinhar_bytes(sizeof(moe_grande::RegistroPesoNormaHCMOE));
                const auto bytesTabelaProjecao=prefill_grande::alinhar_bytes(prefill_grande::multiplicar_bytes(
                    o.prefill_grande,sizeof(moe_grande::RegistroProjecaoQSAHCMOE)));
                const auto bytesEscala=prefill_grande::alinhar_bytes(sizeof(moe_grande::RegistroEscalaProjecaoQSAHCMOE));
                const auto bytesTabelaLocal=prefill_grande::alinhar_bytes(prefill_grande::multiplicar_bytes(
                    prefill_grande::multiplicar_bytes(o.prefill_grande,moe_grande::CABECAS_PROJECAO_QSA_MOE),
                    sizeof(moe_grande::RegistroPublicacaoLocalQSAHCMOE)));
                const auto controle=mk_alocar(h.s,bytesControle);
                if(!controle) throw std::runtime_error(std::string("local QSA publication control: ")+mk_erro(h.s));
                const auto tabelaHC=mk_alocar(h.s,bytesTabelaHC);
                if(!tabelaHC) throw std::runtime_error(std::string("HC table of local QSA mode: ")+mk_erro(h.s));
                const auto tabelaNorma=mk_alocar(h.s,bytesTabelaNorma);
                if(!tabelaNorma) throw std::runtime_error(std::string("norm table of local QSA mode: ")+mk_erro(h.s));
                const auto peso=mk_alocar(h.s,bytesPeso);
                if(!peso) throw std::runtime_error(std::string("norm weight summary in local QSA mode: ")+mk_erro(h.s));
                const auto tabelaProjecao=mk_alocar(h.s,bytesTabelaProjecao);
                if(!tabelaProjecao) throw std::runtime_error(std::string("late QSA projection table in local mode: ")+mk_erro(h.s));
                const auto escala=mk_alocar(h.s,bytesEscala);
                if(!escala) throw std::runtime_error(std::string("QSA projection scale in local mode: ")+mk_erro(h.s));
                const auto tabelaLocal=mk_alocar(h.s,bytesTabelaLocal);
                if(!tabelaLocal) throw std::runtime_error(std::string("per-head table of the local QSA publication: ")+mk_erro(h.s));
                auto* controleProdutores=observarProdutores ? reinterpret_cast<moe_grande::ControleDiagnosticoProdutoresQSA*>(controle) : nullptr;
                auto* controleFontes=observarProdutores ? &controleProdutores->fontes : observarFontes ?
                    reinterpret_cast<moe_grande::ControleDiagnosticoFontesCombinarQSAHCMOE*>(controle) : nullptr;
                auto* controleLocal=observarFontes ? &controleFontes->publicacao :
                    reinterpret_cast<moe_grande::ControleDiagnosticoPublicacaoLocalQSAHCMOE*>(controle);
                reservaHC={reinterpret_cast<moe_grande::RegistroHCMOE*>(tabelaHC),&controleLocal->projecao.norma.HC,
                    size_t(bytesTabelaHC),size_t(bytesControle),o.prefill_grande,{},
                    reinterpret_cast<moe_grande::RegistroNormaHCMOE*>(tabelaNorma),
                    reinterpret_cast<moe_grande::RegistroPesoNormaHCMOE*>(peso),&controleLocal->projecao.norma,
                    size_t(bytesTabelaNorma),size_t(bytesPeso),
                    reinterpret_cast<moe_grande::RegistroProjecaoQSAHCMOE*>(tabelaProjecao),
                    reinterpret_cast<moe_grande::RegistroEscalaProjecaoQSAHCMOE*>(escala),&controleLocal->projecao,
                    size_t(bytesTabelaProjecao),size_t(bytesEscala),
                    reinterpret_cast<moe_grande::RegistroPublicacaoLocalQSAHCMOE*>(tabelaLocal),controleLocal,size_t(bytesTabelaLocal)};
                diagnosticoRota=reinterpret_cast<uint64_t>(&controleLocal->projecao.norma.HC.rotas);
                const auto bytesTotais=prefill_grande::somar_bytes(prefill_grande::somar_bytes(
                    prefill_grande::somar_bytes(bytesControle,bytesTabelaHC),prefill_grande::somar_bytes(bytesTabelaNorma,bytesPeso)),
                    prefill_grande::somar_bytes(prefill_grande::somar_bytes(bytesTabelaProjecao,bytesEscala),bytesTabelaLocal));
                const auto bytesLogicos=prefill_grande::somar_bytes(
                    prefill_grande::multiplicar_bytes(o.prefill_grande,sizeof(moe_grande::RegistroHCMOE)+
                        sizeof(moe_grande::RegistroNormaHCMOE)+sizeof(moe_grande::RegistroProjecaoQSAHCMOE)+
                        moe_grande::CABECAS_PROJECAO_QSA_MOE*sizeof(moe_grande::RegistroPublicacaoLocalQSAHCMOE)),
                    sizeof(moe_grande::RegistroPesoNormaHCMOE)+sizeof(moe_grande::RegistroEscalaProjecaoQSAHCMOE)+
                        sizeof(moe_grande::ControleDiagnosticoPublicacaoLocalQSAHCMOE));
                if(observarFontes) {
                    const auto bytesTabelaFontes=prefill_grande::alinhar_bytes(prefill_grande::multiplicar_bytes(
                        prefill_grande::multiplicar_bytes(o.prefill_grande,moe_grande::CABECAS_PROJECAO_QSA_MOE),
                        sizeof(moe_grande::RegistroFontesCombinarQSAHCMOE)));
                    const auto tabelaFontes=mk_alocar(h.s,bytesTabelaFontes);
                    if(!tabelaFontes) throw std::runtime_error(std::string("QSA combination sources table: ")+mk_erro(h.s));
                    reservaHC.registrosFontesCombinarQSA=reinterpret_cast<moe_grande::RegistroFontesCombinarQSAHCMOE*>(tabelaFontes);
                    reservaHC.controleFontesCombinarQSA=controleFontes;
                    reservaHC.bytesRegistrosFontesCombinarQSA=size_t(bytesTabelaFontes);
                    const auto totalReservado=prefill_grande::somar_bytes(bytesTotais,bytesTabelaFontes);
                    const auto totalLogico=prefill_grande::somar_bytes(bytesLogicos-sizeof(moe_grande::ControleDiagnosticoPublicacaoLocalQSAHCMOE),
                        prefill_grande::somar_bytes(sizeof(moe_grande::ControleDiagnosticoFontesCombinarQSAHCMOE),
                            prefill_grande::multiplicar_bytes(prefill_grande::multiplicar_bytes(o.prefill_grande,
                                moe_grande::CABECAS_PROJECAO_QSA_MOE),sizeof(moe_grande::RegistroFontesCombinarQSAHCMOE))));
                    if(observarProdutores) {
                        const auto logicosProjecaoEntrada=prefill_grande::somar_bytes(
                            prefill_grande::multiplicar_bytes(o.prefill_grande,sizeof(moe_grande::RegistroProjecaoEntradaQSA)),
                            observarAtencao ? moe_grande::BYTES_TABELA_HC_ATENCAO : 0);
                        const auto logicosEntradaParcial=prefill_grande::multiplicar_bytes(o.prefill_grande,sizeof(moe_grande::RegistroEntradaParcialQSA));
                        const auto logicosSaidaParcial=prefill_grande::multiplicar_bytes(o.prefill_grande,sizeof(moe_grande::RegistroSaidaParcialQSA));
                        const auto bytesProjecaoEntrada=prefill_grande::alinhar_bytes(logicosProjecaoEntrada);
                        const auto bytesEntradaParcial=prefill_grande::alinhar_bytes(logicosEntradaParcial);
                        const auto bytesSaidaParcial=prefill_grande::alinhar_bytes(logicosSaidaParcial);
                        const auto projecaoEntrada=mk_alocar(h.s,bytesProjecaoEntrada);
                        if(!projecaoEntrada) throw std::runtime_error(std::string("QSA producers P0/P1 table: ")+mk_erro(h.s));
                        const auto entradaParcial=mk_alocar(h.s,bytesEntradaParcial);
                        if(!entradaParcial) throw std::runtime_error(std::string("QSA producers A0 table: ")+mk_erro(h.s));
                        const auto saidaParcial=mk_alocar(h.s,bytesSaidaParcial);
                        if(!saidaParcial) throw std::runtime_error(std::string("QSA producers A1 table: ")+mk_erro(h.s));
                        if(projecaoEntrada%256 || entradaParcial%256 || saidaParcial%256 || controle%256)
                            throw std::runtime_error("QSA producers reservations require 256 alignment");
                        reservaHC.controleProdutoresQSA=controleProdutores;
                        reservaHC.registrosProjecaoEntradaQSA=reinterpret_cast<moe_grande::RegistroProjecaoEntradaQSA*>(projecaoEntrada);
                        reservaHC.registrosEntradaParcialQSA=reinterpret_cast<moe_grande::RegistroEntradaParcialQSA*>(entradaParcial);
                        reservaHC.registrosSaidaParcialQSA=reinterpret_cast<moe_grande::RegistroSaidaParcialQSA*>(saidaParcial);
                        reservaHC.bytesProjecaoEntradaQSA=size_t(bytesProjecaoEntrada);
                        reservaHC.bytesEntradaParcialQSA=size_t(bytesEntradaParcial);
                        reservaHC.bytesSaidaParcialQSA=size_t(bytesSaidaParcial);
                        if(observarAtencao) {
                            reservaHC.controleHCAtencao=reinterpret_cast<moe_grande::ControleDiagnosticoHCAtencao*>(controle);
                            reservaHC.registrosHCAtencao=reinterpret_cast<moe_grande::RegistroHCAtencao*>(
                                prefill_grande::somar_bytes(projecaoEntrada,moe_grande::DESLOCAMENTO_TABELA_HC_ATENCAO));
                            reservaHC.bytesRegistrosHCAtencao=moe_grande::BYTES_TABELA_HC_ATENCAO;
                            if(observarPublicacao)
                                reservaHC.publicacaoHCAtencao=reinterpret_cast<moe_grande::RegistroPublicacaoHCAtencao*>(
                                    prefill_grande::somar_bytes(controle,moe_grande::DESLOCAMENTO_PUBLICACAO_HC_ATENCAO));
                        }
                        const auto totalProdutoresReservado=prefill_grande::somar_bytes(totalReservado,
                            prefill_grande::somar_bytes(bytesProjecaoEntrada,prefill_grande::somar_bytes(bytesEntradaParcial,bytesSaidaParcial)));
                        const auto totalProdutoresLogico=prefill_grande::somar_bytes(
                            totalLogico-sizeof(moe_grande::ControleDiagnosticoFontesCombinarQSAHCMOE),
                            prefill_grande::somar_bytes(observarPublicacao ? moe_grande::BYTES_CONTROLE_PUBLICACAO_HC_ATENCAO :
                                observarAtencao ? sizeof(moe_grande::ControleDiagnosticoHCAtencao) :
                                sizeof(moe_grande::ControleDiagnosticoProdutoresQSA),
                                prefill_grande::somar_bytes(logicosProjecaoEntrada,prefill_grande::somar_bytes(logicosEntradaParcial,logicosSaidaParcial))));
                        if(observarAtencao) {
                            if(totalProdutoresReservado!=(observarPublicacao ? 61229312u : 61224192u) ||
                                totalProdutoresLogico!=(observarPublicacao ? 61228768u : 61223744u) ||
                                bytesControle!=(observarPublicacao ? 280320u : 275200u) || bytesProjecaoEntrada!=3850240 || !h.donoHCAtencao)
                                throw std::runtime_error("reserva516 differs from the explicit contract 519");
                            if(observarPublicacao) {
                                if(!h.donoPublicacaoHCAtencao || !reservaHC.publicacaoHCAtencao)
                                    throw std::runtime_error("reserva535 without a separate destino5024bytes");
                                std::printf("prefill_HC_low_publication_reserve modo=HC_baixo_publicacao_camada3 origin=1 version=535 zeroing_explicit=yes reserve_pre_Engram=yes ranges=11 control_bytes_logical=275056 publication_offset=275056 publication_bytes=5024 control_bytes_logical_aggregates=280080 control_bytes_reserved=280320 reserve_total_bytes_logical=61228768 reserve_total_bytes=61229312 control_memset_bytes_per_block=280080 control_D2H_bytes_per_block=275056 publication_D2H_bytes_per_block=5024 copies_D2H_additional=1 owner_HOST_bytes=275120 owner_publication_HOST_bytes=5056 receipt_HOST_bytes=324640 kernels_additional=2 fences_additional=0 selection=first_NaN_CAS mask=presence_epilogue_not_quiescence\n");
                            }
                            if(!observarPublicacao) std::printf("prefill_HC_attention_reserve modo=HC_atencao_produtores_QSA_camada3 reserve_pre_Engram=yes outside_arena_per_phases=yes alignment=256 capacity_tokens=2048 ranges=11 record_attention_bytes=336 table_attention_bytes=688128 tail_offset=3162112 range_P0_bytes=3850240 shared_bytes=208 control_bytes_logical=275056 control_bytes_reserved=275200 reserve_total_bytes_logical=61223744 reserve_total_bytes=61224192 delta_GPU_bytes=689152 owner_HOST_payload_bytes=275056 owner_HOST_metadata_bytes=64 owner_HOST_bytes=275120 receipt_HOST_bytes=324640 copy_HOST_prefix_bytes=274176 copy_HOST_prefix_calls=1 control_memset_bytes_per_block=275056 control_D2H_bytes_per_block=275056 tables_memset_bytes=0 zeroings_additional=0 copies_D2H_additional=0 fences_additional=0 CAS_new=0 kernels_new_p0=68 kernels_new_outside_scope=0 kernels_historical_per_block=5 kernels_attention=1 grid_attention=16x128 QSA_helper_kernels=194 prefix507_preserved=yes origin=1 version=516 operands_original=not_certified neutrality=not_declared cost_temporal=not_measured\n");
                        }
                        if(!observarAtencao) std::printf("prefill_producers_QSA_reserve modo=produtores_QSA_HC_camada3 reserve_pre_Engram=yes outside_arena_per_phases=yes alignment=256 capacity_tokens=%u table_HC_bytes_logical=%zu table_HC_bytes_reserved=%llu table_norm_bytes_logical=%zu table_norm_bytes_reserved=%llu weight_norm_bytes_logical=%zu weight_norm_bytes_reserved=%llu table_projection_bytes_logical=%zu table_projection_bytes_reserved=%llu scale_bytes_logical=%zu scale_bytes_reserved=%llu table_local_bytes_logical=%zu table_local_bytes_reserved=%llu table_sources_bytes_logical=%zu table_sources_bytes_reserved=%llu record_projection_input_bytes=%zu table_projection_input_bytes_logical=%llu table_projection_input_bytes_reserved=%llu record_input_partial_bytes=%zu table_input_partial_bytes_logical=%llu table_input_partial_bytes_reserved=%llu record_output_partial_bytes=%zu table_output_partial_bytes_logical=%llu table_output_partial_bytes_reserved=%llu control_bytes_logical=%zu control_bytes_reserved=%llu reserve_total_bytes_logical=%llu reserve_total_bytes=%llu control_memset_bytes_per_block=%zu control_D2H_bytes_per_block=%zu tables_memset_bytes=0 zeroings_additional=0 copies_D2H_additional=0 fences_additional=0 CAS_new=0 kernels_new_p0=67 kernels_new_outside_scope=0 kernels_historical_per_block=5 kernels_P0=1 kernels_P1=1 kernels_KV=1 kernels_A0=32 kernels_A1=32 layer=3 p=0 M=2048 window=64 parts=9 tilesPorParte=16 prefix499_preserved=yes association=same_vencedoresCAS_dynamic capabilities=bindings_physical reads_outside_p0=absent sources_KV=shared_after_preparation operands_original=not_certified transient=not_excluded neutrality=not_declared cost_temporal=not_measured\n",
                            o.prefill_grande,size_t(o.prefill_grande)*sizeof(moe_grande::RegistroHCMOE),(unsigned long long)bytesTabelaHC,
                            size_t(o.prefill_grande)*sizeof(moe_grande::RegistroNormaHCMOE),(unsigned long long)bytesTabelaNorma,
                            sizeof(moe_grande::RegistroPesoNormaHCMOE),(unsigned long long)bytesPeso,
                            size_t(o.prefill_grande)*sizeof(moe_grande::RegistroProjecaoQSAHCMOE),(unsigned long long)bytesTabelaProjecao,
                            sizeof(moe_grande::RegistroEscalaProjecaoQSAHCMOE),(unsigned long long)bytesEscala,
                            size_t(o.prefill_grande)*moe_grande::CABECAS_PROJECAO_QSA_MOE*sizeof(moe_grande::RegistroPublicacaoLocalQSAHCMOE),(unsigned long long)bytesTabelaLocal,
                            size_t(o.prefill_grande)*moe_grande::CABECAS_PROJECAO_QSA_MOE*sizeof(moe_grande::RegistroFontesCombinarQSAHCMOE),(unsigned long long)bytesTabelaFontes,
                            sizeof(moe_grande::RegistroProjecaoEntradaQSA),(unsigned long long)logicosProjecaoEntrada,(unsigned long long)bytesProjecaoEntrada,
                            sizeof(moe_grande::RegistroEntradaParcialQSA),(unsigned long long)logicosEntradaParcial,(unsigned long long)bytesEntradaParcial,
                            sizeof(moe_grande::RegistroSaidaParcialQSA),(unsigned long long)logicosSaidaParcial,(unsigned long long)bytesSaidaParcial,
                            sizeof(moe_grande::ControleDiagnosticoProdutoresQSA),(unsigned long long)bytesControle,
                            (unsigned long long)totalProdutoresLogico,(unsigned long long)totalProdutoresReservado,
                            sizeof(moe_grande::ControleDiagnosticoProdutoresQSA),sizeof(moe_grande::ControleDiagnosticoProdutoresQSA));
                    } else std::printf("prefill_sources_combine_QSA modo=fontes_combinar_QSA_HC_camada3 reserve_pre_Engram=yes outside_arena_per_phases=yes alignment=256 capacity_tokens=%u parts_capacity=9 tilesPorParte=16 window=64 record_sources_bytes=%zu table_sources_bytes_logical=%zu table_sources_bytes_reserved=%llu table_HC_bytes=%llu table_norm_bytes=%llu weight_norm_bytes=%llu table_projection_bytes=%llu scale_bytes=%llu table_local_bytes=%llu control_bytes_logical=%zu control_bytes_reserved=%llu reserve_total_bytes_logical=%llu reserve_total_bytes=%llu control_memset_bytes_per_block=%zu control_D2H_bytes_per_block=%zu tables_memset_bytes=0 zeroings_additional=0 copies_D2H_additional=0 fences_additional=0 kernels_diagnostics_per_block=5 launches_new_sources=0 combinations_observed_M2048=32 grid=24_per_rows_window threads_CTA=256 barriers_CTA_extras=2_per_CTA_one_before_one_after scratch_LDS_additional_bytes=4 sweep_sources=thread0_sequential parts_inactive_read=no pairs_mp_lp=bits_raw numerators_gate=classes_full reductions_FP_diagnostic=0 pos=weights_active_e8parcelas_LDS denfinal_recomputed=no primitive_QSA=unchanged contract_device_invalid=state3_output_CTA_uniform_without_trap error_original_MOE=preserved association=same_vencedoresCAS_dynamic completion_global_combination=not_certified operands_original=not_certified perturbation_possible=yes neutrality=not_declared cost_temporal=not_measured wait_device_zero=not_declared\n",
                        o.prefill_grande,sizeof(moe_grande::RegistroFontesCombinarQSAHCMOE),size_t(o.prefill_grande)*dimensoes_modelo::ATENCAO_CABECAS_Q*sizeof(moe_grande::RegistroFontesCombinarQSAHCMOE),
                        (unsigned long long)bytesTabelaFontes,(unsigned long long)bytesTabelaHC,(unsigned long long)bytesTabelaNorma,
                        (unsigned long long)bytesPeso,(unsigned long long)bytesTabelaProjecao,(unsigned long long)bytesEscala,
                        (unsigned long long)bytesTabelaLocal,sizeof(moe_grande::ControleDiagnosticoFontesCombinarQSAHCMOE),
                        (unsigned long long)bytesControle,(unsigned long long)totalLogico,(unsigned long long)totalReservado,
                        sizeof(moe_grande::ControleDiagnosticoFontesCombinarQSAHCMOE),sizeof(moe_grande::ControleDiagnosticoFontesCombinarQSAHCMOE));
                } else std::printf("prefill_publication_local_QSA modo=publicacao_local_QSA_HC_camada3 reserve_pre_Engram=yes outside_arena_per_phases=yes alignment=256 capacity_tokens=%u table_HC_bytes_logical=%zu table_HC_bytes_reserved=%llu table_norm_bytes_logical=%zu table_norm_bytes_reserved=%llu weight_norm_bytes_logical=%zu weight_norm_bytes_reserved=%llu table_projection_bytes_logical=%zu table_projection_bytes_reserved=%llu scale_bytes_logical=%zu scale_bytes_reserved=%llu record_local_bytes=%zu table_local_bytes_logical=%zu table_local_bytes_reserved=%llu control_bytes_logical=%zu control_bytes_reserved=%llu reserve_total_bytes_logical=%llu reserve_total_bytes=%llu kernels_diagnostics_per_block=5 launches_new_publication_local=0 combinations_observed_M2048=32 grid=24_per_rows_window threads_CTA=256 barriers_CTA_extras=1_per_CTA sweep_local=thread0_256_BF16 wait_device_zero=not_declared zeroings_additional=0 tables_memset_bytes=0 control_memset_bytes_per_block=%zu copies_D2H_additional=0 control_D2H_bytes_per_block=%zu fences_additional=0 primitive_QSA=unchanged gate_partial_captured=no completion_global_combination=not_certified snapshots_late_norm_HC_route=preserved association=same_vencedoresCAS_dynamic perturbation_possible=yes neutrality=not_declared\n",
                    o.prefill_grande,size_t(o.prefill_grande)*sizeof(moe_grande::RegistroHCMOE),(unsigned long long)bytesTabelaHC,
                    size_t(o.prefill_grande)*sizeof(moe_grande::RegistroNormaHCMOE),(unsigned long long)bytesTabelaNorma,
                    sizeof(moe_grande::RegistroPesoNormaHCMOE),(unsigned long long)bytesPeso,
                    size_t(o.prefill_grande)*sizeof(moe_grande::RegistroProjecaoQSAHCMOE),(unsigned long long)bytesTabelaProjecao,
                    sizeof(moe_grande::RegistroEscalaProjecaoQSAHCMOE),(unsigned long long)bytesEscala,
                    sizeof(moe_grande::RegistroPublicacaoLocalQSAHCMOE),size_t(o.prefill_grande)*moe_grande::CABECAS_PROJECAO_QSA_MOE*sizeof(moe_grande::RegistroPublicacaoLocalQSAHCMOE),
                    (unsigned long long)bytesTabelaLocal,sizeof(moe_grande::ControleDiagnosticoPublicacaoLocalQSAHCMOE),
                    (unsigned long long)bytesControle,(unsigned long long)bytesLogicos,(unsigned long long)bytesTotais,
                    sizeof(moe_grande::ControleDiagnosticoPublicacaoLocalQSAHCMOE),sizeof(moe_grande::ControleDiagnosticoPublicacaoLocalQSAHCMOE));
            }
            if(o.perfil_prefill=="reserva")
                std::printf("perfil_prefill modo=reserva instrumented=yes benchmark_production=no events=486 bytes_driver=opaque_query_HIP records_events=off collection_events=off receipt_explicit=yes times=not_collected coverage_temporal=absent events_global_existing=preserved\n");
            else if(o.perfil_prefill=="subetapas_amostradas_HOST_E3")
                std::printf("perfil_prefill modo=subetapas_amostradas_HOST_E3 plan=GDN0_QSA3_46 instrumented=yes benchmark_production=no events=486 records_previous_per_block=433 records_chain_per_block=46 intervals_expected_per_block=45 stages_HOST_expected=485 subboundaries_HOST_expected=24 internal_per_block=42 aggregates_per_block=3 coverage=substages_GDN0_QSA3_42_internal_3_aggregates timing_events=enabled flags_events=hipEventDefault events_global_existing=preserved completion_required=receipt_MOE collection=Query_ElapsedTime_after_fence_MOE scope=interval_stream_HIP_not_computation_active NPU_device_ms=absent DMA_isolated_ms=absent\n");
            else if(o.perfil_prefill=="etapas_amostradas" || o.perfil_prefill=="etapas_amostradas_HOST_E3")
                std::printf("perfil_prefill modo=etapas_amostradas instrumented=yes benchmark_production=no events=486 bytes_driver=opaque_query_HIP records_previous_per_block=433 records_chain_per_block=53 intervals_expected_per_block=52 stages_HOST_expected=485 coverage=slices_sampled_52 timing_events=enabled flags_events=hipEventDefault events_global_existing=preserved completion_required=receipt_MOE collection=Query_ElapsedTime_after_fence_MOE absent=Engram_previous,draft,decode,counters_physical,NPU_isolated gaps_HOST=included transfers=included_without_guarantee_of_fencing_physical\n");
            else if(o.perfil_prefill=="registros_faixa_previa")
                std::printf("perfil_prefill modo=registros_faixa_previa instrumented=yes benchmark_production=no events=486 bytes_driver=opaque_query_HIP records_planned_per_block=486 placement=before_programs_clock_HOST_and_anticipation_Engram records_interleaved=0 event_final_chain_recorded=0 table_stages=off collection_events=off receipt_explicit=yes fence_Engram=existing_next_not_releases_pending completion_required=receipt_MOE times=not_collected coverage_temporal=absent events_global_existing=preserved timing_events=disabled flags_events=hipEventDisableTiming resources_driver=opaque_not_matched\n");
            else if(o.perfil_prefill=="registros_sem_temporizacao")
                std::printf("perfil_prefill modo=registros_sem_temporizacao instrumented=yes benchmark_production=no events=486 bytes_driver=opaque_query_HIP records_planned_per_block=486 table_stages=off collection_events=off receipt_explicit=yes times=not_collected coverage_temporal=absent events_global_existing=preserved timing_events=disabled flags_events=hipEventDisableTiming resources_driver=opaque_not_matched\n");
            else if(o.perfil_prefill=="registros")
                std::printf("perfil_prefill modo=registros instrumented=yes benchmark_production=no events=486 bytes_driver=opaque_query_HIP records_planned_per_block=486 table_stages=off collection_events=off receipt_explicit=yes times=not_collected coverage_temporal=absent events_global_existing=preserved\n");
            else
                std::printf("perfil_prefill modo=etapas instrumented=yes benchmark_production=no events=486 bytes_driver=opaque_query_HIP coverage=route_external_48layers absent=Engram_previous,draft,decode,counters_physical,NPU_isolated gaps_HOST=included transfers=included_without_guarantee_of_fencing_physical\n");
            if((o.perfil_prefill=="etapas_amostradas_HOST_E3" || o.perfil_prefill=="subetapas_amostradas_HOST_E3"))
                std::printf("perfil_HOST_E3 habilitado=1 capacidade_por_bloco=%zu eventos_HIP_adicionais=0 impressao_caminho_quente=nao exportacao=apos_retorno_normal_MOE_e_join_E3 escopo=paredes_HOST_nao_device\n",
                    prefill_grande::TelemetriaHOSTPrefill::CAPACIDADE);
            registrar_memoria_GPU(h,"perfil_prefill_eventos_reais_antes_Engram");
        }
        std::printf("serve reserve_prefill_grande_before_engram=%llu logits_bytes=%llu max=%u\n",
            (unsigned long long)bytes,
            (unsigned long long)(logits ? prefill_grande::alinhar_bytes(static_cast<unsigned long long>(dimensoes_modelo::VOCABULARIO)*4) : 0),
            o.prefill_grande);
        std::fflush(stdout);
    }
    /**
     * Reserva os bancos dos draft-prefill estacionados antes do Engram.
     * @param h sessão proprietária das alocações
     * @param totais prompts textuais admitidos antes de HIP; na sessão aberta e no lote (lote_estacionamento_sozinha),
     *   o maior prompt admissível, contexto − 1
     * @param capacidade maior linha da rota grande (linhas por banco): 2048 ou, com prefill_pedaco_M8B, o pedaço
     * @param limite teto de bancos (prefill_estacionamento_bancos ou lote_estacionamento_sozinha; UINT32_MAX = sem teto)
     * @return void
     * @throws std::runtime_error reserva repetida, capacidade nula ou alocação recusada
     * @llmdoc Um banco F32[capacidade,10240] por linha do prompt que não é a última (o maior prompt manda), até o
     *   limite: o draft-prefill dessas linhas fica estacionado até a resposta da última (LacoServeMTP). Prompt de uma
     *   linha não reserva nada. Com menos bancos que linhas estacionáveis, a linha que não acha banco livre conclui
     *   antes os estacionados e o pendente (o estacionamento devolve false em modo_serve.h e o chamador conclui), que
     *   liberam os bancos para as linhas seguintes: entradas e ordem causal do draft iguais, só o momento muda. Fora
     *   da margem de 2 GiB do nível quente, como as demais reservas da rota grande.
     */
    void reservar_residuos_draft(Host& h,const std::vector<uint32_t>& totais,uint32_t capacidade,uint32_t limite) {
        if(!residuosDraftEstacionado.empty() || !capacidade)
            throw std::runtime_error("parked draft-prefill reservation repeated or without capacity");
        uint32_t estacionaveis=0;
        for(const uint32_t total:totais) {
            const uint32_t blocos=total/capacidade+(total%capacidade ? 1u : 0u);
            estacionaveis=std::max(estacionaveis,blocos ? blocos-1 : 0u);
        }
        const uint32_t bancos=std::min(estacionaveis,limite);
        bytesResiduoDraft=prefill_grande::alinhar_bytes(uint64_t(capacidade)*dimensoes_modelo::HC_LARGURA*sizeof(float));
        for(uint32_t i=0;i<bancos;++i) {
            const auto endereco=mk_alocar(h.s,bytesResiduoDraft);
            if(!endereco) throw std::runtime_error(std::string("parked draft-prefill bank: ")+mk_erro(h.s));
            residuosDraftEstacionado.push_back(endereco);
        }
        std::printf("serve reserve_draft_parked_before_engram=%llu bancos=%u bytes_per_bank=%llu parkable=%u cap=%s drain_on_fill=%s\n",
            (unsigned long long)(bytesResiduoDraft*bancos),bancos,(unsigned long long)bytesResiduoDraft,estacionaveis,
            limite==UINT32_MAX ? "none" : std::to_string(limite).c_str(),bancos<estacionaveis ? "yes" : "no");
        std::fflush(stdout);
    }
    /**
     * Libera apenas os descritores de evento, nunca buffers ou sessão.
     * @return void
     * @llmdoc Não aborta nem espera comando; hipEventDestroy preserva os recursos
     *   internos até usos pendentes terminarem. Erro de liberação é reportado.
     *   Libera também o evento e as palavras HOST dos carimbos, porque o processo do residente continua depois da
     *   troca (MOTOR-RESIDENTE). As palavras só saem depois de uma
     *   sincronização do dispositivo bem-sucedida (o kernel de carimbo escreve nelas); sem ela ficam, com o erro
     *   reportado.
     */
    ~ReservaPrefillGrandeHIP() {
        for(auto evento:{inicio,fim,eventoCarimbo}) if(evento) {
            const auto erro=hipEventDestroy(evento);
            if(erro!=hipSuccess) std::fprintf(stderr,"prefill event release failed: %s\n",hipGetErrorString(erro));
        }
        if(carimbosHOST) {
            const auto sincronia=hipDeviceSynchronize();
            const auto erro=sincronia==hipSuccess ? hipHostFree(carimbosHOST) : sincronia;
            if(erro!=hipSuccess) std::fprintf(stderr,"prefill stamps release failed: %s\n",hipGetErrorString(erro));
        }
    }
    ReservaPrefillGrandeHIP(const ReservaPrefillGrandeHIP&)=delete;
    ReservaPrefillGrandeHIP& operator=(const ReservaPrefillGrandeHIP&)=delete;
};

/**
 * Preenche na política E3 os pesos imutáveis B da entrada GDN da camada 0, para o preparo de B ir à montagem
 * (candidata K17-B da Onda 2).
 * @param politica política já lida das opções (divisão da entrada GDN presente)
 * @param plano bancos de pesos reais da sessão, já carregados na GPU
 * @return void
 * @throws std::runtime_error divisão da entrada GDN ausente ou banco L00.gdn.in_proj.peso fora do contrato INT8
 * @llmdoc Os campos são os que executar_corpo_soma_densa_E3 passa em cada bloco: peso = endereço do banco
 *   L00.gdn.in_proj.peso (o camada.entrada.peso de ligar_prefill_grande), canais_GPU = divisão da entrada GDN,
 *   canais_NPU = GDN_LINHAS_ENTRADA − canais_GPU e k = OCULTO. O ControladorBUnicoE3 confere os mesmos quatro valores
 *   em todo bloco e lança ErroIntegracao se algum divergir, sem recarga silenciosa. A política só aceita a entrada
 *   GDN da camada 0 cedida (validar_politica_normal_entrada_E3), então esse é o único B denso da sessão.
 *   Com os pesos B na política, a montagem da sessão E3 prepara e sincroniza o B uma vez (montador_moe_e3.hip.h, ramo
 *   pesosBUnico com pesosBMontagem), em vez do primeiro bloco NPU do processo. Mesmo kernel preparar_B_W8_E3, mesmos
 *   argumentos, mesmo BO: bits iguais.
 */
#if defined(_WIN32) || defined(MK395_COM_NPU_E3)
void preencher_pesos_B_montagem_E3(prefill_grande::npu::PoliticaPrefillE3& politica,const Plano& plano) {
    namespace npu=prefill_grande::npu;
    politica.pesosBImutaveisLista.clear();
    politica.pesosBImutaveis={};

    auto registrar_banco=[&](uint32_t camada,npu::OperadorPrefillE3 op,npu::ProjecaoDensaPrefillE3 proj,
                             const std::string& sufixo,uint64_t n_linhas,uint64_t k_colunas) {
        const auto& divisao=politica.divisoes[size_t(proj)];
        if(!divisao.presente || divisao.canaisGPU<=0 || divisao.canaisGPU>=int(n_linhas))
            throw std::runtime_error("B in the E3 assembly without a valid split for layer "+std::to_string(camada));
        const std::string nome_binding=prefixo_prefill_grande(camada)+sufixo;
        const auto& peso=plano.bancos.at(plano.exigir(banco_do_binding(nome_binding)));
        if(peso.classe!="peso" || peso.dtype!="I8" ||
           peso.forma!=forma_texto({n_linhas,k_colunas}) ||
           !peso.endereco || peso.endereco%256)
            throw std::runtime_error("B in the E3 assembly: bank "+nome_binding+
                                     " outside the INT8 contract (dtype="+peso.dtype+"; MXFP4 refused on the NPU)");
        cadeia_NPU_E3::PesosBImutaveisE3 item{
            reinterpret_cast<const int8_t*>(peso.endereco),
            divisao.canaisGPU,
            int(n_linhas)-divisao.canaisGPU,
            int(k_colunas),
            int(n_linhas),
            camada,
            uint32_t(op)};
        politica.pesosBImutaveisLista.push_back(item);
    };

    for(uint32_t c=0;c<uint32_t(dimensoes_modelo::CAMADAS);++c) {
        const bool qsa=((c+1u)%uint32_t(dimensoes_modelo::INTERVALO_ATENCAO))==0u;
        if(npu::usa_NPU_E3(politica,npu::OperadorPrefillE3::DENSA_ENTRADA,c)) {
            if(qsa) {
                registrar_banco(c,npu::OperadorPrefillE3::DENSA_ENTRADA,npu::ProjecaoDensaPrefillE3::ENTRADA_QSA,
                                ".qsa.entrada.peso",dimensoes_modelo::ATENCAO_LINHAS_ENTRADA,dimensoes_modelo::OCULTO);
            } else {
                registrar_banco(c,npu::OperadorPrefillE3::DENSA_ENTRADA,npu::ProjecaoDensaPrefillE3::ENTRADA_GDN,
                                ".gdn.in_proj.peso",dimensoes_modelo::GDN_LINHAS_ENTRADA,dimensoes_modelo::OCULTO);
            }
        }
        if(npu::usa_NPU_E3(politica,npu::OperadorPrefillE3::DENSA_SAIDA,c)) {
            if(qsa) {
                registrar_banco(c,npu::OperadorPrefillE3::DENSA_SAIDA,npu::ProjecaoDensaPrefillE3::SAIDA,
                                ".qsa.o_proj.peso",dimensoes_modelo::OCULTO,dimensoes_modelo::ATENCAO_DIM);
            } else {
                registrar_banco(c,npu::OperadorPrefillE3::DENSA_SAIDA,npu::ProjecaoDensaPrefillE3::SAIDA,
                                ".gdn.out_proj.peso",dimensoes_modelo::OCULTO,dimensoes_modelo::GDN_DIM_V);
            }
        }
    }
    if(politica.pesosBImutaveisLista.empty())
        throw std::runtime_error("B in the E3 assembly: no dense (layer, operator) pair selected");
    politica.pesosBImutaveis=politica.pesosBImutaveisLista.front();
}
#endif

/**
 * Cria coordenador E3 com donos reais e o registra antes da montagem.
 * @param h HOST persistente no executar_motor, incluindo o caminho de exceção
 * @param o política e capacidade da receita
 * @param plano bancos de pesos reais da sessão
 * @param reserva arena e extras já alocados antes do Engram
 * @return std::shared_ptr<prefill_grande::npu::CoordenadorPrefillE3> nulo só no caminho GPU declarado
 * @throws std::exception política, reserva, lease, guarda ou montagem recusados
 * @llmdoc A posse HOST precede montar: falha parcial não perde coordenador/contexto.
 *   A política leva os pesos B da camada 0 antes do plug ser criado (preencher_pesos_B_montagem_E3, candidata K17-B).
 *   BOs XRT são adquiridos antes do dimensionamento Engram, fora da margem de 2 GiB.
 *   Marca h.sessaoAbertaE3 para o recibo de fechamento da sessão aberta (prefill_sessao=aberta ou serve_lote com a
 *   NPU, cuja sessão E3 única também é aberta).
 */
std::shared_ptr<prefill_grande::npu::CoordenadorPrefillE3> criar_plug_prefill_E3(Host& h,const Opcoes& o,
    const Plano& plano,const ReservaPrefillGrandeHIP& reserva) {
#if !(defined(_WIN32) || defined(MK395_COM_NPU_E3))
    (void)h;(void)plano;(void)reserva;
    if(o.prefill_NPU.empty()) return nullptr;
    throw std::runtime_error("prefill_NPU unavailable in this build without XRT/NPU; use the GPU_declarada route (--no-npu)");
#else
    namespace npu=prefill_grande::npu;
    if(o.prefill_NPU.empty()) return nullptr;
    if(!h.dono || !reserva.extrasE3) throw std::runtime_error("prefill_NPU without a strong session owner or E3 reservation");
    auto politica=politica_prefill_E3(o);
    preencher_pesos_B_montagem_E3(politica,plano);
    h.opsPorBlocoE3=std::max<uint32_t>(1u,npu::operacoes_densas_por_bloco_E3(politica));
    {
        std::string cams;
        bool temEntGdn=false,temEntQsa=false,temSai=false;
        for(uint32_t c=0;c<uint32_t(dimensoes_modelo::CAMADAS);++c) {
            const bool ent=npu::usa_NPU_E3(politica,npu::OperadorPrefillE3::DENSA_ENTRADA,c);
            const bool sai=npu::usa_NPU_E3(politica,npu::OperadorPrefillE3::DENSA_SAIDA,c);
            if(!ent && !sai) continue;
            if(!cams.empty()) cams.push_back(',');
            cams+=std::to_string(c);
            if(ent) {
                if(((c+1u)%uint32_t(dimensoes_modelo::INTERVALO_ATENCAO))==0u) temEntQsa=true;
                else temEntGdn=true;
            }
            if(sai) temSai=true;
        }
        h.camadasReciboE3=cams.empty() ? "nenhuma" : cams;
        std::string opsDesc;
        if(temEntGdn) opsDesc="entrada_GDN";
        if(temEntQsa) { if(!opsDesc.empty()) opsDesc+="+"; opsDesc+="entrada_QSA"; }
        if(temSai) { if(!opsDesc.empty()) opsDesc+="+"; opsDesc+="saida"; }
        h.operadorReciboE3=opsDesc.empty() ? "nenhum" : opsDesc;
    }
    if(!o.prefill_NPU_fontes.empty())  // só registro: nada confere o valor contra os artefatos
        std::printf("prefill_NPU record_sources=%s directory=%s\n",o.prefill_NPU_fontes.c_str(),
                    o.prefill_NPU_diretorio.c_str());
    std::vector<cadeia_NPU_E3::DonoAlocacaoE3> alocacoes{
        {h.dono,reinterpret_cast<const void*>(reserva.arena),size_t(reserva.bytes)},
        {h.dono,reinterpret_cast<const void*>(reserva.extrasE3),size_t(reserva.bytesExtrasE3)}};
    std::set<uint64_t> vistos;
    for(const auto& banco:plano.bancos)
        if(banco.endereco && banco.bytes && vistos.insert(banco.endereco).second)
            alocacoes.push_back({h.dono,reinterpret_cast<const void*>(banco.endereco),size_t(banco.bytes)});
    auto plug=std::make_shared<npu::CoordenadorPrefillE3>(std::move(politica),std::move(alocacoes),o.prefill_grande,
        reinterpret_cast<void*>(reserva.extrasE3),size_t(reserva.bytesExtrasE3));
    h.requisicoesLoteE3=uint32_t(o.prefill_prompt_tokens.size()>1 ? o.prefill_prompt_tokens.size() : o.casosPrefillLote.size());
    h.sessaoAbertaE3=o.prefill_sessao_aberta || o.serve_lote;
    h.donoE3.assumir(plug,h.dono);
    try { plug->montar(); }
    catch(...) {
        if(!o.prefill_lote.empty())
            (void)encerrar_E3_com_prazo(h.donoE3,"montagem_prefill_lote",std::current_exception(),&std::_Exit);
        throw;
    }
    return plug;
#endif  // defined(_WIN32) || defined(MK395_COM_NPU_E3)
}

/** @llmdoc Cabeçalho de uma requisição da sessão aberta: `requisicao <total> [reaproveitar=<n> [fnv=<hex>]]`. */
struct CabecalhoRequisicao {
    uint32_t total=0;        ///< tokens do prompt inteiro da requisição, depois do template, de 1 a contexto − 1
    uint32_t reaproveitar=0; ///< tokens iniciais cujo KV vem do prefixo guardado (KVPREFIXO); 0 recalcula desde o início
    uint64_t fnv=0;          ///< fnv1a64_ids dos `reaproveitar` ids iniciais, calculado pelo cliente; só com reaproveitar > 0
};

/** Lê o cabeçalho de uma requisição da sessão aberta, sem tocar estado algum.
 * @param linha linha recebida entre requisições, já sem '\r'
 * @param contexto contexto máximo da troca (o.contexto)
 * @param cabecalho recebe total, reaproveitar e fnv quando a sintaxe é válida
 * @return std::string vazio com o cabeçalho válido; senão o motivo da recusa, em texto
 * @llmdoc Sintaxe: `requisicao <total>`, `requisicao <total> reaproveitar=0` ou `requisicao <total> reaproveitar=<n>
 *   fnv=<hexadecimal>`, campos separados por um espaço, decimais sem sinal e hexadecimal de 1 a 16 dígitos. total de
 *   1 a contexto − 1 (contexto cheio não deixa posição para o primeiro token gerado, mesma regra de
 *   prefill_prompt_tokens); n de 0 a total − 1 (sobra ao menos um token novo para o argmax). Com n > 0 o fnv é
 *   obrigatório (conferência do prefixo guardado, KVPREFIXO); com n = 0 ele é recusado. A conferência de n e do fnv
 *   contra o prefixo guardado é do rodar_serve_texto. O motivo vira `recusado <motivo>` pelo responder_recusa
 *   (ASCII). */
std::string ler_cabecalho_requisicao(const std::string& linha,uint32_t contexto,CabecalhoRequisicao& cabecalho) {
    if(linha.rfind("requisicao ",0)!=0)
        return "between requests of the open session only the header requisicao <total> is accepted";
    static const std::string sintaxe="requisicao header outside the syntax requisicao <total> [reaproveitar=<n> [fnv=<hex>]]";
    std::istringstream partes(linha.substr(11));
    std::string campoTotal,campoReaproveitar,campoFNV,sobra;
    partes>>campoTotal>>campoReaproveitar>>campoFNV>>sobra;
    const auto decimal=[](const std::string& texto,uint64_t& valor) {
        if(texto.empty() || texto.size()>9 || texto.find_first_not_of("0123456789")!=std::string::npos) return false;
        valor=std::stoull(texto);
        return true;
    };
    uint64_t total=0,reaproveitar=0,fnv=0;
    // A linha tem de ser exatamente a reconstrução dos campos com um espaço entre eles (nada de espaço sobrando).
    std::string reconstruida="requisicao "+campoTotal;
    if(!campoReaproveitar.empty()) reconstruida+=" "+campoReaproveitar;
    if(!campoFNV.empty()) reconstruida+=" "+campoFNV;
    if(!decimal(campoTotal,total) || !sobra.empty() || linha!=reconstruida) return sintaxe;
    if(!total || total>=contexto) return "request total outside 1 to contexto-1";
    if(!campoReaproveitar.empty()) {
        if(campoReaproveitar.rfind("reaproveitar=",0)!=0 || !decimal(campoReaproveitar.substr(13),reaproveitar))
            return sintaxe;
        if(reaproveitar>=total) return "request reaproveitar outside 0 to total-1";
    }
    if(!campoFNV.empty()) {
        const std::string hexa=campoFNV.rfind("fnv=",0)==0 ? campoFNV.substr(4) : std::string{};
        if(hexa.empty() || hexa.size()>16 || hexa.find_first_not_of("0123456789abcdefABCDEF")!=std::string::npos)
            return sintaxe;
        fnv=std::stoull(hexa,nullptr,16);
    }
    if(reaproveitar && campoFNV.empty()) return "reaproveitar greater than zero requires fnv=<hex> of the prefix ids";
    if(!reaproveitar && !campoFNV.empty()) return "fnv only with reaproveitar greater than zero";
    cabecalho.total=uint32_t(total);
    cabecalho.reaproveitar=uint32_t(reaproveitar);
    cabecalho.fnv=fnv;
    return {};
}

/** Conduz requisições textuais (uma a quatro com tamanhos no argv, ou ilimitadas na sessão aberta) com geração
 *   interativa.
 * @tparam Laco laço existente M1 ou MTP, sem alterar seu parser numérico
 * @param laco laço já ligado aos bancos e estados reais
 * @param entrada stdin normal, sem tokens de geração antecipados
 * @param protocolo saída original do transporte
 * @param totais prompts imutáveis admitidos antes de HIP, um por requisição, na ordem dos `fim`; vazio na sessão aberta
 * @param continuacaoGPU aceita, depois do prompt da requisição, blocos de continuação só na GPU
 * @param executor dono externo cujo resíduo deve estar liberado no fim
 * @param plug coordenador NPU opcional, com prefixo finito previamente reservado (na sessão aberta, ampliável)
 * @param sessaoAberta prefill_sessao=aberta: cada requisição começa por `requisicao <total>`; EOF entre requisições
 * @param contexto contexto máximo da troca, limite do total do cabeçalho na sessão aberta
 * @param bases KVPREFIXO no lote textual: base de cada requisição (prefill_prefixo_reaproveitado); vazio desliga
 * @param prefixoSessao KVPREFIXO na sessão aberta (prefill_prefixo_reaproveitado=sessao): base e fnv no cabeçalho
 * @return contagem autoritativa devolvida pelo mesmo laço, com recusada=true quando a primeira linha foi recusada
 *   (nunca na sessão aberta, em que a recusa é por requisição)
 * @throws std::runtime_error prompt, fase, fim, continuação, retomada ou entrada incompatível depois da primeira linha
 * @llmdoc Recusa limpa (RecusaProtocolo, modo_serve.h): a primeira linha da troca, antes de qualquer mudança de
 *   estado, passa pela leitura da linha contra o plano (posição, tokens, quantidade exata do prefixo ou da cauda,
 *   identidade E3) e pela validar_forma do executor grande (validar_linha_M8B e plug E3); só depois sai o carimbo
 *   GPU da chegada. Uma falha aí, ou a RecusaProtocolo do atender (requisição fechada), responde `recusado
 *   <motivo>` e a troca fica recusada: as linhas seguintes recebem `recusado` sem processamento e o EOF encerra
 *   normalmente, sem o `fim` (Contagem::recusada; o chamador marca Host::trocaRecusada e o concluir_E3_HOST
 *   aceita a rota E3 sem comando consumido, devolvendo 0). Depois da primeira
 *   linha, toda falha continua fatal. Não cria lançamentos do modelo, espera ou fallback. Só blocos2048 no prefixo; a cauda vem
 *   como um único bloco externo com exatamente o resto do prompt (exige executor externo)
 *   ou como passos M1. MTP começa após todo o prompt. Cada `fim` encerra uma requisição e
 *   reinicia os consumidos; o último `fim` encerra o plano, e texto depois dele é recusado.
 *   Com uma requisição o plug confere o prefixo único; com várias, cada `fim` conclui a
 *   requisição do lote E3 (trabalhador reiniciado no bloco seguinte) e o último confere o
 *   lote inteiro. A continuação (opt-in) é um bloco de 1..2047 tokens durante a geração: fica
 *   fora do plano NPU (M2048) e a ordem (posição = próxima do laço) é conferida pelo laço.
 *   O laço publica cada resposta antes de ler a próxima linha; EOF exige o último fim confirmado.
 *   Com executor externo, um bloco do prompt que não é o último responde pelo atender
 *   (mesma linha e flush do rodar) e deixa o draft-prefill pendente para o atender da
 *   linha seguinte. Se essa linha é outro bloco do prompt (prefixo ou cauda), já
 *   validado, o executor começa antes o Engram dele (antecipar_engram_bloco_seguinte)
 *   e o atender estaciona o draft-prefill pendente (cópia do resíduo em banco próprio,
 *   quando a reserva existe) em vez de rodá-lo entre os blocos. O último bloco do
 *   prompt segue pelo rodar: depois da resposta (o primeiro token) rodam os
 *   draft-prefill estacionados, em ordem, e o do último bloco.
 *   Carimbos (só instrumentação): cada linha `bloco`, depois de lida e validada, avisa o executor da chegada
 *   (no primeiro bloco da requisição ele envia à GPU, sem espera, um carimbo de
 *   relógio); toda linha `bloco`, as quatro primeiras depois do prompt e o `fim`
 *   publicam `carimbo_condutor` com chegada, resposta e volta no relógio HOST.
 *   Com prefill_M8B=sim, o prefixo do prefill grande (blocos de 2048 e cauda de 16 ou mais) que passa de 2048 vem
 *   em linhas `bloco` de min(capacidade do executor, o que falta do prefixo) tokens, cada uma na posição seguinte:
 *   sem prefill_pedaco_M8B a capacidade é o maior prefixo e a linha é uma só (`bloco 0`); com ela a capacidade é o
 *   pedaço (múltiplo de 2048), então toda linha começa num múltiplo de 2048 e os sub-blocos coincidem com os blocos
 *   de 2048 da B3. O executor divide cada linha (parte M8B e resto legado) e a cauda menor que 16 segue em M1. A
 *   identidade NPU do sub-bloco de 2048 na posição da linha só é conferida quando a linha tem esse sub-bloco cheio.
 *   Sessão aberta (FRENTE-SESSAO): entre requisições só o cabeçalho é aceito (ler_cabecalho_requisicao). Válido, abre
 *   a requisição no plug (amplia o plano NPU com o prefixo dela) e responde `requisicao <ordinal>`; inválido, ou com
 *   reaproveitar maior que zero sem prefill_prefixo_reaproveitado=sessao ou fora do prefixo guardado, ou qualquer
 *   outra linha, responde `recusado
 *   <motivo>` e a sessão continua entre requisições, sem tocar laço, executor ou plug. A primeira linha de cada
 *   requisição é recusável como a primeira linha da troca (mesmas validações, mesmo ponto antes do carimbo GPU e da
 *   abertura do laço): recusada, o plug devolve a capacidade do cabeçalho (cancelar_requisicao_sessao) e a sessão
 *   volta para entre requisições com o mesmo ordinal. Depois da primeira linha valem as mesmas regras do texto, e
 *   uma linha errada no meio da requisição continua fatal (estado parcial não é recuperável). Cada `fim` conclui a
 *   requisição no plug (concluir_requisicao_sessao). O EOF só é aceito entre requisições e confere a sessão inteira
 *   no plug. As linhas `sessao_aberta requisicao=<n> ...` do stderr marcam abertura, recusa e conclusão.
 *   Reaproveitamento do prefixo (KVPREFIXO, bases não vazias ou prefixoSessao): a guarda G da requisição é o último
 *   múltiplo de 2048 do prompt; com G acima da base, uma linha do prompt termina exatamente em G (as linhas até G são
 *   de min(capacidade, G − consumidos) tokens e a seguinte começa em G) e, logo depois da resposta dela, o laço guarda
 *   o prefixo (guardar_prefixo). No lote, uma requisição com base B > 0 começa pela linha `retomar B <fnv
 *   hexadecimal>` (responde `retomado B`), que abre a requisição a partir do prefixo guardado (retomar_prefixo); uma
 *   requisição seguinte com base 0 descarta o prefixo guardado antes da primeira linha. Na sessão aberta
 *   (JUNCAO-KV-SESSAO) a base vem do cabeçalho `requisicao <total> reaproveitar=B fnv=<hex>`: B e o fnv são
 *   conferidos contra o prefixo guardado ainda no cabeçalho (divergência = `recusado`, sem tocar nada), o plug abre a
 *   requisição com o prefixo NPU de B a G. A retomada com B > 0 precede o processamento da primeira linha, depois
 *   das validações do condutor; a recusa do laço depois da retomada é fatal. Com base 0, os metadados anteriores
 *   só são descartados após a aceitação da primeira linha pelo laço, antes de guardar o prefixo novo. A recusa
 *   nessa via deixa o prefixo anterior intacto para a próxima requisição. Em todos os casos o prompt segue a partir de B e a partição
 *   em sub-blocos é a de uma troca nova com base 0 e os mesmos prompts.
 */
template<class Laco>
LacoServe::Contagem rodar_serve_texto(Laco& laco,std::istream& entrada,std::FILE* protocolo,
    const std::vector<uint32_t>& totais,bool continuacaoGPU,ExecutorPrefillGrandeHIP* executor,
    prefill_grande::npu::CoordenadorPrefillE3* plug,bool sessaoAberta=false,uint32_t contexto=0,
    const std::vector<uint32_t>& bases={},bool prefixoSessao=false) {
    if(sessaoAberta ? (!totais.empty() || !contexto) : totais.empty())
        throw std::runtime_error("text without an admitted request, or open session with totals in argv or without a context");
    const bool reaproveitarLote=!bases.empty();               ///< KVPREFIXO pelo lote textual (linha `retomar`)
    const bool reaproveitar=reaproveitarLote || prefixoSessao;  ///< KVPREFIXO ligado (lote ou sessão aberta)
    if(reaproveitarLote && (sessaoAberta || bases.size()!=totais.size() || !executor || bases.front()))
        throw std::runtime_error("reused prefix requires one base per request, the large executor and base 0 in the first");
    if(prefixoSessao && (!sessaoAberta || !executor))
        throw std::runtime_error("reused prefix in the session requires an open session and the large executor");
    size_t requisicao=0;
    uint32_t consumidos=0;
    bool terminou=false;
    bool emRequisicao=!sessaoAberta;  ///< sessão aberta: só depois de um cabeçalho válido e até o `fim`
    uint32_t totalSessao=0;           ///< total declarado no cabeçalho da requisição aberta da sessão
    uint32_t baseSessao=0;            ///< KVPREFIXO na sessão: base (reaproveitar) do cabeçalho da requisição aberta
    uint64_t fnvSessao=0;             ///< KVPREFIXO na sessão: fnv do cabeçalho da requisição aberta
    /**
     * KVPREFIXO: base da requisição r (0 sem reaproveitamento ou depois da última do lote; na sessão, a do cabeçalho).
     * @param r ordinal da requisição
     * @return uint32_t base
     */
    const auto baseDe=[&](size_t r)->uint32_t {
        if(sessaoAberta) return prefixoSessao ? baseSessao : 0u;
        return reaproveitarLote && r<bases.size() ? bases[r] : 0u;
    };
    std::vector<int32_t> idsRequisicao;  ///< KVPREFIXO: ids do prompt da requisição aberta desde a posição 0
    bool aguardandoRetomada=false;       ///< KVPREFIXO no lote: a requisição aberta tem base > 0 e ainda não recebeu `retomar`
    /**
     * Desfaz a requisição da sessão aberta cuja primeira linha foi recusada.
     * @return void
     * @throws std::logic_error do plug, se algum comando da requisição já tiver sido submetido
     * @llmdoc Devolve a capacidade NPU do cabeçalho e volta para entre requisições sem avançar o ordinal. O prefixo
     *   guardado (KVPREFIXO) não foi tocado: a retomada só acontece depois das validações da primeira linha.
     */
    const auto cancelarRequisicaoSessao=[&] {
        if(plug) plug->cancelar_requisicao_sessao(requisicao);
        emRequisicao=false;
        consumidos=0;baseSessao=0;fnvSessao=0;totalSessao=0;
        idsRequisicao.clear();
        std::fprintf(stderr,"sessao_aberta request=%zu state=rejected_in_first_row\n",requisicao);
        std::fflush(stderr);
    };
    bool draftAdiado=false;  ///< a linha anterior respondeu sem o draft-prefill, que o atender desta linha conclui
    LacoServe::Contagem contagem{};
    uint32_t linhasDepoisDoPrompt=0;  ///< carimbos do condutor: só as primeiras linhas depois do prompt
    bool recusada=false;  ///< a primeira linha foi recusada (`recusado <motivo>`): a troca só espera o EOF
    std::string linha;
    while(std::getline(entrada,linha)) {
        const uint64_t chegadaLinha=instante_HOST_ns();
        if(!linha.empty() && linha.back()=='\r') linha.pop_back();
        if(recusada) {
            responder_recusa(protocolo,"exchange closed by the rejection of the first line; close the input");
            continue;
        }
        if(!emRequisicao) {
            // Sessão aberta entre requisições: só o cabeçalho; recusa sem tocar laço, executor nem plug.
            CabecalhoRequisicao cabecalho;
            std::string motivo=ler_cabecalho_requisicao(linha,contexto,cabecalho);
            if(motivo.empty() && cabecalho.reaproveitar) {
                // KVPREFIXO: base e fnv conferidos contra o prefixo guardado antes de qualquer mudança de estado.
                if(!prefixoSessao) motivo="prefix KV reuse unavailable in this exchange (reaproveitar=0)";
                else if constexpr (requires { laco.posicao_prefixo_guardado(); laco.fnv_prefixo_guardado(); }) {
                    if(cabecalho.reaproveitar!=uint32_t(laco.posicao_prefixo_guardado()))
                        motivo="reaproveitar="+std::to_string(cabecalho.reaproveitar)+
                               " outside the saved prefix ("+std::to_string(laco.posicao_prefixo_guardado())+")";
                    else if(cabecalho.fnv!=laco.fnv_prefixo_guardado())
                        motivo="prefix ids fnv differs from the saved prefix";
                } else {
                    motivo="loop without prefix reuse";
                }
            }
            if(!motivo.empty()) {
                responder_recusa(protocolo,motivo);
                std::fprintf(stderr,"sessao_aberta request=%zu state=header_rejected\n",requisicao);
                std::fflush(stderr);
                continue;
            }
            if(plug) {
                try { plug->abrir_requisicao_sessao(requisicao,cabecalho.total,cabecalho.reaproveitar); }
                catch(const std::invalid_argument& e) {
                    // Só a forma do pedido (capacidade do plano NPU): o plug não mudou nada.
                    responder_recusa(protocolo,e.what());
                    std::fprintf(stderr,"sessao_aberta request=%zu state=header_rejected_by_plug\n",requisicao);
                    std::fflush(stderr);
                    continue;
                }
            }
            totalSessao=cabecalho.total;
            baseSessao=cabecalho.reaproveitar;
            fnvSessao=cabecalho.fnv;
            consumidos=baseSessao;  // KVPREFIXO: o prompt da requisição segue a partir da base
            idsRequisicao.clear();
            emRequisicao=true;
            if(std::fprintf(protocolo,"requisicao %zu\n",requisicao)<0 || std::fflush(protocolo))
                throw std::runtime_error("text protocol closed");
            std::fprintf(stderr,"sessao_aberta request=%zu total=%u base=%u state=open\n",requisicao,totalSessao,
                         baseSessao);
            std::fflush(stderr);
            continue;
        }
        const bool linhaBloco=linha.rfind("bloco ",0)==0;
        if(terminou) throw std::runtime_error("text after the last fim of the text plan");
        // KVPREFIXO no lote: a requisição com base > 0 abre pela linha `retomar <base> <fnv hexadecimal>`, antes de
        // qualquer outra; ela não passa pelo laço textual (não é bloco, passo nem fim) e responde `retomado <base>`.
        if(reaproveitarLote && (aguardandoRetomada || linha.rfind("retomar ",0)==0)) {
            unsigned long long base=0,fnv=0;
            char sobra=0;
            if(!aguardandoRetomada || linha.rfind("retomar ",0)!=0 ||
               std::sscanf(linha.c_str(),"retomar %llu %llx %c",&base,&fnv,&sobra)!=2 || base!=baseDe(requisicao))
                throw std::runtime_error("request with a reused prefix requires `retomar "+
                    std::to_string(baseDe(requisicao))+" <fnv>` as the first line");
            if constexpr (requires { laco.retomar_prefixo(int32_t{},uint64_t{}); laco.ids_prefixo_guardado(); }) {
                laco.retomar_prefixo(int32_t(base),uint64_t(fnv));
                idsRequisicao=laco.ids_prefixo_guardado();
            } else {
                throw std::runtime_error("loop without prefix reuse");
            }
            if(std::fprintf(protocolo,"retomado %llu\n",base)<0 || std::fflush(protocolo))
                throw std::runtime_error("text protocol closed");
            aguardandoRetomada=false;
            continue;
        }
        // Só a primeira linha da troca (na sessão aberta, a de cada requisição) é recusável: antes dela nada tocou o
        // executor, o plug nem a GPU, e o `fim` anterior já concluiu tudo da requisição anterior. Na sessão com
        // prefixo reaproveitado a primeira linha começa na base do cabeçalho.
        const bool recusavel=(sessaoAberta || requisicao==0) && consumidos==baseDe(requisicao) && !draftAdiado;
        const uint32_t totalPrompt=sessaoAberta ? totalSessao : totais[requisicao];
        uint32_t prefixo=totalPrompt/2048*2048;
        const uint32_t guarda=totalPrompt/2048*2048;  ///< KVPREFIXO: posição em que o prefixo da requisição é guardado
        uint32_t linhaPrefixo=2048;  ///< tokens da linha `bloco` do prefixo esperada nesta posição
        // prefill_M8B=sim (executor com capacidade acima de 2048): o prefixo do prefill grande, cauda de 16 ou mais
        // incluída, vai em linhas de min(capacidade, o que falta) quando passa de 2048: uma só sem pedaços, ou
        // pedaços sucessivos com prefill_pedaco_M8B; o executor faz a partição de cada linha (parte M8B e resto).
        // Com o reaproveitamento ligado, a linha que cruzaria a guarda termina nela (sub-blocos alinhados a 2048).
        if(executor && executor->capacidade()>2048 && prefixo_grande_texto(totalPrompt)>2048) {
            prefixo=prefixo_grande_texto(totalPrompt);
            const uint32_t fimLinha=reaproveitar && consumidos<guarda ? guarda : prefixo;
            linhaPrefixo=std::min(executor->capacidade(),fimLinha-std::min(consumidos,fimLinha));
        }
        uint32_t avancar=0;
        std::vector<int64_t> tokensBloco;  ///< tokens de um bloco do prompt (prefixo ou cauda), vazio nas demais linhas
        int64_t posicaoBloco=-1;
        try {
            if(linha=="fim") {
                if(consumidos!=totalPrompt) throw std::runtime_error("text fim before consuming the prompt");
                if(executor) executor->conferir_fim_lote();
                if(plug && sessaoAberta) plug->concluir_requisicao_sessao(requisicao);
                else if(plug && totais.size()==1) plug->conferir_prefixo_consumido();
                else if(plug) {
                    plug->concluir_requisicao_lote(requisicao);
                    if(requisicao+1==totais.size()) plug->conferir_lote_consumido();
                }
            } else if(consumidos<totalPrompt) {
                if(consumidos<prefixo) {
                    if(linha.rfind("bloco ",0)!=0) throw std::runtime_error("text prefix requires bloco2048");
                    std::istringstream partes(linha.substr(6));
                    int64_t posicao=-1,token=-1;
                    if(!(partes>>posicao) || posicao!=consumidos)
                        throw std::runtime_error("text prefix position outside the plan");
                    for(;;) {
                        partes>>std::ws;
                        if(partes.eof()) break;
                        if(!(partes>>token) || token<0 || token>INT32_MAX || ++avancar>linhaPrefixo)
                            throw std::runtime_error("invalid text block");
                        tokensBloco.push_back(token);
                    }
                    if(avancar!=linhaPrefixo)
                        throw std::runtime_error("text bloco does not contain the "+std::to_string(linhaPrefixo)+" tokens of the plan");
                    // Nas linhas do M8B o primeiro comando NPU é o do sub-bloco de 2048 na mesma posição; a linha
                    // final de um pedaço pode ter só a cauda (menos de 2048), que fica fora do plano NPU.
                    if(plug && linhaPrefixo>=2048) plug->validar_identidade_bloco(requisicao,2048,posicao);
                    posicaoBloco=posicao;
                } else if(linha.rfind("bloco ",0)==0) {
                    if(!executor || consumidos!=prefixo) throw std::runtime_error("block tail requires an external executor and a complete prefix");
                    std::istringstream partes(linha.substr(6));
                    int64_t posicao=-1,token=-1;
                    if(!(partes>>posicao) || posicao!=consumidos)
                        throw std::runtime_error("text tail position outside the plan");
                    for(;;) {
                        partes>>std::ws;
                        if(partes.eof()) break;
                        if(!(partes>>token) || token<0 || token>INT32_MAX || ++avancar>totalPrompt-prefixo)
                            throw std::runtime_error("invalid text tail block");
                        tokensBloco.push_back(token);
                    }
                    if(avancar!=totalPrompt-prefixo) throw std::runtime_error("tail block does not contain the rest of the prompt");
                    posicaoBloco=posicao;
                } else {
                    const auto pedido=ler_pedido(linha);
                    if(pedido.posicao!=int32_t(consumidos)) throw std::runtime_error("text tail out of order");
                    avancar=1;
                }
            } else if(linha.rfind("bloco ",0)==0 && continuacaoGPU) {
                if(!executor) throw std::runtime_error("text continuation requires an external executor");
                std::istringstream partes(linha.substr(6));
                int64_t posicao=-1,token=-1;
                uint32_t tokens=0;
                if(!(partes>>posicao) || posicao<int64_t(totalPrompt))
                    throw std::runtime_error("text continuation before the end of the prompt");
                for(;;) {
                    partes>>std::ws;
                    if(partes.eof()) break;
                    if(!(partes>>token) || token<0 || token>INT32_MAX || ++tokens>=2048)
                        throw std::runtime_error("invalid text continuation or with M2048 (outside the NPU plan)");
                }
                if(!tokens) throw std::runtime_error("text continuation without tokens");
            } else if(linha.rfind("bloco ",0)==0 || linha.rfind("forcar ",0)==0) {
                throw std::runtime_error("text generation requires passo or mtp, without a new prompt/forced replay");
            }
            // Na primeira linha, a forma do executor grande (validar_linha_M8B e plug E3 inclusive) é conferida aqui,
            // antes do carimbo GPU da chegada; o atender repete a mesma conferência.
            if(recusavel && executor && !tokensBloco.empty())
                executor->validar_forma(uint32_t(tokensBloco.size()),posicaoBloco);
        } catch(const std::exception& e) {
            if(!recusavel) throw;
            responder_recusa(protocolo,e.what());
            if(sessaoAberta) cancelarRequisicaoSessao();
            else recusada=true;
            continue;
        }
        // JUNCAO-KV-SESSAO: feitas as validações do condutor, restaura a base positiva já conferida no cabeçalho.
        // Falha depois da retomada é fatal. Com base 0, o prefixo só é invalidado após a aceitação pelo laço.
        bool retomadaNestaLinha=false;
        if(sessaoAberta && prefixoSessao && recusavel) {
            if constexpr (requires { laco.retomar_prefixo(int32_t{},uint64_t{}); laco.ids_prefixo_guardado();
                                     laco.invalidar_prefixo(); }) {
                if(baseSessao) {
                    laco.retomar_prefixo(int32_t(baseSessao),fnvSessao);
                    idsRequisicao=laco.ids_prefixo_guardado();
                    retomadaNestaLinha=true;
                }
            } else {
                throw std::runtime_error("loop without prefix reuse");
            }
        }
        /**
         * Trata a recusa do laço na primeira linha: na sessão, desfaz a requisição; fora dela, encerra a troca.
         * @return void
         * @throws std::runtime_error recusa depois da retomada do prefixo (o laço já abriu a requisição)
         */
        const auto recusaDoLaco=[&] {
            if(retomadaNestaLinha)
                throw std::runtime_error("loop refusal after resuming the saved prefix");
            if(sessaoAberta) cancelarRequisicaoSessao();
            else recusada=true;
        };
        if(executor && linhaBloco) executor->carimbar_chegada_linha(consumidos==baseDe(requisicao));
        if(reaproveitar) for(const int64_t token:tokensBloco) idsRequisicao.push_back(int32_t(token));
        if(draftAdiado && !tokensBloco.empty()) executor->antecipar_engram_bloco_seguinte(tokensBloco,int32_t(posicaoBloco));
        const bool adiarDraft=executor && !tokensBloco.empty() && consumidos+avancar<totalPrompt;
        const bool linhaDepoisDoPrompt=consumidos>=totalPrompt;
        uint64_t respostaLinha=0;
        if(adiarDraft) {
            std::string resposta;
            try { resposta=laco.atender(linha); }
            catch(const RecusaProtocolo& recusa) {
                // O atender só recusa com a requisição fechada (primeira linha): nada mudou desde o carimbo.
                responder_recusa(protocolo,recusa.what());
                recusaDoLaco();
                continue;
            }
            if(std::fprintf(protocolo,"%s\n",resposta.c_str())<0 || std::fflush(protocolo))
                throw std::runtime_error("text protocol closed");
            respostaLinha=instante_HOST_ns();
        } else {
            std::istringstream pedido(linha+"\n");
            uint64_t recusasAntes=0;
            if constexpr (requires { laco.recusas(); }) recusasAntes=laco.recusas();
            contagem=laco.rodar(pedido,protocolo);
            if constexpr (requires { laco.recusas(); }) {
                if(laco.recusas()!=recusasAntes) {  // o rodar já publicou `recusado`
                    recusaDoLaco();
                    continue;
                }
            }
            if constexpr (requires { laco.instante_resposta_ns(); }) respostaLinha=laco.instante_resposta_ns();
        }
        // Carimbos do condutor (TTFT → primeiro mtp): todo bloco, as 4 primeiras linhas depois do prompt e o fim.
        if(linhaBloco || linha=="fim" || (linhaDepoisDoPrompt && linhasDepoisDoPrompt<4)) {
            const char* tipo=linhaBloco ? "bloco" : linha=="fim" ? "fim" : linha.rfind("mtp ",0)==0 ? "mtp" : "outra";
            if(std::fprintf(stderr,"stamp_conductor request=%zu type=%s consumed_before=%u after_prompt=%u arrival_HOST_ns=%llu response_HOST_ns=%llu roundtrip_HOST_ns=%llu scope=response_0_without_stamp_of_loop\n",
                    requisicao,tipo,consumidos,linhaDepoisDoPrompt ? linhasDepoisDoPrompt+1 : 0u,
                    (unsigned long long)chegadaLinha,(unsigned long long)respostaLinha,
                    (unsigned long long)instante_HOST_ns())<0)
                throw std::runtime_error("conductor stamp cannot be published");
        }
        if(linhaDepoisDoPrompt) ++linhasDepoisDoPrompt;
        // A primeira linha aceita pode reescrever as páginas do prefixo anterior.
        // Uma recusa do laço não pode apagar os metadados desse prefixo.
        if(sessaoAberta && prefixoSessao && recusavel && !baseSessao) {
            if constexpr (requires { laco.invalidar_prefixo(); }) laco.invalidar_prefixo();
        }
        draftAdiado=adiarDraft;
        consumidos+=avancar;
        // KVPREFIXO: a linha do prompt que termina na guarda (acima da base) guarda o prefixo logo depois da resposta.
        if(reaproveitar && !tokensBloco.empty() && consumidos==guarda && guarda>baseDe(requisicao)) {
            if constexpr (requires { laco.guardar_prefixo(int32_t{},idsRequisicao); }) {
                laco.guardar_prefixo(int32_t(consumidos),
                    std::vector<int32_t>(idsRequisicao.begin(),idsRequisicao.begin()+guarda));
            } else {
                throw std::runtime_error("loop without prefix reuse");
            }
        }
        if(linha=="fim") {
            linhasDepoisDoPrompt=0;
            idsRequisicao.clear();
            if(sessaoAberta) {
                std::fprintf(stderr,"sessao_aberta request=%zu total=%u base=%u state=completed\n",requisicao,
                             totalSessao,baseSessao);
                std::fflush(stderr);
                emRequisicao=false;totalSessao=0;baseSessao=0;fnvSessao=0;consumidos=0;++requisicao;
            } else {
                if(++requisicao==totais.size()) terminou=true;
                consumidos=baseDe(requisicao);
                aguardandoRetomada=consumidos>0;
                if(reaproveitarLote && !terminou && !consumidos) {
                    if constexpr (requires { laco.invalidar_prefixo(); }) laco.invalidar_prefixo();
                    else throw std::runtime_error("loop without prefix reuse");
                }
            }
        }
    }
    if(!entrada.eof() || entrada.bad() || (sessaoAberta ? emRequisicao : (!terminou && !recusada)))
        throw std::runtime_error("text EOF without the last fim confirmed or invalid read");
    if(sessaoAberta) {
        if(plug) plug->conferir_sessao_consumida();
        std::fprintf(stderr,"sessao_aberta requests=%zu state=closed_by_EOF\n",requisicao);
        std::fflush(stderr);
    }
    contagem.recusada=recusada;
    return contagem;
}

/**
 * KVPREFIXO: banco do prefixo guardado no dispositivo, uma cópia de cada estado do alvo que não é cache da QSA.
 * @llmdoc Os estados do alvo são os mesmos bancos no target M1, no verify M4, nas formas de prefill e no executor
 *   grande (vinculados por nome: servir_mtp e ligacao_prefill_grande.h), então copiar os do target M1 basta. Ficam de
 *   fora os quatro caches da QSA (k, v, raw e compressed), indexados pela posição. As cópias device→device vão
 *   enfileiradas no fluxo nulo (hipMemcpyAsync), que as executa na ordem, entre uma sincronização do dispositivo antes
 *   (há fluxos sem bloqueio, de captura e da cabeça draft) e uma espera só depois da última: o guardar acontece uma vez
 *   por requisição, entre linhas do prompt, e o restaurar antes do primeiro lançamento da requisição retomada. Na
 *   volta das duas o dispositivo está parado, contrato de quem as chama (a árvore Radix do lote copia logo em seguida
 *   sem nova sincronização). Os bancos são reservados
 *   antes do Engram, como os demais da rota grande (o nível quente usa a memória medida depois de todos).
 */
class GuardaPrefixoHIP final : public GuardaPrefixoServe {
    /** Um estado e a sua cópia no banco. */
    struct Copia { uint64_t vivo=0,banco=0,bytes=0; std::string nome; };
    std::vector<Copia> copias_;
    uint64_t bytesBanco_=0;
    bool guardado_=false;
public:
    /**
     * Diz se o estado é um dos caches da QSA (indexados pela posição, fora do banco).
     * @param nome nome do estado no manifesto
     * @return bool verdadeiro para k_cache, v_cache, raw_key_cache e compressed_key_cache
     */
    static bool cache_QSA(const std::string& nome) {
        return termina_com(nome,".k_cache") || termina_com(nome,".v_cache") || termina_com(nome,".raw_key_cache") ||
               termina_com(nome,".compressed_key_cache");
    }
    /**
     * Reserva um banco por estado do alvo fora dos caches da QSA.
     * @param h sessão proprietária das alocações
     * @param ls ligações do target M1
     * @param enderecos endereços vinculados do target M1 (Programa::end)
     * @throws std::runtime_error estado sem endereço, nenhum estado a guardar ou alocação recusada
     */
    GuardaPrefixoHIP(Host& h,const std::vector<Ligacao>& ls,const std::vector<uint64_t>& enderecos) {
        size_t caches=0;
        for(const auto& l:ls) {
            if(l.categoria!="estado") continue;
            if(cache_QSA(l.nome)) { ++caches; continue; }
            const uint64_t vivo=enderecos.at(l.buffer);
            if(!vivo || !l.bytes) throw std::runtime_error("saved prefix state without an address: "+l.nome);
            const uint64_t bytes=prefill_grande::alinhar_bytes(l.bytes);
            const uint64_t banco=mk_alocar(h.s,bytes);
            if(!banco) throw std::runtime_error("saved prefix bank "+l.nome+": "+mk_erro(h.s));
            copias_.push_back({vivo,banco,l.bytes,l.nome});
            bytesBanco_+=bytes;
        }
        if(copias_.empty() || !caches) throw std::runtime_error("saved prefix without recurrence states or without QSA caches in the target");
        std::printf("serve reserve_prefix_saved_before_engram=%llu states=%zu caches_QSA_outside=%zu\n",
            (unsigned long long)bytesBanco_,copias_.size(),caches);
        std::fflush(stdout);
    }
    /**
     * @copydoc GuardaPrefixoServe::guardar
     * @throws std::runtime_error falha HIP na sincronização ou no enfileiramento de uma cópia
     * @llmdoc Sincroniza, enfileira as cópias estado → banco no fluxo nulo e sincroniza uma vez depois da última.
     */
    void guardar() override {
        HIPW(hipDeviceSynchronize());
        for(const auto& c:copias_)
            HIPW(hipMemcpyAsync(reinterpret_cast<void*>(c.banco),reinterpret_cast<const void*>(c.vivo),size_t(c.bytes),
                                hipMemcpyDeviceToDevice,nullptr));
        HIPW(hipDeviceSynchronize());
        guardado_=true;
    }
    /**
     * @copydoc GuardaPrefixoServe::restaurar
     * @throws std::runtime_error restauração sem banco guardado, falha HIP na sincronização ou no enfileiramento
     * @llmdoc Sincroniza, enfileira as cópias banco → estado no fluxo nulo e sincroniza uma vez depois da última.
     */
    void restaurar() override {
        if(!guardado_) throw std::runtime_error("prefix restore without a saved bank");
        HIPW(hipDeviceSynchronize());
        for(const auto& c:copias_)
            HIPW(hipMemcpyAsync(reinterpret_cast<void*>(c.vivo),reinterpret_cast<const void*>(c.banco),size_t(c.bytes),
                                hipMemcpyDeviceToDevice,nullptr));
        HIPW(hipDeviceSynchronize());
    }
};

#include "servir_lote_justaposto.h"

/**
 * Entrada do `modo=serve`: despacha diretamente para `servir_mtp_lote` com formas sintetizadas em memória.
 *
 * @param h host (sessão, bancos de peso carregados)
 * @param o opções validadas (`serve_lote` obrigatório)
 * @param plano plano com os bancos de peso
 * @param cfg `text_config` do checkpoint
 * @param protocolo fluxo do protocolo (`separar_protocolo`)
 * @return int `0` no fim limpo do protocolo
 * @throws std::runtime_error falhas de alocação, HIP ou protocolo
 * @llmdoc Todos os modelos Qwen operam exclusivamente em `servir_mtp_lote` sobre executores nativos `hipGraph_t`
 *   e formas sintetizadas em memória (`estado_vaga_qwen_hip.h`), sem `.mkg1`/`.tsv`.
 */
int servir(Host& h,const Opcoes& o,const Plano& plano,const json::Valor& cfg,std::FILE* protocolo) {
    return servir_mtp_lote(h,o,plano,cfg,protocolo);
}
}  // namespace

/**
 * Corpo do motor trocável: sessão, bancos e modo=serve com programa (ver o cabeçalho), sobre os bancos de peso
 * entregues pelo residente; com quantidade_bancos = 0 (lançador de processo novo) o motor aloca, zera e carrega os
 * pesos ele mesmo.
 *
 * @param argc número de argumentos
 * @param argv ver o uso
 * @param residentes bancos de peso entregues pelo residente_pesos, ou nenhum banco (carga própria)
 * @return int código do servir (0 = passou, 1 = falhou); 2 = erro de uso/HIP
 * @llmdoc HOST sobrevive ao desenrolamento do serve; os dois catches barram
 *   pendência HIP do perfil antes de fechar E3 ou retornar. A fronteira lexical
 *   do executor externo já retém seus pais antes de chegar aqui. Impedimento do dono E3 (fatal ou retenção): a
 *   espera dele, nos catches e em todo fechamento explícito (fronteira, concluir_E3_HOST, montagem do prefill_lote),
 *   vai até PRAZO_FRONTEIRA_E3 (20 s); com o impedimento de pé, sai `FALHA-FRONTEIRA-E3 origem=<ponto>` e o processo
 *   (na DLL, o residente inteiro) termina por std::_Exit com o código 70, sem rodar destrutor nenhum. Saída do SO
 *   nunca é fence: ela só torna a falha explícita para a recuperação. A retenção da pendência HIP sem
 *   cerca (reter_prefill_pendente_HOST, só com perfil_prefill ou diagnostico_prefill_MOE, que o serve_lote recusa)
 *   continua sem prazo, inclusive sem run XRT.
 *   O protocolo é separado antes da leitura das opções: toda recusa (do ler_opcoes ou a daqui) sai no stderr da
 *   captura. Só o modo=serve com programa e carga é aceito; qualquer outro modo, so_carga ou amostra é recusado logo
 *   depois da leitura das opções, antes do HIP.
 */
int executar_motor(int argc,char** argv,const InterfaceMotor& residentes) {
    Host h;
    try {
        // Antes da leitura das opções, do mk_criar (a sessão imprime no stdout) e da recusa abaixo: toda linha RESULTADO
        // do catch, inclusive a de opção recusada pelo ler_opcoes, vai ao stderr da captura, nunca ao canal do protocolo.
        std::FILE* protocolo=separar_protocolo();
#if !defined(_WIN32)
        struct FecharProtocoloPosix {
            std::FILE* f;
            ~FecharProtocoloPosix() { if(f) { std::fflush(f); std::fclose(f); } }
        } protocolo_guarda{protocolo};
#endif
        const Opcoes o=ler_opcoes(argc,argv);
        if(o.modo!="serve" || o.so_carga || !o.amostra.empty() || !o.carregar)
            throw std::runtime_error("resident engine: only modo=serve with programa and load, without so_carga or sample");
        marcar_memoria_troca("motor_inicio");
        if(!o.prefill_lote.empty()) {
#if defined(_WIN32) || defined(MK395_COM_NPU_E3)
            const unsigned cmdsE3=prefill_grande::npu::comandos_plano_E3(politica_prefill_E3(o));
#else
            const unsigned cmdsE3=0u;
#endif
            std::fprintf(stderr,"BATCH prefill plan_admitted_before_HIP=yes requests=%zu commands=%u weights_loads=1 banks_reused=yes residency_physical_not_promised=yes source=%s\n",
                o.casosPrefillLote.size(),cmdsE3,o.prefill_lote.c_str());
            std::fflush(stderr);
        }
        if(o.prefill_total_tokens) {
            std::fprintf(stderr,"CONTROL prefill_total plan=blocks2048 tokens=%u blocks=%u NPU=%u requests=1 protocol_integral_admitted=yes source=%s\n",
                o.prefill_total_tokens,o.prefill_total_tokens/2048,unsigned(!o.prefill_NPU.empty()),o.pedidos.c_str());
            std::fflush(stderr);
        }
        if(o.prefill_NPU_tokens) {
            std::fprintf(stderr,"INTERVENTION NPU plan=blocks2048 layer=0 operator=input_GDN tokens=%u commands=%u requests=1 protocol_integral_admitted=yes numeric_multiblock=pending source=%s\n",
                o.prefill_NPU_tokens, o.prefill_NPU_tokens/2048, o.pedidos.c_str());
            std::fflush(stderr);
        }
        const auto t_inicio=std::chrono::steady_clock::now();
        HIPW(hipSetDevice(0));
        hipDeviceProp_t prop{};HIPW(hipGetDeviceProperties(&prop,0));
        int coop=0,khz=0;
        HIPW(hipDeviceGetAttribute(&coop,hipDeviceAttributeCooperativeLaunch,0));
        HIPW(hipDeviceGetAttribute(&khz,hipDeviceAttributeWallClockRate,0));
        if(khz<=0) throw std::runtime_error("wallclock without a frequency");
        size_t livre0=0,total=0;HIPW(hipMemGetInfo(&livre0,&total));
        std::printf("device=%s arch=%s multiProcessorCount=%d warpSize=%d cooperative=%d wallclock_khz=%d "
                    "memory_free=%.2fGiB total=%.2fGiB\n",prop.name,prop.gcnArchName,prop.multiProcessorCount,prop.warpSize,
                    coop,khz,livre0/1073741824.0,total/1073741824.0);
        h.s=mk_criar();
        if(!h.s) throw std::runtime_error(std::string("mk_criar: ")+(mk_erro(nullptr) ? mk_erro(nullptr) : "?"));
        if(o.serve_lote || !o.prefill_NPU.empty() || o.perfil_prefill!="desligado")
            h.dono=std::shared_ptr<void>(h.s,[](void* sessao) { destruir_sessao_verificada(sessao); });

        // 1. Plano (cabeçalhos dos shards + config) e alocação dos bancos (peso e estado; a PLE n-gram e a torre visual
        //    ficam fora: F1/F8).
        const auto p0=std::chrono::steady_clock::now();
        const json::Valor cfg=ler_config(o.config);
        Plano plano=montar_plano(o.cabecalhos,cfg,o.contexto,o.lote,o.m,o.gdn_mxfp4);
        std::printf("plan bancos=%zu tensors_gpu=%zu tensors_outside=%llu ple_outside_gpu=%.2fGB time=%.0fms\n",plano.bancos.size(),
                    plano.tensores.size(),(unsigned long long)plano.fora_tensores,plano.fora_bytes/1e9,
                    std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-p0).count());
        const uint64_t fora=plano.fora_bytes;
        std::vector<uint32_t> do_plano;  // h.bancos[i] = plano.bancos[do_plano[i]]
        for(uint32_t i=0;i<plano.bancos.size();++i) {
            const auto& b=plano.bancos[i];
            if(b.classe!="peso") continue;  // o estado do serve é o do manifesto (bancos próprios do programa)
            h.bancos.push_back(b);do_plano.push_back(i);
        }
        if(residentes.quantidade_bancos) {
        // 1'–2'. MOTOR-RESIDENTE: os bancos de peso já estão alocados, zerados e carregados pelo residente (mesmo plano e
        //        mesmo carregador, do mesmo commit), sem conferência de bytes de nenhum dos lados; a sessão só os
        //        registra como faixas externas, com o limite físico de tamanho de adotar_bancos_residentes.
        (void)t_inicio;(void)fora;
        adotar_bancos_residentes(h,plano,do_plano,residentes,o.mxfp4_delta_e8m0);
        marcar_memoria_troca("motor_apos_adocao");
        } else {
        // 1–2 sem bancos entregues (lançador de processo novo, braço (c) da rodada discriminante, PLANO §6.4):
        //        o motor aloca, zera e carrega os pesos ele mesmo. Com mxfp4_delta_e8m0=sim, os 3*CAMADAS bancos MoE
        //        E8M0 sobem em hipMalloc temporário, são comprimidos para mk_alocar compacto e liberados antes do serve.
        struct GuardiaoTempBruto {
            std::vector<void*> ptrs;
            ~GuardiaoTempBruto() {
                for(void* p:ptrs) if(p) (void)hipFree(p);
            }
        } temp_moe_brutos;
        temp_moe_brutos.ptrs.assign(h.bancos.size(),nullptr);
        auto eh_moe_e8m0_alvo=[](const Banco& b) noexcept {
            return b.classe=="peso" && b.dtype=="E8M0" && b.camada>=0 && b.camada<int(dimensoes_modelo::CAMADAS);
        };
        std::map<std::string,std::pair<uint64_t,uint64_t>> por_dtype;
        const auto a0=std::chrono::steady_clock::now();
        uint64_t total_bytes=0;
        for(size_t bi=0;bi<h.bancos.size();++bi) {
            auto& b=h.bancos[bi];
            if(o.mxfp4_delta_e8m0 && eh_moe_e8m0_alvo(b)) {
                void* p_tmp=nullptr;
                HIPW(hipMalloc(&p_tmp,size_t(b.bytes)));
                temp_moe_brutos.ptrs[bi]=p_tmp;
                b.endereco=reinterpret_cast<uint64_t>(p_tmp);
            } else {
                b.endereco=mk_alocar(h.s,b.bytes);
                if(!b.endereco) throw std::runtime_error("mk_alocar("+b.nome+", "+std::to_string(b.bytes)+" B): "+mk_erro(h.s));
            }
            total_bytes+=b.bytes;
            auto& x=por_dtype[b.classe+"/"+b.dtype];++x.first;x.second+=b.bytes;
        }
        const auto a1=std::chrono::steady_clock::now();
        for(auto& b:h.bancos) HIPW(hipMemset(reinterpret_cast<void*>(b.endereco),0,b.bytes));
        HIPW(hipDeviceSynchronize());
        const auto a2=std::chrono::steady_clock::now();
        size_t livre1=0;HIPW(hipMemGetInfo(&livre1,&total));
        std::printf("bancos alocados=%zu bytes=%llu (%.2f GiB) alocacao=%.0fms zerar=%.0fms (%.0f GB/s) memoria_livre_depois=%.2fGiB "
                    "ple_fora_da_gpu=%.2fGB\n",h.bancos.size(),(unsigned long long)total_bytes,total_bytes/1073741824.0,
                    std::chrono::duration<double,std::milli>(a1-a0).count(),std::chrono::duration<double,std::milli>(a2-a1).count(),
                    total_bytes/std::chrono::duration<double>(a2-a1).count()/1e9,livre1/1073741824.0,fora/1e9);
        {   // Item 4.1 do mapa: tipo do ponteiro do hipMalloc no WDDM (o empréstimo do ATOM exige hipMemoryTypeDevice).
            hipPointerAttribute_t at{};
            HIPW(hipPointerGetAttributes(&at,reinterpret_cast<const void*>(h.bancos[0].endereco)));
            std::printf("pointer_bank type=%d (device=%d) device=%d managed=%d\n",int(at.type),int(hipMemoryTypeDevice),
                        at.device,int(at.isManaged));
        }
        for(auto& [k,v]:por_dtype) std::printf("bancos %s n=%llu bytes=%llu (%.3f GB)\n",k.c_str(),(unsigned long long)v.first,
                                                 (unsigned long long)v.second,v.second/1e9);

        // 2. Carga do cru (shard a shard, tensor a tensor).
        for(size_t i=0;i<do_plano.size();++i) plano.bancos[do_plano[i]].endereco=h.bancos[i].endereco;
        const auto r=carregar_pesos(plano,o.pesos);
        std::printf("carga shards=%llu tensores=%llu (int8=%llu mxfp4=%llu bruto=%llu) ausentes=%llu sem_banco=%llu lidos=%.3fGB "
                    "gpu=%.3fGB tempo=%.1fs (%.2f GB/s read)\n",(unsigned long long)r.shards,(unsigned long long)r.tensores,
                    (unsigned long long)r.int8,(unsigned long long)r.mxfp4,(unsigned long long)r.bruto,
                    (unsigned long long)r.tensores_ausentes,(unsigned long long)r.tensores_sem_banco,r.bytes_lidos/1e9,
                    r.bytes_gpu/1e9,r.segundos,r.segundos>0 ? r.bytes_lidos/1e9/r.segundos : 0.0);
        // O serve só liga programa sobre os pesos todos lidos: shard que falta é erro.
        if(r.tensores_ausentes) throw std::runtime_error("load: "+std::to_string(r.tensores_ausentes)+
                                                         " tensors in missing or truncated shards in "+o.pesos);
        if(o.mxfp4_delta_e8m0) {
            for(size_t bi=0;bi<h.bancos.size();++bi) {
                if(!temp_moe_brutos.ptrs[bi]) continue;
                auto& b=h.bancos[bi];
                auto comp=mxfp4_delta_e8m0::comprimir_um_banco_moe_delta_e8m0_hip<
                    host_win::BancoDeltaE8M0SessaoHIP::NUM_SB_MOE_ESPERADO>(
                    reinterpret_cast<const uint8_t*>(b.endereco),uint32_t(b.bytes),b.nome);
                const uint64_t end_sessao=mk_alocar(h.s,comp.bytes_alinhados256);
                if(!end_sessao) {
                    (void)hipFree(comp.ptr_dev);
                    throw std::runtime_error("mk_alocar Delta-E8M0("+b.nome+"): "+mk_erro(h.s));
                }
                const hipError_t ec=hipMemcpy(reinterpret_cast<void*>(end_sessao),comp.ptr_dev,comp.bytes_alinhados256,
                                              hipMemcpyDeviceToDevice);
                (void)hipFree(comp.ptr_dev);
                HIPW(ec);
                HIPW(hipFree(temp_moe_brutos.ptrs[bi]));
                temp_moe_brutos.ptrs[bi]=nullptr;
                total_bytes-=b.bytes;
                total_bytes+=comp.bytes_alinhados256;
                b.endereco=end_sessao;
                b.bytes_delta_e8m0=comp.bytes_comp;
                plano.bancos[do_plano[bi]].endereco=end_sessao;
                plano.bancos[do_plano[bi]].bytes_delta_e8m0=comp.bytes_comp;
            }
        }
        size_t livre2=0;HIPW(hipMemGetInfo(&livre2,&total));
        std::printf("RESULTADO load bancos_peso=%zu bancos_bytes=%llu (%.3f GB) memoria_livre_depois_da_carga=%.2fGiB "
                    "of %.2fGiB %s tempo_total=%.1fs\n",h.bancos.size(),(unsigned long long)total_bytes,total_bytes/1e9,
                    livre2/1073741824.0,total/1073741824.0,memoria_host().c_str(),
                    std::chrono::duration<double>(std::chrono::steady_clock::now()-t_inicio).count());
        std::fflush(stdout);
        marcar_memoria_troca("motor_apos_carga_propria");
        }
        const int rc=servir(h,o,plano,cfg,protocolo);
        marcar_memoria_troca("motor_apos_servir");
        concluir_E3_HOST(h);
        marcar_memoria_troca("motor_apos_E3");
        if(h.dono) { h.s=nullptr; h.dono.reset(); }
        else { destruir_sessao_verificada(h.s);h.s=nullptr; }
        std::printf("MEMORIA_TROCA sessao_destruida codigo=%d erro=\"%s\"\n",codigo_destruicao_sessao,
                    erro_destruicao_sessao.c_str());
        marcar_memoria_troca("motor_apos_sessao");
        std::printf("FIM ok falhas=0\n");
        return rc;
    } catch(const std::exception& e) {
        std::printf("RESULTADO host failed with exception: %s\n",e.what());
        std::fflush(stdout);
        if(h.perfilPrefill) h.perfilPrefill->reter_se_pendente();
        const auto fechado=encerrar_E3_com_prazo(h.donoE3,"catch_main",std::current_exception(),&std::_Exit);
        g_e3_fechado_limpo=static_cast<bool>(fechado) && !fechado->impedimento && !fechado->houve_impedimento &&
            fechado->capacidades_retidas==0 && fechado->fatais==0;
        return 2;
    } catch(...) {
        std::printf("RESULTADO host failed excecao_nao_padrao=sim\n");
        std::fflush(stdout);
        if(h.perfilPrefill) h.perfilPrefill->reter_se_pendente();
        const auto fechado=encerrar_E3_com_prazo(h.donoE3,"catch_main",std::current_exception(),&std::_Exit);
        g_e3_fechado_limpo=static_cast<bool>(fechado) && !fechado->impedimento && !fechado->houve_impedimento &&
            fechado->capacidades_retidas==0 && fechado->fatais==0;
        return 2;
    }
}


/**
 * Ponto de entrada do motor trocável: confere que a interface veio com argumentos e os descritores padrão, roda o
 * host inteiro (executar_motor) sobre os bancos do residente e fecha os fluxos e descritores da CRT da DLL antes do FreeLibrary.
 *
 * @param residentes interface da troca (bancos, argv e os três HANDLE)
 * @return int código do executar_motor (0 ok, 1 falhou, 2 erro); 2 também para interface nula, sem argumentos ou
 *   com descritores inválidos
 * @throws nada: o executar_motor captura tudo; a recusa aqui só escreve no stderr da troca
 * @llmdoc A DLL tem CRT estática própria (libcmt), iniciada no LoadLibrary a partir de GetStdHandle: o residente põe os
 *   HANDLE da troca com SetStdHandle antes de carregar. Aqui confere que os descritores 0, 1 e 2 são exatamente esses
 *   HANDLE (descritores_da_troca; senão o protocolo iria a outro lugar) e, em todo caminho de saída, descarrega os
 *   fluxos e fecha os descritores da CRT da DLL (fechar_CRT_da_troca: as cópias que o residente lhe deu são do
 *   motor); o residente fecha os originais depois do FreeLibrary. Depois do executar_motor sincroniza o dispositivo e
 *   descarrega o módulo hiprtc da gravação do passo do Engram (descarregar_gravar_passo); falha nisso vira rc 2.
 */
extern "C" MK395_EXPORTAR int mk395_motor_executar(const InterfaceMotor* residentes) {
    if(!residentes || residentes->argc<2 || !residentes->argv) {
        std::fprintf(stderr,"RESULTADO engine rejected interface: null or without arguments argc=%d\n",
                     residentes ? residentes->argc : -1);
        fechar_CRT_da_troca();
        return 2;
    }
    std::string relato;
    if(!descritores_da_troca(*residentes,relato)) {
        std::fprintf(stderr,"RESULTADO engine rejected descriptors: %s\n",relato.c_str());
        fechar_CRT_da_troca();
        return 2;
    }
    codigo_destruicao_sessao=0;
    erro_destruicao_sessao.clear();
    g_e3_fechado_limpo=true;
    int rc=executar_motor(residentes->argc,residentes->argv,*residentes);
    marcar_memoria_troca("motor_apos_host");  // Host e todos os locais do motor já destruídos
    // O módulo hiprtc do Engram (gravação do passo) é um static da DLL que só guarda o handle: sem o hipModuleUnload
    // cada troca deixaria um módulo carregado no runtime HIP do residente.
    bool gpu_integra=true;
    try {
        const hipError_t p=hipPeekAtLastError();
        if(p!=hipSuccess) throw std::runtime_error(std::string("HIP error pending after host teardown: ")+hipGetErrorString(p));
        const hipError_t s=hipDeviceSynchronize();
        if(s!=hipSuccess) throw std::runtime_error(std::string("hipDeviceSynchronize before unloading: ")+hipGetErrorString(s));
        const bool havia=megakernel::engram::descarregar_gravar_passo();
        std::printf("MEMORIA_TROCA modulo_engram_descarregado=%d\n",havia ? 1 : 0);
    } catch(const std::exception& e) {
        std::fprintf(stderr,"RESULTADO engine failed to unload modules: %s\n",e.what());
        gpu_integra=false;
        rc=2;
    }
    // Só classifica como erro puramente de host (sem contaminar residente) quando GPU, sessão e E3 fecharam limpos.
    if(rc!=0 && gpu_integra && codigo_destruicao_sessao==0 && g_e3_fechado_limpo) rc=CODIGO_ERRO_HOST_LIMPO;
    marcar_memoria_troca("motor_apos_modulos");
    fechar_CRT_da_troca();
    return rc;
}
#endif
