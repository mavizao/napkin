// PORTE-395 F6: host Windows do megakernel no gfx1151 (Radeon 8060S, Ryzen AI MAX+ 395), compilado como a DLL do motor
// trocável (mk395_motor_hip.hip).
// Responsabilidades:
//   1. sessão HIP da receita Linux sem mudança de ABI: o sessao_runtime.cpp do native/gfx1151 entra inteiro nesta
//      unidade (mk_criar carrega o persistente.hsaco por hipModuleLoadDataEx, sonda a residência com o próprio kernel,
//      mk_alocar/mk_escrever/mk_ler, mk_capturar + mk_captura_cadeia + mk_replay, latch DEF-A3);
//   2. plano dos bancos pelos cabeçalhos dos 131 shards crus e pelo config.json (leiaute_pesos.h: leiautes fundidos
//      dos contratos da INTEG, experts MXFP4 no ladrilho da F3-MoE, não-expert INT8 por canal, router e
//      shared_expert_gate BF16, vetores do contrato F32) e do estado do decode (KV da QSA, estado e conv da GDN, conv
//      da PLE, residual HC, P4 com 320 faixas), alocação e zeramento;
//   3. carga do checkpoint cru (C:\mk395\pesos, NTFS) shard a shard e tensor a tensor, com o INT8 por canal e a
//      reordenação MXFP4 feitos na subida para a GPU (shard que falta é erro);
//   4. modo=serve: processo filho do runtime/serve_395.py (laço de modo_serve.h sobre o ExecutorHIP: escritas do
//      passo pela sessão, Engram síncrono de engram/engram_sincrono.h, captura única do programa no 1º passo com o
//      programa estático de produção anexado e mk_replay por passo, leitura do argmax);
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
// Uso (argv do InterfaceMotor): mk395_host <persistente.hsaco> pesos=<dir> [cabecalhos=<dir>] [config=<config.json>] [carregar=1]
//                 [grid=0|1] [bancos=completo] [contexto=32768] [lote=1] [m=4]
//                 [modo=serve programa=<mkg1> manifesto=<tsv> [contexto=32768] [cap=<CAP>] [quente_linhas=<S>]
//                  [prefill16=<mkg1> manifesto16=<tsv>] [prefill32=<mkg1> manifesto32=<tsv>]
//                  [prefill64=<mkg1> manifesto64=<tsv>] [pedidos=<arquivo de protocolo>]
//                  [prefill_grande=<maximo1..32768> prefill_CPU=30 prefill_CPU_modo=serial|antecipado prefill_blocos=80]
//                  [prefill_misturador_final=ultimo_ladrilho] // compatibilidade de manifesto (sempre ativo no motor definitivo)
//                  [prefill_fusoes=todos_blocos] // compatibilidade de manifesto (recortes de fusão sempre ativos para M >= 16)
//                  [despejo_residuo_prefill=<dir>] // diagnóstico: resíduo final F32 [linhas][10240] de cada chamada do prefill grande
//                  [prefill_M8B=sim] // só com texto: prefixo do prefill grande acima de 2048 numa linha `bloco`, executor M8B
//                  [prefill_pedaco_M8B=<4096..32768, múltiplo de 2048>] // com prefill_M8B=sim: o prefixo vai em linhas `bloco` sucessivas de até esse tamanho, que continuam o mesmo KV
//                  [serve_lote=<1..8> [lote_programas=<dir>]] // LOTE-MUX v1; B4/262k exige plano-j4.tsv e os programas J4 que ele cita; 1 = uma vaga pelo lote (sem justaposto), a rota do modo -fast de uma vaga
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
//   series=1 (serve): depois do último passo, as séries passo a passo de cada executor (linhas SERIE: kernel
//   hipEvent, parede do replay, sobra e passo do host), para a janela quieta; não muda nenhum passo.
//   MTP (programa_mtp/draft/publicar): o protocolo ganha `mtp <âncora> <posição> <limite>` e o replay forçado do
//   contrato A16 `forcar <âncora> <posição> <p1> <p2> <p3> <n>` (modo_serve.h::LacoServeMTP); cada passo MTP imprime
//   no stderr a linha `mtp tempos` (modo=sincrono: parede e kernel hipEvent de cada draft, verify, publicação e
//   re-drafts; modo=lote, o padrão com cabeça draft inteira e formas de re-draft: parede e hipEvent de cada lote).
//   cap: o CAP da recorrência da GDN sai do programa (modo_serve.h::cap_do_programa, registros de k
//   [B][16][CAP][128]); cap=<CAP> diferente do programa é erro;
//   modo=serve: processo filho do orquestrador (runtime/serve_395.py): só os bancos de peso do plano, programa ligado,
//   Engram síncrono sobre a tabela de <pesos> e o protocolo de linha de modo_serve.h no stdin/stdout. O stdout do
//   processo vira o stderr (as linhas da sessão e do host) e o protocolo sai num descritor duplicado do stdout
//   original. prefillM=/manifestoM= (M = 16, 32, 64): formas do
//   prefill em blocos (linha `bloco <posição> <t0> ... <tM-1>` do protocolo), cada uma com sua captura estática e seu
//   programa estático anexado, sobre os mesmos pesos, estados e nível quente do decode M1; pedidos=<arquivo>: o mesmo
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
//   grid: política do grid operacional da sessão (1 = todos os sondados, padrão do 395: grid 80 pela sonda, guia
//   de-para v2 §5; 0 = sondados/2, a margem D-022 do MI300).
//   O serve anexa à captura o programa estático de produção (mk_captura_cadeia com o descritor de
//   programa_estatico::montar_descritor, a lista MKG1 em rodízio por nível no grid da captura); recusa é erro. O host
//   imprime "serve programa_estatico=sim ...".
//   modo_serve=<bits> (padrão 24588 = CADEIA|INV|PRODUCAO|VALIDA_MEMO): o MKG1 do serve tem
//   tarefas de classe VIVA (PLE_GATHER lê os ids que o PLE_HASH do mesmo passo grava, validacao_r77b.h), que o
//   prevalidar() inteiro do início do lançamento (8204, sem VALIDA_MEMO) recusa com DESCRITOR_INVALIDO; com o bit
//   16384 a parte DESCRITOR é validada uma vez por memo e a parte VIVA na CTA dona, depois dos pais (calibracao.h).
//   Com o bit 16 (MODO_CADEIA_PRE; 24604 = padrão + 16) as entradas do down do HC W8A16 com M 4 (verify M4 e redraft-m4) pré-carregam o
//   próprio peso durante a espera dos pais (PRE-HC-BAIXO, programa_do_serve); o host imprime no stderr
//   "pre_carga_hc_baixo entradas=<n> ..." por programa anexado.
//   DRAFT-PREFILL-BLOCO (draft_prefill_caminho=bloco): reserva a arena antes do Engram (ReservaDraftPrefillBlocoHIP) e
//   liga ExecutorDraftPrefillBlocoHIP (draft_prefill_bloco_hip.h) ao laço; o KV do draft dos sub-blocos do prompt sai
//   dos kernels de bloco do prefill sobre os pesos MTP do re-draft M1. Com serve_lote (servir_lote_justaposto.h), uma
//   reserva para as N vagas e um executor por vaga, ligado aos caches do draft M1 dela. Sem a opção, nada muda.
// Saída: linhas "chave=valor" e, por caminho, "RESULTADO <caminho> ok|falhou ..." (o chamador grava no registro.tsv).
// Compilação: pela receita versionada (scripts/receita_build_395.sh), na unidade mk395_motor_hip.hip.
// @package megakernel.host_win
// @llmdoc Host C++ padrão + HIP (sem POSIX no Windows), com pesos carregados por tensor e programa estático finito.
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
#include "../native/gfx1151/sessao_runtime.cpp"
#include "../native/gfx1151/engram/engram_sincrono.h"
#include "../native/gfx1151/grafo_abi.h"
#include "../native/gfx1151/calibracao.h"
#include "../native/gfx1151/programa_estatico_host.h"
#include "carregador_pesos.h"
#include "programa_mkg1.h"
#include "contrato_draft_sem_cabeca.h"
#include "modo_serve.h"
#include "lote_justaposto.h"
#include "radix_prefixo_hip.h"
#include "carimbo_parede_HOST.h"
#include "fronteira_prefill_E3.h"
#include "executor_prefill_grande_hip.h"
#include "torre_visao_hip.h"
#include "executor_verify_m16_hip.h"
#include "executor_draft_m16_hip.h"
#include "executor_verify_adaptativo_hip.h"
#include "executor_dflash2_hip.h"
#include "draft_prefill_bloco_hip.h"
#include "banco_delta_e8m0_hip.h"
#include "multimodal_hip.h"
#include "torre_visao_serve_hip.h"
#include "secao_pixels.h"
#include "../native/gfx1151/npu_e3_prefill/dono_HOST_prefill_e3.h"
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
              "leiaute_pesos.h: blocos de expert e camada do MTP diferentes do dimensoes_modelo.h");
static_assert(host_win::GDN_LINHAS == uint64_t(dimensoes_modelo::GDN_LINHAS_ENTRADA) &&
                  host_win::QSA_ENTRADA_LINHAS == uint64_t(dimensoes_modelo::ATENCAO_LINHAS_ENTRADA) &&
                  host_win::HC_RAMOS == uint64_t(dimensoes_modelo::HC_RAMOS) &&
                  host_win::HC_H == uint64_t(dimensoes_modelo::OCULTO) &&
                  host_win::HC_BAIXO == uint64_t(dimensoes_modelo::HC_POSTO),
              "leiaute_pesos.h: linhas da GDN, da atenção ou das HC diferentes do dimensoes_modelo.h");

#if !defined(_WIN32)
#error "MK395_MOTOR_DLL: o motor trocável só existe no Windows (LoadLibrary do residente_pesos)"
#endif
#if !defined(__HIP_DEVICE_COMPILE__)
#include "memoria_processo.h"  // só host: nada dos cabeçalhos do Windows/DXCore entra no objeto de código da GPU
#include "secao_pixels_win32.h"  // VISAO-PREFILL: fonte `pixels` da linha `imagem` (seção nomeada do Windows)
#endif
#if defined(__HIP_DEVICE_COMPILE__)
#define MK395_EXPORTAR  // passada de dispositivo: as funções do motor são de host e o dllexport não se aplica
#else
#define MK395_EXPORTAR __declspec(dllexport)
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
    if(rc) throw std::runtime_error(std::string(onde)+": "+(mk_erro(s) ? mk_erro(s) : "sem mensagem"));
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
    /// modo=serve: bits do programa estático (padrão 24588 = CADEIA|INV|PRODUCAO|VALIDA_MEMO)
    uint32_t modo_serve=MODO_PRODUCAO_MEMO;
    std::string hsaco, pesos, cabecalhos, config, modo="producao", bancos="completo", amostra, amostra_saida="amostra_int8.bin",
                programa, manifesto,
                programa_mtp, manifesto_mtp, programa_draft, manifesto_draft, programa_publicar, manifesto_publicar,
                redraft_diretorio, ///< formas estáticas prefixo M1..M8 com caches compartilhados do draft
                programa_draft_sem_cabeca, manifesto_draft_sem_cabeca,
                programa_draft3, manifesto_draft3, ///< draft-passo-m1x3: os três drafts do passo MTP num lançamento
                programa_draft3_redraft, ///< REDRAFT-FUNDIDO: diretório dos draft-passo-m1x3-r1..r3 (re-draft + drafts)
                draft_cabeca="inteira", draft_selecao,
                draft_selecao_manifesto, ///< opcional, só registro: vai às linhas `draft cabeca=…` e não é lido
                pedidos,    ///< modo=serve: arquivo opcional com o mesmo protocolo do stdin
                despejo,    ///< modo=serve: diretório do despejo de conferência (vazio = sem despejo)
                despejar;   ///< nomes do manifesto a despejar, separados por vírgula; '*' casa qualquer meio
    int32_t despejo_de=0, despejo_ate=-1;  ///< faixa de posições despejadas (ate < 0 = sem limite)
    /// despejo_residuo_prefill=<dir>: resíduo final F32 de cada chamada do prefill grande (prova de bits); vazio desliga
    std::string despejo_residuo_prefill;
    uint32_t execucoes=5, grid=1,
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
    /// serve_lote=<N>: serve MTP de produção para N sequências justapostas (0 = fora do lote; 1..8 = N vagas).
    uint32_t serve_lote=0;
    std::string lote_programas;
    /// lote_prefixo_reaproveitado=vaga: prefixo guardado por vaga + árvore Radix compartilhada.
    bool lote_prefixo_vaga=false;
    /// lote_radix_slots=<0..32>: slots pré-alocados na ArvorePrefixoRadixHIP (-1 = padrão 6).
    int32_t lote_radix_slots=-1;
    /// lote_kv_paginas=<0|>=256>: páginas físicas do pool compartilhado KV QSA (-1 = automático, 0 = legado por vaga).
    int32_t lote_kv_paginas=-1;
    /// kv_cache=<bf16|fp8>: formato de k_cache e v_cache da QSA (bf16 = padrão δ=0; fp8 = opt-in OCP FP8 E4M3FN).
    std::string kv_cache="bf16";
    bool kv_cache_explicito=false;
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
    std::map<uint32_t,std::string> programas_prefill, manifestos_prefill;  ///< formas opcionais 16/32/64 do prefill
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
        throw std::runtime_error("prefill_preparo_B aceita somente antecipado|antecipado_faixa_apos_X");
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
        throw std::runtime_error("prefill_NPU exige lista não vazia de operadores, sem item vazio");
    std::stringstream lista(o.prefill_NPU);
    for(std::string item;std::getline(lista,item,',');) {
        npu::OperadorPrefillE3 operador;
        if(item=="moe") operador=npu::OperadorPrefillE3::MOE;
        else if(item=="entrada") operador=npu::OperadorPrefillE3::DENSA_ENTRADA;
        else if(item=="saida") operador=npu::OperadorPrefillE3::DENSA_SAIDA;
        else throw std::runtime_error("prefill_NPU aceita moe,entrada,saida: "+item);
        if(politica.cedidos[size_t(operador)]) throw std::runtime_error("operador prefill_NPU repetido: "+item);
        politica.cedidos[size_t(operador)]=true;
    }
    auto parsear_camadas_lista=[&](const std::string& texto,const char* nome,
                                   std::array<bool,dimensoes_modelo::CAMADAS>& destino) {
        if(texto.empty() || texto.back()==',')
            throw std::runtime_error(std::string(nome)+" exige lista não vazia, sem item vazio");
        std::stringstream camadas(texto);
        for(std::string item;std::getline(camadas,item,',');) {
            if(item.empty() || item.find_first_not_of("0123456789")!=std::string::npos)
                throw std::runtime_error(std::string(nome)+" inválida: "+item);
            size_t camada=0;
            for(char digito:item) {
                camada=camada*10+size_t(digito-'0');
                if(camada>=destino.size())
                    throw std::runtime_error(std::string(nome)+" fora de 0.."+std::to_string(destino.size()-1)+": "+item);
            }
            if(destino[camada]) throw std::runtime_error(std::string(nome)+" repetida: "+item);
            destino[camada]=true;
        }
    };
    const bool porOp=o.prefill_NPU_camadas_entrada_explicitas || o.prefill_NPU_camadas_saida_explicitas;
    if(porOp && o.prefill_NPU_camadas_explicitas)
        throw std::runtime_error("prefill_NPU_camadas não combina com prefill_NPU_camadas_entrada/saida");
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
        throw std::runtime_error("prefill frozen exige total exato2048/4096/8192/16384/32768");
    const uint32_t comandos=total/2048;
    if(o.pedidos.empty() || o.contexto!=32768 || o.quente_linhas!=100000000 ||
       o.draft_cabeca!="inteira" || vocabulario<=0)
        throw std::runtime_error("prefill frozen exige pedidos, contexto32768, S100000000 e cabeça inteira");
    std::ifstream entrada(o.pedidos);
    if(!entrada) throw std::runtime_error("protocolo frozen ilegível: "+o.pedidos);
    std::string linha;
    if(!std::getline(entrada,linha)) throw std::runtime_error("protocolo frozen sem prompt real");
    std::istringstream prompt(linha);
    std::string comando;
    int64_t posicao=-1;
    if(!(prompt>>comando>>posicao) || comando!="bloco" || posicao!=0)
        throw std::runtime_error("prefill frozen exige um bloco original na posição0");
    std::vector<int64_t> tokens;
    tokens.reserve(total);
    for(;;) {
        prompt>>std::ws;
        if(prompt.eof()) break;
        int64_t token=-1;
        if(!(prompt>>token) || token<0 || token>=vocabulario || token>INT32_MAX || tokens.size()>=total)
            throw std::runtime_error("prompt frozen fora do vocabulário ou do total declarado");
        tokens.push_back(token);
    }
    if(tokens.size()!=total || tokens.size()>o.contexto)
        throw std::runtime_error("prompt frozen não cobre o plano finito exato, sem cauda");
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
        if(terminou) throw std::runtime_error("protocolo frozen contém dados após o fim da única requisição");
        if(linha=="fim") { terminou=true;protocolo<<"fim\n";continue; }
        if(linha.rfind("passo ",0)!=0)
            throw std::runtime_error("prefill frozen admite somente prompt integral, passos M1 e fim");
        const auto pedido=ler_pedido(linha);
        if(pedido.posicao!=proxima || proxima>=o.contexto || pedido.token<0 ||
           pedido.token>=vocabulario || pedido.token>INT32_MAX)
            throw std::runtime_error("passo frozen fora da ordem, contexto ou vocabulário");
        protocolo<<"passo "<<pedido.token<<' '<<pedido.posicao<<'\n';
        ++proxima;
    }
    if(!entrada.eof() || entrada.bad() || !terminou)
        throw std::runtime_error("protocolo frozen incompleto ou sem fim explícito");
    if(o.prefill_total_tokens && proxima!=int64_t(total)+(total==32768 ? 0 : 15))
        throw std::runtime_error("prefill total exige15M1 originais, exceto32768 com somente prompt/fim");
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
    if(!arquivo) throw std::runtime_error("manifesto prefill_lote ilegível");
    std::ostringstream conteudo;conteudo<<arquivo.rdbuf();
    if(arquivo.bad()) throw std::runtime_error("falha de leitura do manifesto prefill_lote");
    const auto manifesto=json::analisar(conteudo.str());
    if(manifesto.chaves!=std::vector<std::string>{"versao","casos"} || manifesto["versao"].inteiro()!=1)
        throw std::runtime_error("prefill_lote exige manifesto versao1 com chaves versao,casos nessa ordem");
    const auto& casos=manifesto["casos"];
    if(casos.tipo!=json::Valor::Tipo::LISTA || casos.lista.empty() || casos.lista.size()>4)
        throw std::runtime_error("prefill_lote exige1..4 casos finitos");
    const int64_t vocabulario=ler_config(o.config)["vocab_size"].inteiro();
    std::vector<CasoPrefillLote> admitidos;
    std::set<std::string> identificadores;
    std::ostringstream protocolo;
    for(const auto& item:casos.lista) {
        if(item.chaves!=std::vector<std::string>{"identificador","tokens_prompt","pedidos","rota"} ||
           item["rota"].str()!="NPU_entrada_GDN_camada0")
            throw std::runtime_error("caso lote exige identificador,tokens_prompt,pedidos,rota NPU_entrada_GDN_camada0");
        const auto total=item["tokens_prompt"].inteiro();
        if(total!=4096 && total!=8192 && total!=16384 && total!=32768)
            throw std::runtime_error("lote exige casos4/8/16/32k; não reabre2k");
        CasoPrefillLote caso{item["identificador"].str(),item["pedidos"].str(),uint32_t(total)};
        if(caso.identificador.empty() || caso.identificador.find_first_not_of("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-_")!=std::string::npos ||
           !identificadores.insert(caso.identificador).second)
            throw std::runtime_error("identificador lote vazio, inválido ou repetido");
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
 * Lê as opções.
 *
 * @param argc número de argumentos
 * @param argv hsaco e chave=valor
 * @return Opcoes
 * @throws std::runtime_error: argumento ausente ou chave desconhecida
 * @llmdoc Valida capacidades e artefatos E3 antes de criar a sessão ou alocar memória. No texto, quente_linhas aceita
 *   de 1 a 100000000 (a igualdade com o S do programa MTP é conferida na carga) e prefill_estacionamento_bancos põe
 *   teto nos bancos do draft estacionado (MEMORIA262K: orçamento da GPU em 262144 tokens).
 */
Opcoes ler_opcoes(int argc,char** argv) {
    if(argc<3) throw std::runtime_error("uso: mk395_host <persistente.hsaco> pesos=<dir> [chave=valor ...]");
    Opcoes o;o.hsaco=argv[1];
    for(int i=2;i<argc;++i) {
        const std::string a=argv[i];const auto p=a.find('=');
        if(p==std::string::npos) throw std::runtime_error("opção sem '=': "+a);
        const std::string k=a.substr(0,p),v=a.substr(p+1);
        if(k=="pesos") o.pesos=v; else if(k=="cabecalhos") o.cabecalhos=v; else if(k=="config") o.config=v;
        else if(k=="amostra") o.amostra=v; else if(k=="amostra_saida") o.amostra_saida=v;
        else if(k=="contexto") o.contexto=uint32_t(std::stoul(v)); else if(k=="lote") o.lote=uint32_t(std::stoul(v));
        else if(k=="m") o.m=uint32_t(std::stoul(v)); else if(k=="carregar") o.carregar=uint32_t(std::stoul(v));
        else if(k=="modo") o.modo=v; else if(k=="bancos") o.bancos=v;
        else if(k=="execucoes") o.execucoes=uint32_t(std::stoul(v)); else if(k=="grid") o.grid=uint32_t(std::stoul(v));
        else if(k=="modo_producao") o.modo_producao=uint32_t(std::stoul(v));
        else if(k=="programa") o.programa=v; else if(k=="manifesto") o.manifesto=v;
        else if(k=="programa_mtp") o.programa_mtp=v; else if(k=="manifesto_mtp") o.manifesto_mtp=v;
        else if(k=="programa_draft") o.programa_draft=v; else if(k=="manifesto_draft") o.manifesto_draft=v;
        else if(k=="programa_draft3") o.programa_draft3=v; else if(k=="manifesto_draft3") o.manifesto_draft3=v;
        else if(k=="programa_draft3_redraft") o.programa_draft3_redraft=v;
        else if(k=="programa_publicar") o.programa_publicar=v; else if(k=="manifesto_publicar") o.manifesto_publicar=v;
        else if(k=="prefill16" || k=="prefill32" || k=="prefill64") o.programas_prefill[uint32_t(std::stoul(k.substr(7)))]=v;
        else if(k=="manifesto16" || k=="manifesto32" || k=="manifesto64") o.manifestos_prefill[uint32_t(std::stoul(k.substr(9)))]=v;
        else if(k=="redraft_diretorio") o.redraft_diretorio=v;
        else if(k=="programa_draft_sem_cabeca") o.programa_draft_sem_cabeca=v;
        else if(k=="manifesto_draft_sem_cabeca") o.manifesto_draft_sem_cabeca=v;
        else if(k=="draft_cabeca") o.draft_cabeca=v;
        else if(k=="draft_selecao") o.draft_selecao=v;
        else if(k=="draft_selecao_manifesto") o.draft_selecao_manifesto=v;
        else if(k=="draft_selecao_texto") {
            if(v!="sim") throw std::runtime_error("draft_selecao_texto só aceita sim");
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
            if(o.prefill_NPU_camadas_explicitas) throw std::runtime_error("opção prefill_NPU_camadas repetida");
            o.prefill_NPU_camadas_explicitas=true;o.prefill_NPU_camadas=v;
        }
        else if(k=="prefill_NPU_camadas_entrada") {
            if(o.prefill_NPU_camadas_entrada_explicitas)
                throw std::runtime_error("opção prefill_NPU_camadas_entrada repetida");
            o.prefill_NPU_camadas_entrada_explicitas=true;o.prefill_NPU_camadas_entrada=v;
        }
        else if(k=="prefill_NPU_camadas_saida") {
            if(o.prefill_NPU_camadas_saida_explicitas)
                throw std::runtime_error("opção prefill_NPU_camadas_saida repetida");
            o.prefill_NPU_camadas_saida_explicitas=true;o.prefill_NPU_camadas_saida=v;
        }
        else if(k=="prefill_NPU_diretorio") o.prefill_NPU_diretorio=v;
        else if(k=="prefill_NPU_fontes") o.prefill_NPU_fontes=v;
        else if(k=="prefill_NPU_B_unico" || k=="prefill_NPU_worker" || k=="prefill_NPU_engram_paralelo" ||
                k=="prefill_NPU_espera_lote_assincrona" || k=="prefill_NPU_politica_lote" ||
                k=="prefill_NPU_diagnostico") {
            for(const auto& itemF4:o.prefill_NPU_opcoes_F4)
                if(itemF4.first==k) throw std::runtime_error("opção repetida: "+k);
            o.prefill_NPU_opcoes_F4.emplace_back(k,v);
        }
        else if(k=="prefill_lote") {
            if(!o.prefill_lote.empty() || v.empty()) throw std::runtime_error("prefill_lote exige manifesto não vazio, uma vez");
            o.prefill_lote=v;
        }
        else if(k=="prefill_total_tokens") {
            if(o.prefill_total_explicito || (v!="0" && v!="2048" && v!="4096" && v!="8192" && v!="16384" && v!="32768"))
                throw std::runtime_error("prefill_total_tokens exige0/2048/4096/8192/16384/32768, uma vez");
            o.prefill_total_explicito=true;o.prefill_total_tokens=uint32_t(std::stoul(v));
        }
        else if(k=="prefill_prompt_tokens") {
            if(!o.prefill_prompt_tokens.empty() || v.empty() || v.back()==',' ||
               v.find_first_not_of("0123456789,")!=std::string::npos)
                throw std::runtime_error("prefill_prompt_tokens exige lista de1 a4 inteiros1..262143, uma vez");
            std::stringstream lista(v);
            for(std::string item;std::getline(lista,item,',');) {
                if(item.empty() || item.size()>6 || o.prefill_prompt_tokens.size()>=4)
                    throw std::runtime_error("prefill_prompt_tokens exige lista de1 a4 inteiros1..262143, uma vez");
                const auto total=std::stoull(item);
                // o teto do contexto escolhido (32768 ou 262144) é conferido depois de ler todas as opções
                if(!total || total>=prefill_recorrencias::CONTEXTO_MAXIMO_BLOCOS)
                    throw std::runtime_error("prompt textual fora de1..262143");
                o.prefill_prompt_tokens.push_back(uint32_t(total));
            }
        }
        else if(k=="draft_prefill_formas") {
            if(!o.draft_prefill_formas.empty() || v.empty() || v.back()==',' ||
               v.find_first_not_of("0123456789,")!=std::string::npos)
                throw std::runtime_error("draft_prefill_formas exige lista de múltiplos de 8 de 16 a 64, uma vez");
            std::stringstream lista(v);
            for(std::string item;std::getline(lista,item,',');) {
                const auto forma=item.empty() || item.size()>2 ? 0u : uint32_t(std::stoul(item));
                if(forma<=8 || !forma_draft_prefill_valida(forma) ||
                   std::find(o.draft_prefill_formas.begin(),o.draft_prefill_formas.end(),forma)!=o.draft_prefill_formas.end())
                    throw std::runtime_error("draft_prefill_formas exige lista de múltiplos de 8 de 16 a 64, sem repetição");
                o.draft_prefill_formas.push_back(forma);
            }
        }
        else if(k=="draft_prefill_caminho") {
            if(v!="bloco") throw std::runtime_error("draft_prefill_caminho fixo em bloco");
        }
        else if(k=="prefill_sessao") {
            if(o.prefill_sessao_aberta || v!="aberta")
                throw std::runtime_error("prefill_sessao aceita somente aberta, uma vez");
            o.prefill_sessao_aberta=true;
        }
        else if(k=="prefill_prefixo_reaproveitado") {
            if(!o.prefill_prefixo_reaproveitado.empty() || o.prefill_prefixo_sessao || v.empty())
                throw std::runtime_error("prefill_prefixo_reaproveitado exige lista de 1 a 4 bases múltiplas de 2048 ou sessao, uma vez");
            if(v=="sessao") o.prefill_prefixo_sessao=true;
            else {
                if(v.back()==',' || v.find_first_not_of("0123456789,")!=std::string::npos)
                    throw std::runtime_error("prefill_prefixo_reaproveitado exige lista de 1 a 4 bases múltiplas de 2048 ou sessao, uma vez");
                std::stringstream lista(v);
                for(std::string item;std::getline(lista,item,',');) {
                    if(item.empty() || item.size()>5 || o.prefill_prefixo_reaproveitado.size()>=4)
                        throw std::runtime_error("prefill_prefixo_reaproveitado exige lista de 1 a 4 bases múltiplas de 2048 ou sessao, uma vez");
                    const auto base=std::stoull(item);
                    if(base>=32768 || base%2048) throw std::runtime_error("base do prefixo reaproveitado fora de múltiplo de 2048 abaixo de 32768");
                    o.prefill_prefixo_reaproveitado.push_back(uint32_t(base));
                }
            }
        }
        else if(k=="prefill_continuacao") {
            if(o.prefill_continuacao_GPU || v!="GPU")
                throw std::runtime_error("prefill_continuacao aceita somente GPU, uma vez");
            o.prefill_continuacao_GPU=true;
        }
        else if(k=="prefill_pedaco_M8B") {
            const bool numerico=!v.empty() && v.size()<=5 && std::all_of(v.begin(),v.end(),[](char c){ return c>='0' && c<='9'; });
            const uint32_t pedaco=numerico ? uint32_t(std::stoul(v)) : 0u;
            if(o.prefill_pedaco_M8B || pedaco<4096 || pedaco>32768 || pedaco%2048)
                throw std::runtime_error("prefill_pedaco_M8B aceita somente um múltiplo de 2048 de 4096 a 32768, uma vez");
            o.prefill_pedaco_M8B=pedaco;
        }
        else if(k=="serve_lote") {
            if(o.serve_lote || v.size()!=1 || v[0]<'1' || v[0]>'8') throw std::runtime_error("serve_lote aceita somente 1..8, uma vez");
            o.serve_lote=uint32_t(v[0]-'0');
        }
        else if(k=="lote_programas") {
            if(!o.lote_programas.empty() || v.empty()) throw std::runtime_error("lote_programas exige diretório não vazio, uma vez");
            o.lote_programas=v;
        }
        else if(k=="engram_quente_stagings") {
            const bool num=!v.empty() && v.size()<=2 && std::all_of(v.begin(),v.end(),[](char c){ return c>='0' && c<='9'; });
            const uint32_t kst=num ? uint32_t(std::stoul(v)) : 0u;
            if(kst<1 || kst>16) throw std::runtime_error("engram_quente_stagings exige inteiro em [1, 16]");
            o.engram_quente_stagings=kst;
        }
        else if(k=="lote_verify_m16_wmma") {
            if(v=="sim" || v=="nao" || v=="j3j4") o.lote_verify_m16_wmma=v;
            else throw std::runtime_error("lote_verify_m16_wmma aceita somente sim, j3j4 ou nao");
        }
        else if(k=="lote_lookup_min_ngram") {
            o.lote_lookup_min_ngram=int32_t(std::stoi(v));
            if(o.lote_lookup_min_ngram<3 || o.lote_lookup_min_ngram>8)
                throw std::runtime_error("lote_lookup_min_ngram deve estar entre 3 e 8");
        }
        else if(k=="lote_adaptativo_streak") {
            o.lote_adaptativo_streak=int32_t(std::stoi(v));
            if(o.lote_adaptativo_streak<0 || o.lote_adaptativo_streak>10)
                throw std::runtime_error("lote_adaptativo_streak deve estar entre 0 e 10");
        }
        else if(k=="dflash2_pesos") {
            o.dflash2_pesos=v;
        }
        else if(k=="dflash2_al_min") {
            o.dflash2_al_min=std::stof(v);
            if(!(o.dflash2_al_min>=1.0f && o.dflash2_al_min<=8.0f))
                throw std::runtime_error("dflash2_al_min deve estar entre 1.0 e 8.0");
        }
        else if(k=="gdn_mxfp4") {
            o.gdn_mxfp4=interpretar_gdn_mxfp4(v);
        }
        else if(k=="mxfp4_delta_e8m0") {
            if(o.mxfp4_delta_e8m0_explicito)
                throw std::runtime_error("mxfp4_delta_e8m0 especificado mais de uma vez");
            o.mxfp4_delta_e8m0=mxfp4_delta_e8m0::interpretar_delta_e8m0_texto(v.c_str(),"mxfp4_delta_e8m0");
            o.mxfp4_delta_e8m0_explicito=true;
        }
        else if(k=="lote_prefixo_reaproveitado") {
            if(o.lote_prefixo_vaga || v!="vaga") throw std::runtime_error("lote_prefixo_reaproveitado aceita somente vaga, uma vez");
            o.lote_prefixo_vaga=true;
        }
        else if(k=="lote_radix_slots") {
            const bool numerico=!v.empty() && v.size()<=2 && std::all_of(v.begin(),v.end(),[](char c){ return c>='0' && c<='9'; });
            const int32_t slots=numerico ? int32_t(std::stol(v)) : -1;
            if(o.lote_radix_slots>=0 || slots<0 || slots>32)
                throw std::runtime_error("lote_radix_slots aceita somente um inteiro de 0 a 32, uma vez");
            o.lote_radix_slots=slots;
        }
        else if(k=="lote_kv_paginas") {
            const bool numerico=!v.empty() && v.size()<=7 && std::all_of(v.begin(),v.end(),[](char c){ return c>='0' && c<='9'; });
            const int32_t paginas=numerico ? int32_t(std::stol(v)) : -1;
            if(o.lote_kv_paginas>=0 || paginas<0 || (paginas>0 && paginas<256) || paginas>262144)
                throw std::runtime_error("lote_kv_paginas aceita somente 0 (legado) ou um inteiro de 256 a 262144, uma vez");
            o.lote_kv_paginas=paginas;
        }
        else if(k=="kv_cache") {
            if(o.kv_cache_explicito || (v!="bf16" && v!="fp8"))
                throw std::runtime_error("kv_cache aceita somente bf16 ou fp8, uma vez");
            o.kv_cache=v;
            o.kv_cache_explicito=true;
        }
        else if(k=="lote_estacionamento_sozinha") {
            const bool numerico=!v.empty() && v.size()<=4 && std::all_of(v.begin(),v.end(),[](char c){ return c>='0' && c<='9'; });
            const uint32_t bancos=numerico ? uint32_t(std::stoul(v)) : 0u;
            if(o.lote_estacionamento_sozinha || bancos<1 || bancos>4096)
                throw std::runtime_error("lote_estacionamento_sozinha aceita somente um inteiro de 1 a 4096, uma vez");
            o.lote_estacionamento_sozinha=bancos;
        }
        else if(k=="imagem_linhas_max") {
            const bool numerico=!v.empty() && v.size()<=6 && std::all_of(v.begin(),v.end(),[](char c){ return c>='0' && c<='9'; });
            const uint32_t linhas=numerico ? uint32_t(std::stoul(v)) : 0u;
            if(o.imagem_linhas_max || linhas<1 || linhas>262144)
                throw std::runtime_error("imagem_linhas_max aceita somente um inteiro de 1 a 262144, uma vez");
            o.imagem_linhas_max=linhas;
        }
        else if(k=="torre_visao") {
            if(!o.torre_visao.empty() || v.empty())
                throw std::runtime_error("torre_visao aceita somente um caminho de shard não vazio, uma vez");
            o.torre_visao=v;
        }
        else if(k=="despejo_residuo_prefill") {
            if(!o.despejo_residuo_prefill.empty() || v.empty())
                throw std::runtime_error("despejo_residuo_prefill exige diretório não vazio, uma vez");
            o.despejo_residuo_prefill=v;
        }
        else if(k=="prefill_estacionamento_bancos") {
            const bool numerico=!v.empty() && v.size()<=4 && std::all_of(v.begin(),v.end(),[](char c){ return c>='0' && c<='9'; });
            const uint32_t bancos=numerico ? uint32_t(std::stoul(v)) : UINT32_MAX;
            if(o.prefill_estacionamento_bancos!=UINT32_MAX || bancos>4096)
                throw std::runtime_error("prefill_estacionamento_bancos aceita somente um inteiro de 0 a 4096, uma vez");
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
                throw std::runtime_error("prefill_NPU_tokens exige total exato2048/4096/8192/16384/32768, uma vez");
            o.prefill_NPU_tokens=uint32_t(std::stoul(v));
        }
        else if(k=="perfil_prefill") o.perfil_prefill=v;
        else if(k=="sonda_NPU_GPU") o.sonda_NPU_GPU=v;
        else if(k=="prefill_preparo_B") {
            if(!o.prefill_preparo_B.empty() || (v!="antecipado" && v!="antecipado_faixa_apos_X"))
                throw std::runtime_error("prefill_preparo_B aceita somente antecipado|antecipado_faixa_apos_X, uma vez");
            o.prefill_preparo_B=v;
        }
        else if(k=="diagnostico_prefill_MOE") o.diagnostico_prefill_MOE=v;
        else if(k=="perfil_395") { if(v!="desligado") throw std::runtime_error("perfil_395 foi removido na poda"); }
        else if(k=="prefill_blocos") o.prefill_blocos=uint32_t(std::stoul(v));
        else if(k=="quente_linhas") o.quente_linhas=std::stoull(v);
        else if(k=="despejo") o.despejo=v; else if(k=="despejar") o.despejar=v;
        else if(k=="despejo_posicoes") {
            const auto h=v.find('-');
            if(h==std::string::npos) throw std::runtime_error("despejo_posicoes=<de>-<ate>");
            o.despejo_de=int32_t(std::stol(v.substr(0,h)));o.despejo_ate=int32_t(std::stol(v.substr(h+1)));
        }
        else throw std::runtime_error("opção desconhecida: "+k);
    }
    if(o.prefill_sessao_aberta && !o.prefill_prompt_tokens.empty())
        throw std::runtime_error("prefill_sessao=aberta e prefill_prompt_tokens são excludentes");
    if(o.prefill_sessao_aberta && o.programa_mtp.empty())
        throw std::runtime_error("prefill_sessao=aberta exige decode MTP");
    // A sonda GPU do primeiro comando E3 só é coletada com o plano inteiro conhecido antes de HIP.
    if(o.prefill_sessao_aberta && o.sonda_NPU_GPU=="primeiro_comando")
        throw std::runtime_error("prefill_sessao=aberta recusa sonda_NPU_GPU=primeiro_comando");
    if(o.prefill_continuacao_GPU && (!texto_interativo(o) || o.programa_mtp.empty()))
        throw std::runtime_error("prefill_continuacao=GPU exige texto (prefill_prompt_tokens ou prefill_sessao) e decode MTP");
    if(texto_interativo(o)) {
        // O S do nível quente é o do programa MTP emitido (--engram-slots do emissor), conferido contra quente_linhas
        // na carga ("quente_linhas diferente do programa MTP"); aqui só o teto de 100000000 da produção de 32768. O
        // nível quente é um cache zerado a cada troca: o gather lê a mesma linha da tabela qualquer que seja o slot.
        const bool contextoTextoValido=(o.contexto==32768 || o.contexto==prefill_recorrencias::CONTEXTO_MAXIMO_BLOCOS);
        if(o.modo!="serve" || o.so_carga || o.lote!=1 || o.prefill_grande!=2048 ||
           !contextoTextoValido ||
           !o.quente_linhas || o.quente_linhas>100000000 || o.draft_cabeca!="inteira" ||
           !o.pedidos.empty() || !o.prefill_lote.empty() || !o.programas_prefill.empty() || !o.manifestos_prefill.empty() ||
           o.prefill_total_explicito || o.prefill_NPU_tokens ||
           o.perfil_prefill!="desligado" || o.diagnostico_prefill_MOE!="desligado" ||
           !o.despejo.empty())
            throw std::runtime_error("texto exige serve B1 M2048, contexto32768 ou 262144/S de 1 a 100000000/cabeça inteira e stdin, sem diagnóstico congelado");
        // Na sessão aberta a lista é vazia: o total de cada requisição é conferido contra o contexto no cabeçalho.
        for(const uint32_t total:o.prefill_prompt_tokens)
            if(total>=o.contexto) throw std::runtime_error("prompt textual de "+std::to_string(total)+" tokens não cabe no contexto "+
                                                           std::to_string(o.contexto));
        // Na sessão aberta a NPU fica montada para a sessão inteira e o prompt menor que 2048 só não a usa (M < 2048
        // nunca vai à NPU); a recusa vale só para os tamanhos declarados no argv.
        if(!o.prefill_NPU.empty() && !o.prefill_prompt_tokens.empty() &&
           *std::min_element(o.prefill_prompt_tokens.begin(),o.prefill_prompt_tokens.end())<2048)
            throw std::runtime_error("prompt menor que2048 exige rota GPU declarada, sem montar NPU");
    }
    const bool temCamadasNPU=o.prefill_NPU_camadas_explicitas || o.prefill_NPU_camadas_entrada_explicitas ||
        o.prefill_NPU_camadas_saida_explicitas;
    const bool NPUDensaValida=!o.prefill_NPU.empty() && o.prefill_NPU.find("moe")==std::string::npos &&
        temCamadasNPU && !o.prefill_NPU_diretorio.empty();
    if(!o.prefill_lote.empty()) {
        if(o.modo!="serve" || o.so_carga || o.lote!=1 || o.prefill_grande!=2048 ||
           !NPUDensaValida ||
           o.prefill_NPU_tokens || o.prefill_total_explicito || !o.pedidos.empty() || !o.programa_mtp.empty() ||
           !o.programas_prefill.empty() || !o.manifestos_prefill.empty() ||
           o.perfil_prefill!="desligado" || o.diagnostico_prefill_MOE!="desligado" ||
           o.series)
            throw std::runtime_error("lote exige serve simples B1 NPU densa com camadas explícitas M2048 e manifesto exclusivo, sem perfil/MTP");
        if(!o.despejo.empty() && (o.despejar!="global.logits" || o.despejo_de!=0 || o.despejo_ate!=-1))
            throw std::runtime_error("despejo funcional do lote exige somente global.logits e posições derivadas de cada caso");
        if(!o.despejo.empty()) {
            if(std::filesystem::exists(o.despejo)) throw std::runtime_error("raiz do despejo funcional do lote já existe");
            const auto manifestoM1=ler_manifesto(o.manifesto);
            const auto logits=std::find_if(manifestoM1.begin(),manifestoM1.end(),[](const BufferManifesto& b) {
                return b.nome=="global.logits";
            });
            if(logits==manifestoM1.end() || logits->dtype!="f32" || logits->elementos!=dimensoes_modelo::VOCABULARIO)
                throw std::runtime_error("logits M1 do lote exigem F32[248320] no manifesto original");
        }
        if(o.config.empty()) o.config=(std::filesystem::path(o.pesos)/"config.json").string();
        preparar_lote_prefill(o);
    }
    if((!o.despejo.empty() || !o.despejar.empty()) && (o.modo!="serve" || o.despejo.empty() || o.despejar.empty()))
        throw std::runtime_error("despejo=<dir> e despejar=<nomes> vão juntos e são do modo=serve");
    if(o.prefill_grande && (o.modo!="serve" || o.so_carga || o.lote!=1 || o.prefill_grande>32768 ||
       o.prefill_grande>o.contexto || !o.prefill_blocos || o.prefill_blocos>4096))
        throw std::runtime_error("prefill_grande exige serve B1, capacidade1..32768 dentro do contexto e grade1..4096");
    if(o.prefill_estacionamento_bancos!=UINT32_MAX &&
       (!o.prefill_grande || o.programa_mtp.empty() || !texto_interativo(o)))
        throw std::runtime_error("prefill_estacionamento_bancos exige texto (prefill_prompt_tokens ou prefill_sessao) com prefill_grande no serve MTP");
    if(!o.despejo_residuo_prefill.empty() && !o.prefill_grande)
        throw std::runtime_error("despejo_residuo_prefill exige prefill_grande");
    // Rota M8B sempre ativa na produção de texto/lote (sem perfil, diagnóstico MoE ou prefill congelado).
    const bool m8bPermitido=(o.modo=="serve" && o.prefill_grande==2048 && (texto_interativo(o) || o.serve_lote) &&
        o.perfil_prefill=="desligado" && o.diagnostico_prefill_MOE=="desligado" &&
        o.prefill_lote.empty() && !o.prefill_total_tokens);
    if(o.prefill_pedaco_M8B && (!m8bPermitido || o.prefill_pedaco_M8B>o.contexto))
        throw std::runtime_error("prefill_pedaco_M8B exige serve texto/lote M2048 sem diagnóstico e pedaço dentro do contexto");
    if(m8bPermitido) {
        if(!o.prefill_NPU.empty() && politica_prefill_E3(o).cedidos[size_t(prefill_grande::npu::OperadorPrefillE3::MOE)])
            throw std::runtime_error("M8B recusa MoE cedido à NPU: o MoE de N linhas não tem artefato E3");
        if(o.prefill_sessao_aberta || o.serve_lote) o.prefill_M8B_maximo=o.prefill_pedaco_M8B;
        for(const uint32_t total:o.prefill_prompt_tokens) {
            const uint32_t prefixo=prefixo_grande_texto(total);
            if(prefixo>2048)
                o.prefill_M8B_maximo=std::max(o.prefill_M8B_maximo,
                    o.prefill_pedaco_M8B ? std::min(o.prefill_pedaco_M8B,prefixo) : prefixo);
        }
    }
    // KVPREFIXO: a base de cada requisição é 0 (recalcula desde o início e descarta o prefixo guardado) ou a guarda
    // vigente, deixada pela última requisição que avançou além da própria base. O plano NPU do lote cobre de base a G.
    if(!o.prefill_prefixo_reaproveitado.empty()) {
        const auto& bases=o.prefill_prefixo_reaproveitado;
        if(bases.size()!=o.prefill_prompt_tokens.size() || o.prefill_grande!=2048 || o.programa_mtp.empty() ||
           o.prefill_continuacao_GPU || bases.front())
            throw std::runtime_error("prefill_prefixo_reaproveitado exige uma base por prompt textual, serve MTP com prefill_grande=2048, sem prefill_continuacao e base 0 na primeira requisição");
        uint32_t vigente=0;
        for(size_t i=0;i<bases.size();++i) {
            const uint32_t base=bases[i],total=o.prefill_prompt_tokens[i],guarda=total/2048*2048;
            if((base && base!=vigente) || total<=base)
                throw std::runtime_error("requisição "+std::to_string(i)+" com base "+std::to_string(base)+
                    " fora do prefixo guardado ("+std::to_string(vigente)+") ou sem token depois dela");
            if(!o.prefill_NPU.empty() && bases.size()>1 && guarda-base<2048)
                throw std::runtime_error("lote E3 com prefixo reaproveitado exige ao menos um bloco de 2048 depois da base em cada requisição (requisição "+std::to_string(i)+")");
            if(guarda>base) vigente=guarda;
            else if(!base) vigente=0;
        }
    }
    // JUNCAO-KV-SESSAO: na sessão aberta a base vem do cabeçalho de cada requisição e é conferida contra o prefixo
    // guardado na hora (recusa limpa); aqui só a combinação de opções.
    if(o.prefill_prefixo_sessao &&
       (!o.prefill_sessao_aberta || o.prefill_grande!=2048 || o.programa_mtp.empty() || o.prefill_continuacao_GPU))
        throw std::runtime_error("prefill_prefixo_reaproveitado=sessao exige prefill_sessao=aberta, serve MTP com prefill_grande=2048 e sem prefill_continuacao");
    if(!o.lote_programas.empty() && !o.serve_lote) throw std::runtime_error("lote_programas exige serve_lote");
    // NPU-LOTE-B4: no lote a rota NPU só entra com o conjunto exato da E3 (projeção de entrada da GDN da camada 0 com a
    // camada explícita e o diretório; prefill_preparo_B opcional, sem sonda); sem prefill_NPU, nenhum insumo NPU.
    // prefill_NPU_fontes, quando vier, é só registro (linha prefill_NPU registro_fontes) e não entra nesta regra.
    const bool NPULoteExato=NPUDensaValida && o.sonda_NPU_GPU=="desligado";
    if(o.serve_lote==4 && ((o.contexto!=32768 && o.contexto!=65536 && o.contexto!=131072 && o.contexto!=262144) ||
                          o.lote_programas.empty() ||
                          (o.prefill_NPU.empty() ? !o.prefill_NPU_diretorio.empty() : !NPULoteExato)))
        throw std::runtime_error("serve_lote=4 exige contexto 32768, 65536, 131072 ou 262144, lote_programas com plano J4 e rota GPU sem insumos NPU ou a rota NPU da E3 (prefill_NPU, prefill_NPU_camadas e diretório)");
    // Contexto por vaga 32768, 65536, 131072 ou 262144 (os programas B1/J4 de cada T definem os bancos; a tabela da QSA
    // do programa é conferida contra o contexto em laco_tokens.h); S de 1 a 100000000, igual ao do programa MTP na carga.
    // A sessão aberta e o prefixo da E17/E3 (prefill_sessao, prefill_prefixo_reaproveitado) são do condutor de texto de
    // uma vaga; no lote o prefixo é por vaga (lote_prefixo_reaproveitado=vaga).
    if(o.serve_lote && (o.modo!="serve" || o.so_carga || o.lote!=1 || o.programa_mtp.empty() ||
       o.programa_draft3.empty() || o.programa_draft3_redraft.empty() || o.redraft_diretorio.empty() ||
       o.prefill_grande!=2048 ||
       (o.contexto!=32768 && o.contexto!=65536 && o.contexto!=131072 && o.contexto!=prefill_recorrencias::CONTEXTO_MAXIMO_BLOCOS) ||
       !o.quente_linhas || o.quente_linhas>100000000 || o.draft_cabeca!="inteira" ||
       (!o.prefill_NPU.empty() && !NPULoteExato) || !o.prefill_prompt_tokens.empty() || o.prefill_continuacao_GPU || !o.pedidos.empty() ||
       !o.prefill_lote.empty() || !o.programas_prefill.empty() || !o.manifestos_prefill.empty() ||
       o.prefill_total_explicito || o.prefill_NPU_tokens || o.perfil_prefill!="desligado" ||
       o.diagnostico_prefill_MOE!="desligado" || !o.despejo.empty() ||
       !o.despejo_residuo_prefill.empty() || o.series ||
       o.prefill_sessao_aberta || !o.prefill_prefixo_reaproveitado.empty() || o.prefill_prefixo_sessao))
        throw std::runtime_error("serve_lote exige o serve MTP de produção (drafts unidos, re-draft fundido, prefill_grande=2048, contexto 32768, 65536, 131072 ou 262144, S de 1 a 100000000, cabeça inteira), rota GPU declarada ou a rota NPU da E3 (prefill_NPU, prefill_NPU_camadas, diretório e fontes opcionais, sem prefill_NPU_tokens), prompts pelo protocolo; sem diagnóstico, despejo, perfil, prova, replay, sessão aberta ou prefixo de uma vaga");
    if(o.lote_prefixo_vaga && !o.serve_lote)
        throw std::runtime_error("lote_prefixo_reaproveitado=vaga exige serve_lote");
    if(o.lote_radix_slots>=0 && (!o.serve_lote || !o.lote_prefixo_vaga))
        throw std::runtime_error("lote_radix_slots exige serve_lote com lote_prefixo_reaproveitado=vaga");
    if(o.lote_kv_paginas>=0 && !o.serve_lote)
        throw std::runtime_error("lote_kv_paginas exige serve_lote");
    if(o.kv_cache=="fp8" && !o.serve_lote)
        throw std::runtime_error("kv_cache=fp8 exige serve_lote");
    if(o.kv_cache=="fp8" && o.lote_kv_paginas==0)
        throw std::runtime_error("kv_cache=fp8 exige pool compartilhado de páginas KV (não compatível com lote_kv_paginas=0)");
    if(o.lote_estacionamento_sozinha && !o.serve_lote)
        throw std::runtime_error("lote_estacionamento_sozinha exige serve_lote");
    {
        bool env_delta_def=false;
        const bool env_delta_val=host_win::delta_e8m0_ambiente_opcional(env_delta_def);
        if(!o.mxfp4_delta_e8m0_explicito && env_delta_def && o.serve_lote) {
            o.mxfp4_delta_e8m0=env_delta_val;
        }
    }
    if(o.mxfp4_delta_e8m0 && !o.serve_lote)
        throw std::runtime_error("mxfp4_delta_e8m0=sim exige serve_lote");
    if(o.mxfp4_delta_e8m0 && o.prefill_NPU.find("moe")!=std::string::npos)
        throw std::runtime_error("mxfp4_delta_e8m0=sim é incompatível com cessão NPU E3 de MoE");
    if(o.imagem_linhas_max && !o.serve_lote)
        throw std::runtime_error("imagem_linhas_max exige serve_lote");
    if(!o.torre_visao.empty() && !o.imagem_linhas_max)
        throw std::runtime_error("torre_visao exige imagem_linhas_max (a torre só serve à fonte `pixels` das linhas imagem)");
    if(o.prefill_total_tokens) {
        if(o.modo!="serve" || o.so_carga || o.lote!=1 || o.prefill_grande!=2048 ||
           !o.programa_mtp.empty() || !o.despejo.empty() ||
           o.perfil_prefill!="desligado" || o.diagnostico_prefill_MOE!="desligado" ||
           o.series)
            throw std::runtime_error("prefill total exige serve simples B1 M2048, sem despejos/perfil/séries/provas");
        if(o.prefill_NPU.empty()) {
            if(temCamadasNPU || o.prefill_NPU_tokens ||
               !o.prefill_NPU_diretorio.empty())
                throw std::runtime_error("controle GPU-only não admite opções NPU");
        } else if(o.prefill_NPU_tokens!=o.prefill_total_tokens)
            throw std::runtime_error("controle NPU exige prefill_NPU_tokens explícito igual a prefill_total_tokens");
    }
    if((temCamadasNPU || o.prefill_NPU_tokens) && o.prefill_NPU.empty())
        throw std::runtime_error("prefill_NPU_camadas/tokens exigem operadores em prefill_NPU");
    if(!o.prefill_NPU.empty()) {
        if(!o.prefill_grande || o.prefill_NPU_diretorio.empty())
            throw std::runtime_error("prefill_NPU exige prefill_grande e o diretório dos artefatos E3");
        (void)prefill_grande::npu::validar_politica_E3(politica_prefill_E3(o),o.prefill_grande);
    }
    if(o.sonda_NPU_GPU!="desligado" && o.sonda_NPU_GPU!="primeiro_comando")
        throw std::runtime_error("sonda_NPU_GPU exige desligado|primeiro_comando");
    if(o.sonda_NPU_GPU=="primeiro_comando" &&
       (o.prefill_NPU.empty() || o.prefill_grande!=2048 || o.perfil_prefill!="desligado" ||
        o.diagnostico_prefill_MOE!="desligado" || o.series ||
        !o.despejo.empty() || !o.amostra.empty()))
        throw std::runtime_error("sonda_NPU_GPU exige E3 admitida M2048 e demais diagnósticos desligados");
    if(!o.prefill_preparo_B.empty()) {
        namespace npu=prefill_grande::npu;
        if(o.prefill_NPU.empty()) throw std::runtime_error("prefill_preparo_B exige densa E3 cedida em prefill_NPU");
        const auto politica=politica_prefill_E3(o);
        if(!politica.cedidos[size_t(npu::OperadorPrefillE3::DENSA_ENTRADA)] &&
           !politica.cedidos[size_t(npu::OperadorPrefillE3::DENSA_SAIDA)])
            throw std::runtime_error("prefill_preparo_B exige densa E3 cedida (prefill_NPU com entrada ou saida)");
    }
    if(o.prefill_CPU_modo!="serial" && o.prefill_CPU_modo!="antecipado")
        throw std::runtime_error("prefill_CPU_modo=serial|antecipado");
    if(o.perfil_prefill!="desligado" && o.perfil_prefill!="etapas" && o.perfil_prefill!="reserva" &&
       o.perfil_prefill!="registros" && o.perfil_prefill!="registros_sem_temporizacao" &&
       o.perfil_prefill!="registros_faixa_previa" && o.perfil_prefill!="etapas_amostradas" &&
       o.perfil_prefill!="etapas_amostradas_HOST_E3" && o.perfil_prefill!="subetapas_amostradas_HOST_E3")
        throw std::runtime_error("perfil_prefill=desligado|etapas|etapas_amostradas|etapas_amostradas_HOST_E3|subetapas_amostradas_HOST_E3|reserva|registros|registros_sem_temporizacao|registros_faixa_previa");
    if(o.perfil_prefill!="desligado" && !o.prefill_grande)
        throw std::runtime_error("perfil_prefill=etapas|etapas_amostradas|etapas_amostradas_HOST_E3|subetapas_amostradas_HOST_E3|reserva|registros|registros_sem_temporizacao|registros_faixa_previa exige a rota externa prefill_grande");
    if((o.perfil_prefill=="etapas_amostradas_HOST_E3" || o.perfil_prefill=="subetapas_amostradas_HOST_E3") && (o.prefill_NPU.empty() || o.prefill_NPU_tokens!=4096))
        throw std::runtime_error("telemetria HOST E3 exige a intervenção explícita4096 com recibos E3");
    if(o.diagnostico_prefill_MOE!="desligado" && o.diagnostico_prefill_MOE!="primeira_rota" &&
       o.diagnostico_prefill_MOE!="HC_camada3" && o.diagnostico_prefill_MOE!="norma_HC_camada3" &&
       o.diagnostico_prefill_MOE!="projecao_QSA_HC_camada3" && o.diagnostico_prefill_MOE!="publicacao_local_QSA_HC_camada3" &&
       o.diagnostico_prefill_MOE!="fontes_combinar_QSA_HC_camada3" && o.diagnostico_prefill_MOE!="produtores_QSA_HC_camada3" &&
       o.diagnostico_prefill_MOE!="HC_atencao_produtores_QSA_camada3" && o.diagnostico_prefill_MOE!="HC_baixo_publicacao_camada3")
        throw std::runtime_error("diagnostico_prefill_MOE=desligado|primeira_rota|HC_camada3|norma_HC_camada3|projecao_QSA_HC_camada3|publicacao_local_QSA_HC_camada3|fontes_combinar_QSA_HC_camada3|produtores_QSA_HC_camada3|HC_atencao_produtores_QSA_camada3|HC_baixo_publicacao_camada3");
    if(o.diagnostico_prefill_MOE=="HC_camada3" && o.prefill_grande!=2048)
        throw std::runtime_error("HC_camada3 exige reserva prefill_grande2048 e observa todos os tokens do bloco");
    if(o.diagnostico_prefill_MOE=="norma_HC_camada3" && o.prefill_grande!=2048)
        throw std::runtime_error("norma_HC_camada3 exige reserva prefill_grande2048 e observa todos os tokens do bloco");
    if(o.diagnostico_prefill_MOE=="projecao_QSA_HC_camada3" && o.prefill_grande!=2048)
        throw std::runtime_error("projecao_QSA_HC_camada3 exige reserva prefill_grande2048 e observa todos os tokens do bloco");
    if(o.diagnostico_prefill_MOE=="HC_baixo_publicacao_camada3" && o.prefill_grande!=2048)
        throw std::runtime_error("HC_baixo_publicacao_camada3 exige reserva2048; publicador somente camada3/p0/M2048");
    if(o.diagnostico_prefill_MOE=="HC_atencao_produtores_QSA_camada3" && o.prefill_grande!=2048)
        throw std::runtime_error("HC_atencao_produtores_QSA_camada3 exige reserva2048 e escopo camada3/p0/M2048");
    if(o.diagnostico_prefill_MOE=="produtores_QSA_HC_camada3" && o.prefill_grande!=2048)
        throw std::runtime_error("produtores_QSA_HC_camada3 exige reserva2048; novas fronteiras somente camada3/p0/M2048/janela64/partes9/tilesPorParte16");
    if(o.diagnostico_prefill_MOE=="fontes_combinar_QSA_HC_camada3" && o.prefill_grande!=2048)
        throw std::runtime_error("fontes_combinar_QSA_HC_camada3 exige M2048/janela64/tilesPorParte16/partes9");
    if(o.diagnostico_prefill_MOE=="publicacao_local_QSA_HC_camada3" && o.prefill_grande!=2048)
        throw std::runtime_error("publicacao_local_QSA_HC_camada3 exige reserva prefill_grande2048 e observa todos os tokens/cabeças");
    if(o.diagnostico_prefill_MOE!="desligado" && o.perfil_prefill!="etapas" &&
       o.perfil_prefill!="etapas_amostradas_HOST_E3" && o.perfil_prefill!="subetapas_amostradas_HOST_E3")
        throw std::runtime_error("diagnóstico de primeiras rotas por classe exige etapas, etapas_amostradas_HOST_E3 ou subetapas_amostradas_HOST_E3 e sua guarda forte");
    if(o.draft_cabeca!="inteira" && o.draft_cabeca!="podada")
        throw std::runtime_error("draft_cabeca=inteira|podada");
    if(o.draft_cabeca=="podada" && (o.programa_mtp.empty() || o.programa_draft_sem_cabeca.empty() ||
       o.manifesto_draft_sem_cabeca.empty() || o.draft_selecao.empty()))
        throw std::runtime_error("cabeça draft podada exige MTP, programa/manifesto sem cabeça e o mapa draft_selecao");
    if(o.draft_cabeca=="podada") {
        const auto completo=ler_manifesto(o.manifesto_draft);
        const auto semCabeca=ler_manifesto(o.manifesto_draft_sem_cabeca);
        const auto estados=conferir_manifestos_draft_sem_cabeca(completo,semCabeca);
        std::fprintf(stderr,"draft pre_voo_HOST=ok estados_preservados=%zu caches_QSA=4 buffers_corpo=%zu pesos_carregados=0 chamadas_HIP=0\n",
                     estados,semCabeca.size());
        std::fflush(stderr);
    }
    if(!o.redraft_diretorio.empty() && o.programa_mtp.empty())
        throw std::runtime_error("redraft_diretorio exige MTP com o draft completo de referência");
    if(o.programa_draft3.empty()!=o.manifesto_draft3.empty() ||
       (!o.programa_draft3.empty() && (o.programa_mtp.empty() || o.redraft_diretorio.empty() || o.draft_cabeca!="inteira")))
        throw std::runtime_error("programa_draft3/manifesto_draft3 juntos, com MTP, redraft_diretorio e cabeça inteira");
    if(!o.programa_draft3_redraft.empty() && o.programa_draft3.empty())
        throw std::runtime_error("programa_draft3_redraft exige programa_draft3");
    if(o.draft_cabeca=="inteira" && !o.draft_selecao.empty() && o.programa_draft3.empty())
        throw std::runtime_error("seleção da cabeça draft com cabeça inteira só serve ao draft-passo-m1x3 podado");
    if(o.draft_selecao_texto && (o.draft_cabeca!="inteira" || o.programa_draft3.empty() || o.draft_selecao.empty()))
        throw std::runtime_error("draft_selecao_texto=sim exige o draft-passo-m1x3 podado com draft_selecao");
    if(o.prefill_grande && !o.programa_mtp.empty() && o.redraft_diretorio.empty())
        throw std::runtime_error("prefill grande MTP exige redraft_diretorio com formas exatas1..8");
    if(!o.draft_prefill_formas.empty() &&
       (!o.prefill_grande || o.programa_mtp.empty() || o.redraft_diretorio.empty()))
        throw std::runtime_error("draft_prefill_formas exige a rota grande MTP com redraft_diretorio");
    if(o.quente_linhas && o.modo!="serve") throw std::runtime_error("quente_linhas é do modo=serve");
    if(o.modo=="programa" && (o.programa.empty() || o.manifesto.empty() || o.bancos!="completo"))
        throw std::runtime_error("modo=programa exige programa=<mkg1>, manifesto=<tsv> e bancos=completo");
    if(o.modo=="serve" && (o.bancos!="completo" || !o.carregar || (!o.so_carga && (o.programa.empty() || o.manifesto.empty()))))
        throw std::runtime_error("modo=serve exige bancos=completo, carregar=1 e programa=<mkg1> manifesto=<tsv> (ou so_carga=1)");
    const unsigned partes_mtp=unsigned(!o.programa_mtp.empty())+unsigned(!o.manifesto_mtp.empty())+
        unsigned(!o.programa_draft.empty())+unsigned(!o.manifesto_draft.empty())+
        unsigned(!o.programa_publicar.empty())+unsigned(!o.manifesto_publicar.empty());
    if(partes_mtp && (partes_mtp!=6 || o.modo!="serve" || o.so_carga || o.lote!=1))
        throw std::runtime_error("MTP exige modo=serve B1 e os três pares programa/manifesto: mtp, draft, publicar");
    if(!o.programas_prefill.empty() || !o.manifestos_prefill.empty()) {
        if(o.modo!="serve" || o.so_carga || o.programas_prefill.size()!=o.manifestos_prefill.size())
            throw std::runtime_error("prefill16/32/64 exige modo=serve e manifesto16/32/64 correspondente");
        for(const auto& [m,arquivo]:o.programas_prefill)
            if(arquivo.empty() || !o.manifestos_prefill.count(m) || o.manifestos_prefill.at(m).empty())
                throw std::runtime_error("programa/manifesto do prefill incompleto");
    }
    if(!o.pedidos.empty() && (o.modo!="serve" || o.so_carga))
        throw std::runtime_error("pedidos=<arquivo> exige modo=serve com programa (sem so_carga)");
    if(o.so_carga && o.modo!="serve") throw std::runtime_error("so_carga=1 é do modo=serve");
    if(o.series && (o.modo!="serve" || o.so_carga)) throw std::runtime_error("series=1 é do modo=serve com programa");
    if(o.modo!="producao" && o.modo!="programa" && o.modo!="serve")
        throw std::runtime_error("modo=producao|programa|serve (veio "+o.modo+")");
    if(o.bancos!="completo" && o.bancos!="estado") throw std::runtime_error("bancos=completo|estado");
    if(!o.execucoes) throw std::runtime_error("execucoes >= 1");
    if(o.pesos.empty()) throw std::runtime_error("pesos=<dir> obrigatório");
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
    std::vector<void*> proprios;  // descritores do programa estático (hipMalloc fora da sessão)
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
     * Aloca um vetor do host no device fora da sessão (descritor do programa estático).
     *
     * @param dados bytes
     * @param bytes tamanho (zerado se dados == nullptr)
     * @return uint64_t endereço device alinhado a 256
     * @throws std::runtime_error: falha de hipMalloc/hipMemcpy
     * @llmdoc Registra o descritor em proprios antes de publicar o conteúdo; ~Host só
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
        if(!fechado) throw std::logic_error("saída do prazo do dono E3 retornou em concluir_E3_HOST");
        resultado=*fechado;
    } catch(...) {
        const auto falha_fechamento=std::current_exception();
        std::fprintf(stderr,"RESULTADO HOST E3 fechamento=erro destruicao_nao_confirmada=sim\n");
        relatar_falha("fechamento",falha_fechamento);
        if(falha_diagnostica) std::rethrow_exception(falha_diagnostica);
        std::rethrow_exception(falha_fechamento);
    }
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
    if(resultado.falha && resultado.falha!=falha_diagnostica) relatar_falha("fechamento",resultado.falha);
    if(falha_diagnostica) std::rethrow_exception(falha_diagnostica);
    if(resultado.falha) std::rethrow_exception(resultado.falha);
    if(resultado.impedimento || resultado.houve_impedimento || resultado.diagnostico_incompleto ||
       resultado.capacidades_retidas || resultado.fatais)
        throw std::runtime_error("rota E3 teve impedimento: sessão de prefill inválida");
    if(resultado.ultimo_termino && !h.reciboE3Emitido && h.trocaRecusada) {
        // Recusa limpa: a sessão E3 foi montada antes da primeira linha e nenhum comando NPU foi submetido.
        const auto& termino=*resultado.ultimo_termino;
        if(termino.resultado.falha_diagnostico) std::rethrow_exception(termino.resultado.falha_diagnostico);
        if(termino.desfecho!=cadeia_NPU_E3::DesfechoFechamentoE3::DESTRUIDA ||
           !termino.resultado.comandos_previstos ||
           termino.resultado.identidade_comando ||
           termino.resultado.comandos_consumidos ||
           termino.resultado.estado_ERT!=ERT_CMD_STATE_NEW)
            throw std::runtime_error("troca recusada com comando E3 submetido ou fechamento diferente de DESTRUIDA");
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
            throw std::runtime_error("sessão aberta E3 sem plano acumulado COMPLETED/consumido e fechamento DESTRUIDA");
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
            throw std::runtime_error("entrada E3 sem plano inteiro COMPLETED/consumido e fechamento DESTRUIDA");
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
    if(h.perfilPrefill) {
        if(h.trocaRecusada) h.perfilPrefill->validar_sem_bloco();
        else h.perfilPrefill->validar();
    }
}

/**
 * Anexa o programa estático de produção a uma captura estática recém-criada (mk_captura_cadeia) do serve.
 *
 * @param h host (sessão; dono dos vetores do descritor)
 * @param cap captura de mk_capturar (flags = 0), antes do primeiro mk_replay
 * @param prog programa (com o FIM)
 * @param modo bits de calibracao.h (CADEIA|INV|PRODUCAO, opcionalmente VALIDA_MEMO)
 * @param grid grid operacional da captura (o nativo exige grid_programa == grid da captura)
 * @param saida recebe o endereço dos registros (RegistroCalib[n])
 * @param bandeiras recebe o endereço das bandeiras
 * @return int 0 = anexado; != 0 = recusado pelo nativo (motivo em mk_erro(h.s))
 * @throws std::runtime_error: falha de alocação do descritor
 * @llmdoc O descritor é o de programa_estatico::montar_descritor (o mesmo das provas da INTEG), com os vetores em
 *   Host::copiar (hipMalloc fora da sessão, liberados no fim do processo). As guardas são as do nativo
 *   (sessao_runtime.cpp, anexar_cadeia: modo de produção, alinhamentos, grid, memo, contadores e prólogo); o serve
 *   encerra na recusa.
 */
int anexar_programa(Host& h,void* cap,const ProgramaCadeia& prog,uint32_t modo,uint32_t grid,uint64_t& saida,
                    uint64_t& bandeiras) {
    const auto d=montar_descritor(prog,modo,grid,[&](const void* dados,size_t bytes){ return h.copiar(dados,bytes); },
                                  saida,bandeiras);
    return mk_captura_cadeia(h.s,cap,&d,sizeof d);
}

/**
 * Programa estático de produção de uma lista MKG1 (o programa do serve) para o grid da captura.
 *
 * @param g lista carregada por carregar_grafo_bytes (grafo_host.h)
 * @param grid grid operacional da captura
 * @return ProgramaCadeia com todas as tarefas (FIM sem pais)
 * @throws std::runtime_error: os de montar_programa_tarefas
 * @llmdoc Os pais de cada entrada são as dependências da tarefa no MKG1, na ordem do arquivo.
 */
ProgramaCadeia programa_da_lista(const GrafoHost& g,uint32_t grid) {
    return montar_programa_tarefas(g.tarefas,[&](uint32_t i) -> std::pair<const uint32_t*,size_t> {
        return {g.deps.data()+g.tarefas[i].deps_inicio,g.tarefas[i].deps_quantidade};
    },grid);
}

/**
 * Programa estático do serve: o de programa_da_lista e, com o bit 16 (MODO_CADEIA_PRE) no modo, a
 * pré-carga do peso nas entradas do down do HC do verify (PRE-HC-BAIXO).
 *
 * @param g lista carregada por carregar_grafo_bytes (grafo_host.h)
 * @param grid grid operacional da captura
 * @param modo bits do programa estático (Opcoes::modo_serve)
 * @return ProgramaCadeia com todas as tarefas (FIM sem pais)
 * @throws std::runtime_error: os de montar_programa_tarefas e de marcar_pre_carga_hc_baixo
 * @llmdoc Sem o bit 16 o programa é o de programa_da_lista, byte a byte. Com ele, imprime no stderr
 *   "pre_carga_hc_baixo entradas=<n> tarefas=<lista>" (n = 2036 no verify-m4 de produção, 20 no redraft-m4 e 0
 *   nos drafts e nos outros re-drafts, pela prova de CPU), o recibo de que a marcação chegou ao programa da captura.
 */
ProgramaCadeia programa_do_serve(const GrafoHost& g,uint32_t grid,uint32_t modo) {
    ProgramaCadeia prog=programa_da_lista(g,grid);
    if(modo&calibracao::MODO_CADEIA_PRE) {
        const uint32_t n=marcar_pre_carga_hc_baixo(prog,g.tarefas,g.acessos,g.parametros);
        std::fprintf(stderr,"pre_carga_hc_baixo entradas=%u tarefas=%zu\n",n,g.tarefas.size());
        std::fflush(stderr);
    }
    return prog;
}

/**
 * Grid operacional de uma captura estática da sessão (operacionais × MPs, fixado pela sonda no mk_capturar).
 *
 * @param grafo handle devolvido por mk_capturar
 * @return uint32_t grid
 * @throws std::runtime_error: handle nulo, captura composta ou sem grid
 * @llmdoc O sessao_runtime.cpp entra inteiro nesta unidade de tradução (include no topo) e a ABI mk_* não expõe o grid
 *   de uma captura antes do primeiro replay; a leitura é do campo Captura::grid, escrito uma vez no mk_capturar. O
 *   mk_captura_cadeia confere grid_programa contra esse mesmo campo e recusa o resto.
 */
uint32_t grid_da_captura(void* grafo) {
    const auto* c=static_cast<const Captura*>(grafo);
    if(!c || c->composto || !c->grid) throw std::runtime_error("grid da captura: handle nulo, composto ou sem grid");
    return c->grid;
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
    hip_ok(sincronizacao,"sincronização do diagnóstico de memória");
    hip_ok(consulta,"consulta do diagnóstico de memória");
    mk(estatisticas,h.s,"estatísticas do diagnóstico de memória");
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
        throw std::runtime_error("nível quente incompatível com o manifesto ou os vínculos");
    const uint64_t bytes=(conta.bytes+255)/256*256;
    registrar_memoria_GPU(h,"Engram_antes_alocar");
    const uint64_t endereco=mk_alocar(h.s,bytes);
    if(!endereco) throw std::runtime_error("mk_alocar("+quente.banco+", "+std::to_string(bytes)+" B do nível quente): "+mk_erro(h.s));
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
 * @param ls ligações do programa (programa_mkg1.h::ligar_programa)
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
                throw std::runtime_error("orçamento das formas do serve excede U64");
            adicionais+=(l.bytes+255)/256*256;
        }
        uint64_t livre=0,total=0;
        bool viaDXCore=false;
        engram::consultar_folga_gpu_real(livre,total,viaDXCore);
        constexpr uint64_t reserva=2ull<<30;
        if(livre<reserva || adicionais>uint64_t(livre)-reserva)
            throw std::runtime_error("prefill sem memória para bancos privados e reserva de 2 GiB: adicionais="+
                                     std::to_string(adicionais)+" livre="+std::to_string(livre));
        std::printf("serve orcamento_prefill privados=%llu reserva=%llu livre_antes=%llu origem=%s\n",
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
                throw std::runtime_error("estado incompatível entre prefill e decode: "+l.nome);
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
        if(!end) throw std::runtime_error("peso sem banco alocado: "+l.banco);
        enderecos[l.buffer]=end;
        vs.push_back({end,ehRawEstado ? dimensoes_modelo::QSA_ANEL_RAW_ELEMENTOS : l.elementos,l.tipo,l.imutavel ? 1u : 0u});
    }
    HIPW(hipDeviceSynchronize());
    if(quente && !adiar_quente) {
        if(!conta || quente<ls.data() || quente>=ls.data()+ls.size() || !quente->proprio)
            throw std::runtime_error("ligar_bancos: nível quente fora das ligações próprias do programa");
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
    if(fd<0 || _dup2(_fileno(stderr),_fileno(stdout))) throw std::runtime_error("_dup/_dup2 do stdout do protocolo");
    std::FILE* f=_fdopen(fd,"w");
#else
    const int fd=dup(fileno(stdout));
    if(fd<0 || dup2(fileno(stderr),fileno(stdout))<0) throw std::runtime_error("dup/dup2 do stdout do protocolo");
    std::FILE* f=fdopen(fd,"w");
#endif
    if(!f) throw std::runtime_error("fdopen do protocolo");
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
    if(codigo_destruicao_sessao) erro_destruicao_sessao=mk_erro(sessao) ? mk_erro(sessao) : "sem mensagem";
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
 * @llmdoc O sessao_runtime.cpp entra inteiro nesta unidade de tradução (include no topo), como no grid_da_captura: a
 *   faixa entra em Sessao::faixas pelo mesmo `chamada` do mk_alocar (mesma trava, mesma contagem LATCH-CONFERIDO), sem
 *   passar pela Arena, então o ~Sessao não a libera. Só existe na DLL do motor.
 */
void registrar_faixa_externa(void* sessao,uint64_t endereco,uint64_t bytes) {
    mk(chamada(sessao,[&](Sessao& s) {
        megakernel::host::exigir(endereco && bytes && bytes<=UINT64_MAX-endereco,"Faixa externa nula, vazia ou transbordando");
        for(const auto& f:s.faixas)
            megakernel::host::exigir(endereco+bytes<=f.first || f.first+f.second<=endereco,
                                     "Faixa externa sobrepõe faixa da sessão");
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
        throw std::runtime_error("residente entregou "+std::to_string(residentes.quantidade_bancos)+" bancos e o motor usa "+
                                 std::to_string(h.bancos.size()));
    uint64_t total=0;
    for(size_t i=0;i<h.bancos.size();++i) {
        const auto& r=residentes.bancos[i];
        if(!r.endereco) throw std::runtime_error("banco residente "+h.bancos[i].nome+" sem endereço");
        const bool eh_moe_e8m0_alvo = h.bancos[i].classe=="peso" && h.bancos[i].dtype=="E8M0" &&
                                      h.bancos[i].camada>=0 && h.bancos[i].camada<int(dimensoes_modelo::CAMADAS);
        if(r.bytes<h.bancos[i].bytes) {
            if(!eh_moe_e8m0_alvo || r.bytes<sizeof(mxfp4_delta_e8m0::CabecalhoBancoDeltaE8M0)) {
                throw std::runtime_error("estouro: banco residente "+h.bancos[i].nome+" tem "+std::to_string(r.bytes)+
                                         " bytes e o plano do motor endereça "+std::to_string(h.bancos[i].bytes));
            }
            mxfp4_delta_e8m0::CabecalhoBancoDeltaE8M0 hdr{};
            HIPW(hipMemcpy(&hdr,reinterpret_cast<const void*>(r.endereco),sizeof(hdr),hipMemcpyDeviceToHost));
            const size_t bytes_comp_esp =
                mxfp4_delta_e8m0::calcular_bytes_banco_delta_e8m0(hdr.num_superblocos,hdr.bytes_fluxo_exc);
            if(hdr.magica!=mxfp4_delta_e8m0::MAGICA_DELTA_E8M0 ||
               hdr.bytes_brutos!=h.bancos[i].bytes ||
               hdr.num_superblocos!=host_win::BancoDeltaE8M0SessaoHIP::NUM_SB_MOE_ESPERADO ||
               bytes_comp_esp>r.bytes) {
                throw std::runtime_error("estouro/cabeçalho Delta-E8M0 inválido no banco residente "+h.bancos[i].nome);
            }
            if(!aceitar_delta_e8m0) {
                throw std::runtime_error("banco residente "+h.bancos[i].nome+
                                         " está em Delta-E8M0; a sessão exige mxfp4_delta_e8m0=sim");
            }
            h.bancos[i].bytes_delta_e8m0=bytes_comp_esp;
            plano.bancos[do_plano[i]].bytes_delta_e8m0=bytes_comp_esp;
        }
        registrar_faixa_externa(h.s,r.endereco,r.bytes);
        h.bancos[i].endereco=r.endereco;plano.bancos[do_plano[i]].endereco=r.endereco;total+=r.bytes;
    }
    std::printf("RESULTADO carga residente ok bancos_peso=%zu bancos_bytes=%llu (%.3f GB) adocao=%.0fms\n",
                h.bancos.size(),(unsigned long long)total,total/1e9,
                std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-a0).count());
    std::fflush(stdout);
}

/**
 * Lado do device do modo=serve: escritas e leituras pela sessão, captura única do programa com replay por passo e o
 * Engram síncrono.
 *
 * @llmdoc A admissão, a validação e a montagem do programa (MKG1 de ~49 mil tarefas, programa estático, descritores
 *   na GPU) são pagas uma vez por sessão: o primeiro `executar` captura o programa (mk_capturar, captura estática,
 *   flags = 0), anexa a ela o programa estático de produção (mk_captura_cadeia: a lista MKG1 em rodízio por nível no
 *   grid da captura, o descritor e as guardas de anexar_programa, bits de Opcoes::modo_serve com
 *   VALIDA_MEMO; recusa encerra o serve) e cada passo é um mk_replay do mesmo grafo. Isso vale porque o MKG1 do serve
 *   é constante: tudo o que muda por passo
 *   (token, contexto e tabela do Engram, comprimentos da QSA, controles da GDN, estados) está em vínculos que o laço
 *   escreve antes de lançar. A captura é adiada para o primeiro passo porque a admissão lê a tabela de páginas da QSA
 *   (bijeção), escrita na abertura da primeira requisição. O replay roda num stream non-blocking e as escritas do
 *   passo vão pelo stream nulo (mk_escrever = hipMemcpy, cópia da origem zerada do zerar, gravação do Engram): antes do replay o
 *   stream nulo é esperado (cerca explícita), e o mk_replay só volta com o grafo concluído (hipEventSynchronize),
 *   então na volta a GPU está parada e o laço pode ler o argmax e escrever o passo seguinte. O grafo pertence à
 *   sessão e morre no mk_destruir. Por passo, o tempo do host é decomposto em Engram, escritas, cerca + replay
 *   (parede; a sobra sobre o hipEvent é o lançamento do grafo e a auditoria do controle, das visitas e do latch) e a
 *   leitura do argmax. No lote (draft-prefill e decode MTP), o mesmo grafo vai por mk_replay_enfileirar no stream
 *   nulo, com escritas, cópias D2D e leituras D2H enfileiradas na mesma fila e a cerca/auditoria no mk_lote_concluir.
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
     * @param mkg1 programa
     * @param vs vínculos
     * @param ls ligações
     * @param enderecos endereço de cada buffer
     * @param tabela tabela FP8 da PLE (nullptr sem Engram)
     * @param quente nível quente (nullptr sem Engram)
     * @param eos EOS do n-gram
     * @param modo_producao bits do programa estático (Opcoes::modo_serve)
     * @param zeros origem zerada no device (Host::copiar(nullptr, …), alocada antes do nível quente)
     * @param zeros_bytes bytes da origem (≥ o maior estado do programa)
     * @param conferir_origem_zerada roda conferir_zeragem na construção; o serve MTP e o lote passam
     *   lote_conferir_zeragem_subida (desligada por padrão) e as capturas diagnósticas dos bancos já conferidos, false
     * @throws std::runtime_error: os de conferir_zeragem
     * @llmdoc Conserva somente referências a bancos da sessão; nenhum peso é copiado.
     */
    ExecutorHIP(Host& h,const std::vector<char>& mkg1,const std::vector<VinculoGPU>& vs,const std::vector<Ligacao>& ls,
                const std::vector<uint64_t>& enderecos,const engram::TabelaPLE* tabela,engram::NivelQuente* quente,int64_t eos,
                uint32_t modo_producao,const void* zeros,size_t zeros_bytes,bool conferir_origem_zerada=true)
        :h_(h),mkg1_(mkg1),vs_(vs),ls_(ls),end_(enderecos),tabela_(tabela),quente_(quente),eos_(eos),
         modo_producao_(modo_producao),zeros_(zeros),zeros_bytes_(zeros_bytes) {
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
        if(h_.s && mk_sessao_entradas_lote_v2(h_.s)>0)
            return {megakernel::lote::MAX_ESCRITAS_LOTE, megakernel::lote::MAX_COPIAS_LOTE};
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
            throw std::runtime_error("dispersão de entradas: vetores de tamanhos divergentes");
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
                throw std::runtime_error("dispersão de entradas fora do contrato: "+l.nome);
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
     * @llmdoc Cópia host→device enfileirada no stream nulo, sem esperar o device, no padrão do zerar: a cerca do
     *   próximo executar (hipStreamSynchronize(nullptr)) a conclui antes do replay ler o buffer, e o chamador mantém os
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
     *   a cerca do executar (hipStreamSynchronize(nullptr)) esperam antes de qualquer replay ler o estado; por isso a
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
        if(bytes>zeros_bytes_) throw std::runtime_error("zerar: buffer "+l.nome+" maior que a origem zerada");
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
            throw std::runtime_error("zerar_inicio fora do contrato: "+l.nome+" bytes="+std::to_string(bytes));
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
        if(!zeros_ || bytes>zeros_bytes_) throw std::runtime_error("origem zerada nula ou menor que o estado "+maior->nome);
        void* p=reinterpret_cast<void*>(end_.at(maior->buffer));
        HIPW(hipMemset(p,0xFF,bytes));
        HIPW(hipDeviceSynchronize());
        HIPW(hipMemcpyAsync(p,zeros_,bytes,hipMemcpyDeviceToDevice,nullptr));
        HIPW(hipStreamSynchronize(nullptr));
        std::vector<uint8_t> v(bytes);
        mk(mk_ler(h_.s,end_.at(maior->buffer),v.data(),bytes),h_.s,"mk_ler(conferir_zeragem)");
        const auto nz=size_t(std::count_if(v.begin(),v.end(),[](uint8_t x){ return x!=0; }));
        if(nz) throw std::runtime_error("zerar por cópia deixou "+std::to_string(nz)+" bytes não zero em "+maior->nome);
        std::printf("serve zeragem copia_d2d conferida estado=%s bytes=%zu nao_zero=0\n",maior->nome.c_str(),bytes);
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
        if(!tabela_) throw std::runtime_error("antecipação do Engram sem tabela");
        auto ids=ids_do_bloco(tokens,contexto);
        if(quente_) {
            // Não despacha leitura nem cópia para hits já residentes no nível quente.
            ids.erase(std::remove_if(ids.begin(),ids.end(),[&](int64_t id){ return quente_->contem(id); }),ids.end());
            if(ids.empty()) return;
        }
        leitor_engram().iniciar(std::move(ids));
    }
    /**
     * Liga a cabeça externa de um draft cujo MKG1 não contém o sufixo removido.
     * @param executar callback síncrono que publica ID original e devolve tempo HIP real
     * @return void
     * @throws std::runtime_error configuração repetida ou posterior à captura
     * @llmdoc O alvo e a referência draft completa não recebem esse callback.
     *   Ausência de cabeça no programa selecionado é conferida pelo integrador.
     */
    void configurar_cabeca_draft(std::function<double()> executar) {
        if(grafo_ || cabecaDraft_ || !executar) throw std::runtime_error("cabeça draft externa configurada fora da fase permitida");
        cabecaDraft_=std::move(executar);
    }
    /** @llmdoc Liga o publicador separado, que compartilha normc/histórico com a verificação. */
    void configurar_publicacao(ExecutorHIP& publicador,uint32_t buffer_bonus) {
        publicador_=&publicador;bonus_publicacao_=buffer_bonus;
    }
    /** @llmdoc Implementa literalmente o contrato herdado. @copydocExecutorServe::publicar_ple */
    void publicar_ple(int32_t comprometidos) override {
        if(!publicador_ || comprometidos<1 || comprometidos>4) throw std::runtime_error("publicação PLE MTP inválida");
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
        if(!publicador_) throw std::runtime_error("publicação PLE MTP enfileirada sem publicador");
        if(bonus) {
            if(*bonus<0 || *bonus>3) throw std::runtime_error("publicação PLE MTP enfileirada com bônus fora de 0..3");
            publicador_->enfileirar_escrita(bonus_publicacao_,bonus,4);
        }
        publicador_->enfileirar_execucao();publicador_->depois_do_passo(0);
    }
    /**
     * Captura o programa (admissão única da sessão), anexa o programa estático e instancia o executável, sem lançar o
     * modelo.
     *
     * @return void
     * @throws std::runtime_error: captura repetida, captura recusada (mk_capturar), programa estático recusado
     *   (anexar_estatico) ou instanciação recusada (mk_instanciar)
     * @llmdoc A captura depende só do MKG1, dos vínculos (endereços já ligados) e das tabelas de páginas da QSA, que o
     *   mk_capturar lê (confere a bijeção) e congela: elas têm de estar escritas antes, e a sessão recusa qualquer
     *   escrita nelas depois. Não lê token, posição, Engram nem estado de requisição; a sonda de residência só lança o
     *   kernel em modo somente_residencia. O serve MTP chama aqui antes de anunciar pronto (servir_mtp); os demais
     *   modos capturam no primeiro executar.
     */
    std::string proibicao_persistente;  ///< não vazio: proíbe captura/execução no persistente.hsaco (fail-loud MXFP4)
    void capturar() {
        if(!proibicao_persistente.empty()) throw std::runtime_error(proibicao_persistente);
        if(grafo_) throw std::runtime_error("captura do serve repetida no mesmo executor");
        const auto c0=std::chrono::steady_clock::now();
        const PedidoCaptura pedido{};  // captura estática (flags = 0), limite de espera padrão
        grafo_=mk_capturar(h_.s,mkg1_.data(),mkg1_.size(),vs_.data(),uint32_t(vs_.size()),nullptr,0,SEMENTE_CAPTURA,&pedido);
        if(!grafo_) throw std::runtime_error(std::string("mk_capturar(serve): ")+mk_erro(h_.s));
        anexar_estatico();
        mk(mk_instanciar(h_.s,grafo_),h_.s,"mk_instanciar(serve)");
        captura_ms=desde(c0);
        std::printf("serve captura ok mkg1_bytes=%zu vinculos=%zu tempo=%.1fms\n",mkg1_.size(),vs_.size(),captura_ms);
        std::fflush(stdout);
    }
    /**
     * Um passo: sem captura antecipada, a primeira chamada captura (capturar); em toda chamada, cerca do stream nulo e
     * replay síncrono do grafo.
     *
     * @return void
     * @throws std::runtime_error: os de capturar, falha da cerca ou replay recusado/com erro (controle, visitas ou
     *   latch; o mk_replay invalida o grafo e o laço encerra o processo)
     * @llmdoc Os bits não dependem do grid nem da semente da captura (sem efeito na ABI): cada tarefa é inteira de um
     *   CTA (sessao_runtime.cpp, operacionais_politica) e o programa estático só muda que CTA executa cada tarefa e
     *   quando, sempre depois dos pais. A cerca também conclui as escritas enfileiradas por enfileirar_escrita. No
     *   draft sem cabeça, o callback externo publica o ID antes do retorno e acrescenta somente seu hipEvent real ao
     *   tempo device; parede inclui replay, callback e transporte, sem estimativa.
     */
    void executar() override {
        if(!grafo_) capturar();
        const auto t0=marcar();
        // Cerca: as escritas do passo (inclusive as enfileiradas) foram pelo stream nulo e o replay roda num stream
        // non-blocking (sem ordem implícita).
        HIPW(hipStreamSynchronize(nullptr));
        cerca_ultima_=desde(t0);
        ResultadoSessao r{};
        const int erro_replay=mk_replay(h_.s,grafo_,&r);
        if(erro_replay)
            throw std::runtime_error(std::string("mk_replay(serve) no lançamento ")+std::to_string(lancamentos)+": "+mk_erro(h_.s));
        const double cabeca_externa=cabecaDraft_ ? cabecaDraft_() : 0.0;
        const double p=desde(t0);
        parede_ultima_=p;kernel_ultimo_=double(r.tempo_ms)+cabeca_externa;
        ms.v.push_back(kernel_ultimo_);parede.v.push_back(p);sobra_replay.v.push_back(p-kernel_ultimo_);
        ++lancamentos;
    }
    /**
     * Enfileira um lançamento do grafo já capturado no lote aberto do stream nulo, sem cerca nem auditoria.
     *
     * @return void
     * @throws std::runtime_error: executor sem captura antecipada, com cabeça draft externa, diagnóstico MOE ou
     *   perfil395 amostrado pendente (todos exigem o executar síncrono), ou lançamento recusado (mk_replay_enfileirar)
     * @llmdoc Mesmo grafo e mesmo programa estático do executar; a cerca, a auditoria do controle/visitas e o latch
     *   ficam no mk_lote_concluir (LoteDraftPrefillHIP, LoteDecodeMTPHIP). As escritas e cópias enfileiradas antes
     *   (enfileirar_escrita, enfileirar_copia e a cópia HC da fronteira do adaptador) estão no mesmo stream nulo, então
     *   o grafo as lê concluídas. Não alimenta as séries por lançamento (kernel/parede): o tempo GPU é medido por lote.
     */
    void enfileirar_execucao() override {
        conferir_execucao_enfileirada();
        mk(mk_replay_enfileirar(h_.s,grafo_,0),h_.s,"mk_replay_enfileirar(serve)");
        ++lancamentos;
    }
    /**
     * Enfileira as entradas de um lançamento e o lançamento, com as entradas gravadas por um kernel antes do grafo.
     *
     * @param escritas duas escritas imediatas (bytes HOST múltiplos de 4, até 32, lidos nesta chamada); dados nulos com
     *   bytes 0 = escrita ausente
     * @param copia cópia device→device de um endereço GPU para um buffer do programa; origem nula e 0 bytes = ausente
     * @return void
     * @throws std::runtime_error: os do enfileirar_execucao, destino que não seja `entrada` própria (ou seja tabela de
     *   páginas da QSA), bytes nulos com dados, fora do múltiplo de 4, acima de 32 (escrita) ou do buffer, origem
     *   nula com bytes, ou lançamento recusado (mk_replay_enfileirar_entradas)
     * @llmdoc LOTE-PREPARO: os mesmos bytes que enfileirar_escrita (H2D) e a cópia D2D gravariam, nos mesmos buffers,
     *   por um kernel mk_copias_lancamento no stream nulo do lote, antes do grafo; um comando no lugar de três. Mesmo
     *   contrato de destino do enfileirar_escrita; a sessão confere destinos dentro de tensores próprios e disjuntos.
     *   Escrita ausente fica com destino 0 e 0 palavras, que o kernel e conferir_entradas_lote já tratam como ausente
     *   (as formas largas do draft-prefill enfileiram tokens e comprimentos por enfileirar_escrita antes).
     */
    void enfileirar_execucao_com_entradas(const EscritaImediataMTP (&escritas)[2],const CopiaDispositivoMTP& copia) override {
        const size_t nc=(copia.origem || copia.bytes) ? 1u : 0u;
        enfileirar_execucao_com_entradas_n(escritas,2,nc ? &copia : nullptr,nc);
    }
    /**
     * A1.3a: versão ampliada (até MAX_ESCRITAS_LOTE = 8 escritas imediatas e MAX_COPIAS_LOTE = 4 cópias D2D)
     * entregue num único kernel mk_copias_lancamento antes do grafo (0 fallback SDMA no J4).
     *
     * @param escritas ponteiro para n_escritas escritas imediatas
     * @param n_escritas quantidade de escritas imediatas (<= MAX_ESCRITAS_LOTE)
     * @param copias ponteiro para n_copias cópias D2D
     * @param n_copias quantidade de cópias D2D (<= MAX_COPIAS_LOTE)
     * @return void
     * @throws std::runtime_error contrato de entrada/cópia violado ou lançamento recusado
     */
    void enfileirar_execucao_com_entradas_n(const EscritaImediataMTP* escritas,size_t n_escritas,
                                            const CopiaDispositivoMTP* copias,size_t n_copias) override {
        static_assert(ESCRITA_IMEDIATA_MTP_BYTES==megakernel::lote::PALAVRAS_ESCRITA_MAXIMAS*4,
                      "teto da escrita imediata do HOST igual ao do kernel de entradas");
        const auto [capEscritas,capCopias]=capacidade_entradas_lote();
        if(n_escritas>capEscritas || n_copias>capCopias)
            throw std::runtime_error("entradas do lote excedem capacidade da EntradasLoteGPU do HSACO carregado");
        conferir_execucao_enfileirada();
        megakernel::lote::EntradasLoteGPU entradas{};
        size_t iw=0;
        for(size_t i=0;i<n_escritas;++i) {
            const auto& w=escritas[i];
            if(!w.dados && !w.bytes) continue;
            auto& destino=entradas.escritas[iw++];
            exigir_escrita_imediata(ls_.at(w.buffer),w.dados,w.bytes,sizeof(destino.dados),"");
            destino.destino=end_.at(w.buffer);destino.palavras=w.bytes/4;
            std::memcpy(destino.dados,w.dados,w.bytes);
        }
        size_t ic=0;
        for(size_t i=0;i<n_copias;++i) {
            const auto& cp=copias[i];
            if(!cp.origem && !cp.bytes) continue;
            exigir_copia_entrada(ls_.at(cp.buffer),cp.origem,cp.bytes,"");
            const uint64_t destino=end_.at(cp.buffer);
            entradas.copias[ic++]={destino,cp.origem,cp.bytes/4,
                                   uint32_t(destino%16==0 && cp.origem%16==0 && cp.bytes%16==0),0u};
        }
        mk(mk_replay_enfileirar_entradas(h_.s,grafo_,0,&entradas),h_.s,"mk_replay_enfileirar_entradas(serve)");
        ++lancamentos;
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
     *   serve: sem `despejo=` o passo não lê nada além do argmax. Os temporários são os do próprio passo (o programa
     *   estático tem um buffer por camada), lidos com a GPU parada.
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
            if(!achados) throw std::runtime_error("despejar: nenhum buffer fora de peso casa com "+item);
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
        if(de<0 || ate<de) throw std::runtime_error("faixa de despejo seletivo inválida");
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
            std::printf("serve abertura requisicao=%llu posicao=%d buffers=%u bytes=%.1fMB zerar_parede=%.3fms enfileirar=%.3fms "
                        "zerar_ate_passo=%.3fms engram_com_espera_do_zerar=%.3fms "
                        "escritas=%.3fms cerca=%.3fms replay_parede=%.3fms kernel=%.3fms leitura=%.3fms passo_host=%.3fms "
                        "abertura_ate_argmax=%.3fms captura=%s\n",(unsigned long long)aberturas_,posicao,ab_.buffers,ab_.bytes/1e6,
                        zerar_parede,ab_.enfileirar,ate_passo,engram_passo_,escritas_passo_,cerca_ultima_,parede_ultima_-cerca_ultima_,kernel_ultimo_,leitura_passo_,
                        desde(inicio_passo_),total,lancamentos==1 ? "sim" : "nao");
            std::fflush(stdout);
            abertura_ate_argmax.v.push_back(total);abertura_zerar.v.push_back(zerar_parede);
            abrindo_=false;++aberturas_;
        }
        if(em_passo_) {
            passo_host.v.push_back(desde(inicio_passo_));
            engram.v.push_back(engram_passo_);escritas.v.push_back(escritas_passo_);leitura.v.push_back(leitura_passo_);
            engram_passo_=escritas_passo_=leitura_passo_=0;em_passo_=false;
            if(!imprimir_passos.empty()) {
                std::printf("passo_host nome=%s posicao=%d passo_ms=%.4f kernel_ms=%.4f\n",imprimir_passos.c_str(),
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
            if(std::filesystem::exists(arq)) throw std::runtime_error("despejo já existe, gravação recusada: "+arq);
            std::ofstream f(arq,std::ios::binary);
            f.write(v.data(),std::streamsize(v.size()));
            if(!f) throw std::runtime_error("gravação do despejo falhou: "+arq);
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
            std::printf("serve abertura requisicao=%llu posicao=%d rota=prefill_grande buffers=%u bytes=%.1fMB "
                        "zerar_parede=%.6fms abertura_ate_argmax=%.6fms\n",
                (unsigned long long)aberturas_,posicao,ab_.buffers,ab_.bytes/1e6,zerar,total);
            abertura_ate_argmax.v.push_back(total);abertura_zerar.v.push_back(zerar);
            abrindo_=false;++aberturas_;
        }
        engram_passo_=escritas_passo_=leitura_passo_=0;em_passo_=false;
        std::fflush(stdout);
    }

    uint64_t lancamentos=0, faltas=0, acertos=0, despejados=0;
    std::string imprimir_passos;  ///< series=1: nome impresso na linha `passo_host` de cada passo (vazio = não imprime)
    double captura_ms=0;  ///< admissão + montagem + sonda + captura (uma vez por sessão)
    /// Por passo: kernel (hipEvent), parede da cerca + mk_replay, sobra da parede sobre o kernel, Engram, escritas,
    /// leitura do argmax e o passo inteiro no host (do primeiro trabalho do passo até o argmax lido, sem despejo).
    Serie ms, parede, sobra_replay, engram, escritas, leitura, passo_host;
    Serie abertura_ate_argmax, abertura_zerar;  ///< paredes medidas da abertura por requisição

private:
    /**
     * Confere que este executor pode lançar no lote aberto.
     * @return void
     * @throws std::runtime_error: sem captura antecipada, com cabeça draft externa, diagnóstico MOE ou perfil395
     *   amostrado pendente (todos exigem o executar síncrono)
     * @llmdoc Só estado HOST; compartilhada por enfileirar_execucao e enfileirar_execucao_com_entradas.
     */
    void conferir_execucao_enfileirada() const {
        if(!grafo_) throw std::runtime_error("execução enfileirada exige a captura antecipada do executor");
        if(cabecaDraft_) throw std::runtime_error("execução enfileirada recusada: cabeça draft externa é síncrona");
    }
    /** Soma da abertura de uma requisição (zerar dos estados). */
    struct SomaAbertura {
        double enfileirar=0;  ///< ms de parede enfileirando as cópias
        uint64_t bytes=0;
        uint32_t buffers=0;
    };
    static constexpr uint32_t SEMENTE_CAPTURA=5000;  ///< semente da ABI de mk_capturar (sem efeito no programa estático)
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
    /**
     * Anexa o programa estático de produção à captura recém-criada, antes do primeiro replay.
     *
     * @return void
     * @throws std::runtime_error: lista MKG1 recusada por carregar_grafo_bytes, programa não montável
     *   (montar_programa_tarefas) ou mk_captura_cadeia recusou (o serve encerra)
     * @llmdoc O grid é o da captura (grid_da_captura); a lista é a do próprio MKG1 (pais = dependências do arquivo,
     *   refinadas na recorrência GDN por programa_da_lista; com o bit 16 no modo, a pré-carga do down do HC por
     *   programa_do_serve) e o
     *   descritor e as guardas são os de anexar_programa. Os vetores do descritor são do Host e vivem
     *   até o fim do processo, depois do mk_destruir. A lista é relida com o teto do parser (mk_limite_tarefas): a
     *   captura já a admitiu com o limite da sessão, e o prefill M64 passa das 100.000 tarefas do padrão.
     */
    void anexar_estatico() {
        const auto a0=Relogio::now();
        const uint32_t grid=grid_da_captura(grafo_);
        const ProgramaCadeia prog=programa_do_serve(carregar_grafo_bytes(mkg1_,mk_limite_tarefas()),grid,modo_producao_);
        uint64_t saida=0,bandeiras=0;
        if(anexar_programa(h_,grafo_,prog,modo_producao_,grid,saida,bandeiras))
            throw std::runtime_error(std::string("mk_captura_cadeia(serve) recusou o programa estático: ")+mk_erro(h_.s));
        std::printf("serve programa_estatico=sim modo_producao=%u grid=%u entradas=%zu pais=%zu niveis=%u contadores=%u "
                    "tempo=%.1fms\n",modo_producao_,grid,prog.entradas.size(),prog.pais.size(),prog.niveis,prog.contadores,
                    desde(a0));
        std::fflush(stdout);
    }

    ExecutorHIP* publicador_=nullptr;
    std::function<double()> cabecaDraft_;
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
        if(!tabela_) throw std::runtime_error("leitor antecipado do Engram sem tabela");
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
        if(!tabela_ || !quente_ || !ids_ || !slots_) throw std::runtime_error("passo do Engram sem tabela, nível quente ou vínculos");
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
    const std::vector<char>& mkg1_;
    const std::vector<VinculoGPU>& vs_;
    const std::vector<Ligacao>& ls_;
    const std::vector<uint64_t>& end_;
    const engram::TabelaPLE* tabela_;
    engram::NivelQuente* quente_;
    int64_t eos_;
    uint32_t modo_producao_;  ///< bits do programa estático (calibracao.h)
    uint64_t ids_=0, slots_=0;
    void* grafo_=nullptr;  ///< captura do programa (da sessão; morre no mk_destruir)
    bool em_passo_=false;
    Relogio::time_point inicio_passo_{};
    double engram_passo_=0, escritas_passo_=0, leitura_passo_=0;
    bool abrindo_=false;  ///< entre o primeiro zerar da requisição e o fim do primeiro passo
    Relogio::time_point inicio_abertura_{}, fim_zerar_{};
    SomaAbertura ab_;
    const void* zeros_=nullptr;  ///< origem zerada do zerar (do Host, viva até o fim do processo)
    size_t zeros_bytes_=0;
    uint64_t aberturas_=0;
    double cerca_ultima_=0, kernel_ultimo_=0, parede_ultima_=0;  ///< do último executar, ms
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
 * @llmdoc D-MI350-12: as microjanelas do bloco (até 257 por bloco M2048) deixam de voltar ao HOST uma a uma
 *   (hipMemcpy + hipStreamSynchronize + mk_replay com leituras D2H de controle, visitas e latch por janela). As
 *   entradas (um kernel por janela) e os lançamentos vão em ordem para o stream nulo e o mk_lote_concluir faz a
 *   única cerca e a auditoria. A memória fixada (hipHostMalloc, só HOST, ~50 KiB para M2048) torna as cópias H2D da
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
        if(!capacidade || !segmentos) throw std::runtime_error("lote draft-prefill sem capacidade ou sem segmentos");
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
            throw std::runtime_error("lote draft-prefill já aberto ou fora da capacidade fixada");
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
            throw std::runtime_error("anexação ao lote draft-prefill fechado, sem segmento livre ou fora da capacidade");
        return copiar_segmento(segmentosUsados_++,tokens,comprimentos,anterior);
    }
    /**
     * @copydoc LoteDraftPrefillMTP::concluir
     * @llmdoc Conclusão recuperável no stream nulo (concluir_lote_recuperavel); guarda o hipEvent do lote.
     */
    FalhaLoteMTP concluir() override {
        if(!aberto_) throw std::runtime_error("conclusão de lote draft-prefill sem lote aberto");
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
            } else std::fprintf(stderr,"lote B4 áreas fixadas retidas: %s\n",hipGetErrorString(estado));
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
        if(aberto_) throw std::runtime_error("lote do decode MTP já aberto");
        mk(mk_lote_iniciar(h_.s,0),h_.s,"mk_lote_iniciar(decode MTP)");
        aberto_=true;
    }
    /**
     * @copydoc LoteDecodeMTP::concluir
     * @llmdoc Conclusão recuperável no stream nulo (concluir_lote_recuperavel); guarda o hipEvent do lote e devolve
     *   o ordinal do lançamento relançável que a sessão identificou.
     */
    FalhaLoteMTP concluir() override {
        if(!aberto_) throw std::runtime_error("conclusão de lote do decode MTP sem lote aberto");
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
        if(!aberto_) throw std::runtime_error("fechamento de lote do decode MTP sem lote aberto");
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
        throw std::runtime_error("cap="+std::to_string(o.cap)+" diferente do CAP da GDN do programa ("+std::to_string(programa)+")");
    return programa ? uint32_t(programa) : o.cap;
}

/**
 * Séries passo a passo de um executor do serve (opção series=1), impressas depois do último passo.
 *
 * @param nome prefixo das séries (ex.: "m1", "draft_m1")
 * @param ex executor
 * @return void
 * @llmdoc Uma linha `SERIE <nome>.<série> n=<N> ms=<v0>,<v1>,...` por série (kernel hipEvent, parede do replay, sobra
 *   do replay e passo do host), na ordem dos lançamentos. Fora de toda medição: só formata o que já foi medido.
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
 *   de lançar noutro stream. Hoje os leitores são estes:
 *   - no B1 e nas vagas do lote sem executor dedicado, os ExecutorHIP dos drafts unidos, avulsos ou com re-draft:
 *     ExecutorHIP::enfileirar_execucao lança no mesmo stream nulo, e ExecutorHIP::executar espera o stream nulo
 *     (hipStreamSynchronize) antes do mk_replay no stream non-blocking da captura;
 *   - no lote com o draft M16 dedicado, ExecutorDraftLoteHIP e ExecutorRedraftAvulsoHIP (executor_draft_m16_hip.h) e
 *     ExecutorAdaptativoB1HIP (executor_verify_adaptativo_hip.h), que recebem os bancos da vaga e a base comum
 *     (servir_lote_justaposto.h, laço dos executores dedicados) e lançam seus grafos com hipGraphLaunch no stream
 *     nulo; o stream non-blocking deles só serve para a captura.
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
            throw std::runtime_error("cabeça podada do draft-passo-m1x3: compactação divergiu em pesos/escalas");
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
        throw std::runtime_error("cauda guiada da cabeça draft: vocabulário lógico fora do intervalo");
    if(d.pesoCompleto%16!=0 || d.pesoDestino%16!=0)
        throw std::runtime_error("alinhamento de 16 B exigido para cópia uint4 da cabeça podada (A1.4)");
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
                throw std::runtime_error("cauda guiada da cabeça draft: token fora do vocabulário lógico");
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
        std::fprintf(stderr,"draft cabeca_texto prompt=%zu fora_selecao=%zu cauda=%llu usados=%llu truncados=%llu %s%s\n",
            prompt.size(),st->fora.size(),(unsigned long long)cauda,(unsigned long long)usados,
            (unsigned long long)(st->fora.size()-usados),
            conferir ? "pesos_divergentes=0 escalas_divergentes=0" : "conferida=nao",marca_sequencia_stderr());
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
        HIPW(hipFuncGetAttributes(&modulo,prefill_grande::expandir_embedding));
        bytes=bytes_arena_prefill_grande(o.prefill_grande,o.contexto,o.prefill_blocos);
        if(o.prefill_M8B_maximo) {
            bytes=bytes_arena_prefill_com_M8B(o.prefill_grande,o.prefill_M8B_maximo,o.contexto,o.prefill_blocos);
            std::printf("serve arena_M8B reserva_pre_Engram=sim maximo=%u bloco_legado=%u bytes=%llu\n",
                o.prefill_M8B_maximo,o.prefill_grande,(unsigned long long)bytes);
        }
        arena=mk_alocar(h.s,bytes);
        if(!arena) throw std::runtime_error(std::string("arena prefill grande: ")+mk_erro(h.s));
        if(!o.despejo.empty()) {
            logits=mk_alocar(h.s,prefill_grande::alinhar_bytes(static_cast<unsigned long long>(dimensoes_modelo::VOCABULARIO)*4));
            if(!logits) throw std::runtime_error(std::string("logits prefill grande: ")+mk_erro(h.s));
        }
        if(!o.prefill_NPU.empty()) {
            const auto politica=politica_prefill_E3(o);
            bytesExtrasE3=prefill_grande::alinhar_bytes(prefill_grande::npu::bytes_reserva_E3(politica,o.prefill_grande));
            extrasE3=mk_alocar(h.s,bytesExtrasE3);
            if(!extrasE3) throw std::runtime_error(std::string("reserva E3 do prefill: ")+mk_erro(h.s));
            std::printf("serve reserva_E3_antes_engram=%llu BO_XRT_E3=%llu maximo=%u\n",(unsigned long long)bytesExtrasE3,
                (unsigned long long)prefill_grande::npu::bytes_BO_reserva_E3(politica,o.prefill_grande),o.prefill_grande);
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
            if(kHz<=0) throw std::runtime_error("relógio de parede da GPU sem frequência para os carimbos da abertura");
            nsPorTiqueGPU=1e6/double(kHz);
            // Só a reserva: o custo por bloco sai na linha `serve carimbos_abertura ligados=sim` do configurar_carimbos,
            // quando o serve liga os carimbos.
            std::printf("serve carimbos_abertura reserva_pre_Engram=sim palavras_HOST=%u relogio_GPU_kHz=%d bancos_do_modelo_tocados=0 ligados=so_com_configurar_carimbos\n",
                host_win::PALAVRAS_CARIMBO_GPU,kHz);
        }
        {
            const uint32_t capacidadeTokens=capacidade_tokens_prefill(o);
            HIPW(hipHostMalloc(reinterpret_cast<void**>(&tokensFixados),size_t(capacidadeTokens)*sizeof(int64_t),
                               hipHostMallocDefault));
            std::printf("serve tokens_fixados reserva_pre_Engram=sim capacidade=%u bytes=%llu\n",capacidadeTokens,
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
                if(!diagnosticoRota) throw std::runtime_error(std::string("controle diagnóstico MoE: ")+mk_erro(h.s));
                std::printf("prefill_roteamento reserva_real_antes_Engram=%llu bytes_logicos=%zu primeiros_escritores_por_classe=2 classes=ID_REPETIDO,PESO_INVALIDO padding_legado_usado=nao zeragens_adicionais=0 copias_D2H_adicionais=0 cercas_adicionais=0 perturbacao_possivel=sim resumos_GPU=entrada_BF16_2560,logits_F32_512 fronteira=apos_cauda_em_contar_rotas_antes_reuso operandos_originais=nao_certificados corrupcao_transitoria_anterior=nao_excluida\n",
                    (unsigned long long)bytesControle,sizeof(moe_grande::ControleDiagnosticoMOE));
            } else if(o.diagnostico_prefill_MOE=="HC_camada3") {
                const auto bytesControle=prefill_grande::alinhar_bytes(sizeof(moe_grande::ControleDiagnosticoHCMOE));
                const auto bytesTabela=prefill_grande::alinhar_bytes(prefill_grande::multiplicar_bytes(
                    o.prefill_grande,sizeof(moe_grande::RegistroHCMOE)));
                const auto controle=mk_alocar(h.s,bytesControle);
                if(!controle) throw std::runtime_error(std::string("controle HC_camada3: ")+mk_erro(h.s));
                const auto tabela=mk_alocar(h.s,bytesTabela);
                if(!tabela) throw std::runtime_error(std::string("tabela HC_camada3: ")+mk_erro(h.s));
                reservaHC={reinterpret_cast<moe_grande::RegistroHCMOE*>(tabela),
                    reinterpret_cast<moe_grande::ControleDiagnosticoHCMOE*>(controle),
                    size_t(bytesTabela),size_t(bytesControle),o.prefill_grande,{}};
                diagnosticoRota=reinterpret_cast<uint64_t>(&reservaHC.controle->rotas);
                std::printf("prefill_HC modo=HC_camada3 reserva_pre_Engram=sim fora_arena_por_fases=sim alinhamento=256 capacidade_tokens=%u registro_bytes=%zu tabela_bytes_logicos=%zu tabela_bytes_reservados=%llu controle_bytes_logicos=%zu controle_bytes_reservados=%llu reserva_total_bytes=%llu kernels_adicionais_por_bloco=2 zeragens_adicionais=0 tabela_memset_bytes=0 controle_memset_bytes_por_bloco=%zu copias_D2H_adicionais=0 controle_D2H_bytes_por_bloco=%zu cercas_adicionais=0 resumos_GPU=normado_BF16_10240,baixo_BF16_320,X_BF16_2560 camada=3 somente_HC_MoE=sim associacao=vencedoresCAS_dinamicos operandos_originais=nao_certificados corrupcao_transitoria=nao_excluida perturbacao_possivel=sim neutralidade=nao_declarada\n",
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
                if(!controle) throw std::runtime_error(std::string("controle norma_HC_camada3: ")+mk_erro(h.s));
                const auto tabelaHC=mk_alocar(h.s,bytesTabelaHC);
                if(!tabelaHC) throw std::runtime_error(std::string("tabela HC do modo norma: ")+mk_erro(h.s));
                const auto tabelaNorma=mk_alocar(h.s,bytesTabelaNorma);
                if(!tabelaNorma) throw std::runtime_error(std::string("tabela por token da norma: ")+mk_erro(h.s));
                const auto peso=mk_alocar(h.s,bytesPeso);
                if(!peso) throw std::runtime_error(std::string("resumo compartilhado do peso da norma: ")+mk_erro(h.s));
                auto* controleNorma=reinterpret_cast<moe_grande::ControleDiagnosticoNormaHCMOE*>(controle);
                reservaHC={reinterpret_cast<moe_grande::RegistroHCMOE*>(tabelaHC),&controleNorma->HC,
                    size_t(bytesTabelaHC),size_t(bytesControle),o.prefill_grande,{},
                    reinterpret_cast<moe_grande::RegistroNormaHCMOE*>(tabelaNorma),
                    reinterpret_cast<moe_grande::RegistroPesoNormaHCMOE*>(peso),controleNorma,
                    size_t(bytesTabelaNorma),size_t(bytesPeso)};
                diagnosticoRota=reinterpret_cast<uint64_t>(&controleNorma->HC.rotas);
                const auto bytesTotais=prefill_grande::somar_bytes(prefill_grande::somar_bytes(bytesControle,bytesTabelaHC),
                    prefill_grande::somar_bytes(bytesTabelaNorma,bytesPeso));
                std::printf("prefill_norma modo=norma_HC_camada3 reserva_pre_Engram=sim fora_arena_por_fases=sim alinhamento=256 capacidade_tokens=%u registro_HC_bytes=%zu tabela_HC_bytes_logicos=%zu tabela_HC_bytes_reservados=%llu registro_norma_bytes=%zu tabela_norma_bytes_logicos=%zu tabela_norma_bytes_reservados=%llu peso_bytes_logicos=%zu peso_bytes_reservados=%llu controle_bytes_logicos=%zu controle_bytes_reservados=%llu reserva_total_bytes=%llu kernels_diagnosticos_por_bloco=4 kernels_HC_por_bloco=2 kernels_norma_por_bloco=2 zeragens_adicionais=0 tabelas_memset_bytes=0 controle_memset_bytes_por_bloco=%zu copias_D2H_adicionais=0 controle_D2H_bytes_por_bloco=%zu cercas_adicionais=0 ramos=4 elementos_por_ramo=2560 injecao=F32_M_4 saida_QSA=F32_M_2560_compartilhada_entre_ramos peso_norma=F32_4_2560_varredura_unica_por_chamada camada=3 somente_HC_MoE=sim snapshots_HC_e_pos_cauda=preservados associacao=mesmos_vencedoresCAS_dinamicos operandos_originais=nao_certificados corrupcao_transitoria=nao_excluida perturbacao_possivel=sim neutralidade=nao_declarada\n",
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
                if(!controle) throw std::runtime_error(std::string("controle projecao_QSA_HC_camada3: ")+mk_erro(h.s));
                const auto tabelaHC=mk_alocar(h.s,bytesTabelaHC);
                if(!tabelaHC) throw std::runtime_error(std::string("tabela HC do modo projeção: ")+mk_erro(h.s));
                const auto tabelaNorma=mk_alocar(h.s,bytesTabelaNorma);
                if(!tabelaNorma) throw std::runtime_error(std::string("tabela da norma do modo projeção: ")+mk_erro(h.s));
                const auto peso=mk_alocar(h.s,bytesPeso);
                if(!peso) throw std::runtime_error(std::string("resumo do peso da norma no modo projeção: ")+mk_erro(h.s));
                const auto tabelaProjecao=mk_alocar(h.s,bytesTabelaProjecao);
                if(!tabelaProjecao) throw std::runtime_error(std::string("tabela por token da projeção QSA: ")+mk_erro(h.s));
                const auto escala=mk_alocar(h.s,bytesEscala);
                if(!escala) throw std::runtime_error(std::string("escala compartilhada da projeção QSA: ")+mk_erro(h.s));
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
                std::printf("prefill_projecao_QSA modo=projecao_QSA_HC_camada3 reserva_pre_Engram=sim fora_arena_por_fases=sim alinhamento=256 capacidade_tokens=%u registro_HC_bytes=%zu tabela_HC_bytes_logicos=%zu tabela_HC_bytes_reservados=%llu registro_norma_bytes=%zu tabela_norma_bytes_logicos=%zu tabela_norma_bytes_reservados=%llu peso_norma_bytes_logicos=%zu peso_norma_bytes_reservados=%llu registro_projecao_bytes=%zu tabela_projecao_bytes_logicos=%zu tabela_projecao_bytes_reservados=%llu escala_bytes_logicos=%zu escala_bytes_reservados=%llu controle_bytes_logicos=%zu controle_bytes_reservados=%llu reserva_total_bytes_logicos=%llu reserva_total_bytes=%llu kernels_diagnosticos_por_bloco=5 kernels_HC_por_bloco=2 kernels_norma_por_bloco=2 kernels_projecao_por_bloco=1 zeragens_adicionais=0 tabelas_memset_bytes=0 controle_memset_bytes_por_bloco=%zu copias_D2H_adicionais=0 controle_D2H_bytes_por_bloco=%zu cercas_adicionais=0 entrada=BF16_M_24_256_combinada_com_gate escala=F32_2560_uma_varredura_por_chamada peso_INT8_resumo_NF=nao_aplicavel integridade_peso=nao_certificada camada=3 snapshots_norma_HC_pos_cauda=preservados associacao=mesmos_vencedoresCAS_dinamicos operandos_originais=nao_certificados corrupcao_transitoria=nao_excluida perturbacao_possivel=sim neutralidade=nao_declarada\n",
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
                        throw std::runtime_error("ownerHOST516 exige sessão forte e reserva única; reconstrução recusada");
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
                if(!controle) throw std::runtime_error(std::string("controle de publicação local QSA: ")+mk_erro(h.s));
                const auto tabelaHC=mk_alocar(h.s,bytesTabelaHC);
                if(!tabelaHC) throw std::runtime_error(std::string("tabela HC do modo local QSA: ")+mk_erro(h.s));
                const auto tabelaNorma=mk_alocar(h.s,bytesTabelaNorma);
                if(!tabelaNorma) throw std::runtime_error(std::string("tabela da norma do modo local QSA: ")+mk_erro(h.s));
                const auto peso=mk_alocar(h.s,bytesPeso);
                if(!peso) throw std::runtime_error(std::string("resumo do peso da norma no modo local QSA: ")+mk_erro(h.s));
                const auto tabelaProjecao=mk_alocar(h.s,bytesTabelaProjecao);
                if(!tabelaProjecao) throw std::runtime_error(std::string("tabela tardia da projeção QSA no modo local: ")+mk_erro(h.s));
                const auto escala=mk_alocar(h.s,bytesEscala);
                if(!escala) throw std::runtime_error(std::string("escala da projeção QSA no modo local: ")+mk_erro(h.s));
                const auto tabelaLocal=mk_alocar(h.s,bytesTabelaLocal);
                if(!tabelaLocal) throw std::runtime_error(std::string("tabela por cabeça da publicação local QSA: ")+mk_erro(h.s));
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
                    if(!tabelaFontes) throw std::runtime_error(std::string("tabela das fontes da combinação QSA: ")+mk_erro(h.s));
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
                        if(!projecaoEntrada) throw std::runtime_error(std::string("tabela P0/P1 produtores QSA: ")+mk_erro(h.s));
                        const auto entradaParcial=mk_alocar(h.s,bytesEntradaParcial);
                        if(!entradaParcial) throw std::runtime_error(std::string("tabela A0 produtores QSA: ")+mk_erro(h.s));
                        const auto saidaParcial=mk_alocar(h.s,bytesSaidaParcial);
                        if(!saidaParcial) throw std::runtime_error(std::string("tabela A1 produtores QSA: ")+mk_erro(h.s));
                        if(projecaoEntrada%256 || entradaParcial%256 || saidaParcial%256 || controle%256)
                            throw std::runtime_error("reservas produtores QSA exigem alinhamento256");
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
                                throw std::runtime_error("reserva516 diverge do contrato explícito519");
                            if(observarPublicacao) {
                                if(!h.donoPublicacaoHCAtencao || !reservaHC.publicacaoHCAtencao)
                                    throw std::runtime_error("reserva535 sem destino5024bytes separado");
                                std::printf("prefill_HC_baixo_publicacao_reserva modo=HC_baixo_publicacao_camada3 origem=1 versao=535 zeragem_explicita=sim reserva_pre_Engram=sim faixas=11 controle_bytes_logicos=275056 publicacao_offset=275056 publicacao_bytes=5024 controle_bytes_logicos_agregados=280080 controle_bytes_reservados=280320 reserva_total_bytes_logicos=61228768 reserva_total_bytes=61229312 controle_memset_bytes_por_bloco=280080 controle_D2H_bytes_por_bloco=275056 publicacao_D2H_bytes_por_bloco=5024 copias_D2H_adicionais=1 owner_HOST_bytes=275120 owner_publicacao_HOST_bytes=5056 recibo_HOST_bytes=324640 kernels_adicionais=2 cercas_adicionais=0 selecao=primeiro_NaN_CAS mascara=presenca_epilogo_nao_quietude\n");
                            }
                            if(!observarPublicacao) std::printf("prefill_HC_atencao_reserva modo=HC_atencao_produtores_QSA_camada3 reserva_pre_Engram=sim fora_arena_por_fases=sim alinhamento=256 capacidade_tokens=2048 faixas=11 registro_atencao_bytes=336 tabela_atencao_bytes=688128 tail_offset=3162112 faixa_P0_bytes=3850240 compartilhado_bytes=208 controle_bytes_logicos=275056 controle_bytes_reservados=275200 reserva_total_bytes_logicos=61223744 reserva_total_bytes=61224192 delta_GPU_bytes=689152 owner_HOST_payload_bytes=275056 owner_HOST_metadados_bytes=64 owner_HOST_bytes=275120 recibo_HOST_bytes=324640 copia_HOST_prefixo_bytes=274176 copia_HOST_prefixo_chamadas=1 controle_memset_bytes_por_bloco=275056 controle_D2H_bytes_por_bloco=275056 tabelas_memset_bytes=0 zeragens_adicionais=0 copias_D2H_adicionais=0 cercas_adicionais=0 CAS_novos=0 kernels_novos_p0=68 kernels_novos_fora_escopo=0 kernels_historicos_por_bloco=5 kernels_atencao=1 grade_atencao=16x128 QSA_helper_kernels=194 prefixo507_preservado=sim origem=1 versao=516 operandos_originais=nao_certificados neutralidade=nao_declarada custo_temporal=nao_medido\n");
                        }
                        if(!observarAtencao) std::printf("prefill_produtores_QSA_reserva modo=produtores_QSA_HC_camada3 reserva_pre_Engram=sim fora_arena_por_fases=sim alinhamento=256 capacidade_tokens=%u tabela_HC_bytes_logicos=%zu tabela_HC_bytes_reservados=%llu tabela_norma_bytes_logicos=%zu tabela_norma_bytes_reservados=%llu peso_norma_bytes_logicos=%zu peso_norma_bytes_reservados=%llu tabela_projecao_bytes_logicos=%zu tabela_projecao_bytes_reservados=%llu escala_bytes_logicos=%zu escala_bytes_reservados=%llu tabela_local_bytes_logicos=%zu tabela_local_bytes_reservados=%llu tabela_fontes_bytes_logicos=%zu tabela_fontes_bytes_reservados=%llu registro_projecao_entrada_bytes=%zu tabela_projecao_entrada_bytes_logicos=%llu tabela_projecao_entrada_bytes_reservados=%llu registro_entrada_parcial_bytes=%zu tabela_entrada_parcial_bytes_logicos=%llu tabela_entrada_parcial_bytes_reservados=%llu registro_saida_parcial_bytes=%zu tabela_saida_parcial_bytes_logicos=%llu tabela_saida_parcial_bytes_reservados=%llu controle_bytes_logicos=%zu controle_bytes_reservados=%llu reserva_total_bytes_logicos=%llu reserva_total_bytes=%llu controle_memset_bytes_por_bloco=%zu controle_D2H_bytes_por_bloco=%zu tabelas_memset_bytes=0 zeragens_adicionais=0 copias_D2H_adicionais=0 cercas_adicionais=0 CAS_novos=0 kernels_novos_p0=67 kernels_novos_fora_escopo=0 kernels_historicos_por_bloco=5 kernels_P0=1 kernels_P1=1 kernels_KV=1 kernels_A0=32 kernels_A1=32 camada=3 p=0 M=2048 janela=64 partes=9 tilesPorParte=16 prefixo499_preservado=sim associacao=mesmos_vencedoresCAS_dinamicos capacidades=bindings_fisicos leituras_fora_p0=ausentes fontes_KV=compartilhadas_apos_preparacao operandos_originais=nao_certificados transientes=nao_excluidos neutralidade=nao_declarada custo_temporal=nao_medido\n",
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
                    } else std::printf("prefill_fontes_combinar_QSA modo=fontes_combinar_QSA_HC_camada3 reserva_pre_Engram=sim fora_arena_por_fases=sim alinhamento=256 capacidade_tokens=%u partes_capacidade=9 tilesPorParte=16 janela=64 registro_fontes_bytes=%zu tabela_fontes_bytes_logicos=%zu tabela_fontes_bytes_reservados=%llu tabela_HC_bytes=%llu tabela_norma_bytes=%llu peso_norma_bytes=%llu tabela_projecao_bytes=%llu escala_bytes=%llu tabela_local_bytes=%llu controle_bytes_logicos=%zu controle_bytes_reservados=%llu reserva_total_bytes_logicos=%llu reserva_total_bytes=%llu controle_memset_bytes_por_bloco=%zu controle_D2H_bytes_por_bloco=%zu tabelas_memset_bytes=0 zeragens_adicionais=0 copias_D2H_adicionais=0 cercas_adicionais=0 kernels_diagnosticos_por_bloco=5 lancamentos_novos_fontes=0 combinacoes_observadas_M2048=32 grade=24_por_linhas_janela threads_CTA=256 barreiras_CTA_extras=2_por_CTA_uma_antes_uma_depois scratch_LDS_adicional_bytes=4 varredura_fontes=thread0_sequencial partes_inativas_lidas=nao pares_mp_lp=bits_crus numeradores_gate=classes_inteiras reducoes_FP_diagnosticas=0 pos=pesos_ativos_e8parcelas_LDS denfinal_recalculado=nao primitiva_QSA=inalterada contrato_device_invalido=estado3_saida_CTA_uniforme_sem_trap erro_original_MOE=preservado associacao=mesmos_vencedoresCAS_dinamicos conclusao_global_combinacao=nao_certificada operandos_originais=nao_certificados perturbacao_possivel=sim neutralidade=nao_declarada custo_temporal=nao_medido espera_device_zero=nao_declarada\n",
                        o.prefill_grande,sizeof(moe_grande::RegistroFontesCombinarQSAHCMOE),size_t(o.prefill_grande)*dimensoes_modelo::ATENCAO_CABECAS_Q*sizeof(moe_grande::RegistroFontesCombinarQSAHCMOE),
                        (unsigned long long)bytesTabelaFontes,(unsigned long long)bytesTabelaHC,(unsigned long long)bytesTabelaNorma,
                        (unsigned long long)bytesPeso,(unsigned long long)bytesTabelaProjecao,(unsigned long long)bytesEscala,
                        (unsigned long long)bytesTabelaLocal,sizeof(moe_grande::ControleDiagnosticoFontesCombinarQSAHCMOE),
                        (unsigned long long)bytesControle,(unsigned long long)totalLogico,(unsigned long long)totalReservado,
                        sizeof(moe_grande::ControleDiagnosticoFontesCombinarQSAHCMOE),sizeof(moe_grande::ControleDiagnosticoFontesCombinarQSAHCMOE));
                } else std::printf("prefill_publicacao_local_QSA modo=publicacao_local_QSA_HC_camada3 reserva_pre_Engram=sim fora_arena_por_fases=sim alinhamento=256 capacidade_tokens=%u tabela_HC_bytes_logicos=%zu tabela_HC_bytes_reservados=%llu tabela_norma_bytes_logicos=%zu tabela_norma_bytes_reservados=%llu peso_norma_bytes_logicos=%zu peso_norma_bytes_reservados=%llu tabela_projecao_bytes_logicos=%zu tabela_projecao_bytes_reservados=%llu escala_bytes_logicos=%zu escala_bytes_reservados=%llu registro_local_bytes=%zu tabela_local_bytes_logicos=%zu tabela_local_bytes_reservados=%llu controle_bytes_logicos=%zu controle_bytes_reservados=%llu reserva_total_bytes_logicos=%llu reserva_total_bytes=%llu kernels_diagnosticos_por_bloco=5 lancamentos_novos_publicacao_local=0 combinacoes_observadas_M2048=32 grade=24_por_linhas_janela threads_CTA=256 barreiras_CTA_extras=1_por_CTA varredura_local=thread0_256_BF16 espera_device_zero=nao_declarada zeragens_adicionais=0 tabelas_memset_bytes=0 controle_memset_bytes_por_bloco=%zu copias_D2H_adicionais=0 controle_D2H_bytes_por_bloco=%zu cercas_adicionais=0 primitiva_QSA=inalterada gate_parciais_capturados=nao conclusao_global_combinacao=nao_certificada snapshots_tardio_norma_HC_rota=preservados associacao=mesmos_vencedoresCAS_dinamicos perturbacao_possivel=sim neutralidade=nao_declarada\n",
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
                std::printf("perfil_prefill modo=reserva instrumentado=sim benchmark_producao=nao eventos=486 bytes_driver=opacos_consulta_HIP registros_eventos=desligados coleta_eventos=desligada recibo_explicito=sim tempos=nao_coletados cobertura_temporal=ausente eventos_globais_existentes=preservados\n");
            else if(o.perfil_prefill=="subetapas_amostradas_HOST_E3")
                std::printf("perfil_prefill modo=subetapas_amostradas_HOST_E3 plano=GDN0_QSA3_46 instrumentado=sim benchmark_producao=nao eventos=486 registros_previos_por_bloco=433 registros_cadeia_por_bloco=46 intervalos_esperados_por_bloco=45 etapas_HOST_esperadas=485 subfronteiras_HOST_esperadas=24 internos_por_bloco=42 agregados_por_bloco=3 cobertura=subetapas_GDN0_QSA3_42_internos_3_agregados temporizacao_eventos=habilitada flags_eventos=hipEventDefault eventos_globais_existentes=preservados conclusao_exigida=recibo_MOE coleta=Query_ElapsedTime_apos_cerca_MOE escopo=intervalo_stream_HIP_nao_computacao_ativa NPU_device_ms=ausente DMA_isolada_ms=ausente\n");
            else if(o.perfil_prefill=="etapas_amostradas" || o.perfil_prefill=="etapas_amostradas_HOST_E3")
                std::printf("perfil_prefill modo=etapas_amostradas instrumentado=sim benchmark_producao=nao eventos=486 bytes_driver=opacos_consulta_HIP registros_previos_por_bloco=433 registros_cadeia_por_bloco=53 intervalos_esperados_por_bloco=52 etapas_HOST_esperadas=485 cobertura=recortes_amostrados_52 temporizacao_eventos=habilitada flags_eventos=hipEventDefault eventos_globais_existentes=preservados conclusao_exigida=recibo_MOE coleta=Query_ElapsedTime_apos_cerca_MOE ausentes=Engram_previo,draft,decode,contadores_fisicos,NPU_isolada lacunas_HOST=incluidas transferencias=incluidas_sem_garantia_de_cercamento_fisico\n");
            else if(o.perfil_prefill=="registros_faixa_previa")
                std::printf("perfil_prefill modo=registros_faixa_previa instrumentado=sim benchmark_producao=nao eventos=486 bytes_driver=opacos_consulta_HIP registros_previstos_por_bloco=486 posicionamento=antes_programas_relogio_HOST_e_antecipacao_Engram registros_intercalados=0 evento_final_cadeia_gravado=0 tabela_etapas=desligada coleta_eventos=desligada recibo_explicito=sim cerca_Engram=existente_posterior_nao_libera_pendencia conclusao_exigida=recibo_MOE tempos=nao_coletados cobertura_temporal=ausente eventos_globais_existentes=preservados temporizacao_eventos=desabilitada flags_eventos=hipEventDisableTiming recursos_driver=opacos_nao_equiparados\n");
            else if(o.perfil_prefill=="registros_sem_temporizacao")
                std::printf("perfil_prefill modo=registros_sem_temporizacao instrumentado=sim benchmark_producao=nao eventos=486 bytes_driver=opacos_consulta_HIP registros_previstos_por_bloco=486 tabela_etapas=desligada coleta_eventos=desligada recibo_explicito=sim tempos=nao_coletados cobertura_temporal=ausente eventos_globais_existentes=preservados temporizacao_eventos=desabilitada flags_eventos=hipEventDisableTiming recursos_driver=opacos_nao_equiparados\n");
            else if(o.perfil_prefill=="registros")
                std::printf("perfil_prefill modo=registros instrumentado=sim benchmark_producao=nao eventos=486 bytes_driver=opacos_consulta_HIP registros_previstos_por_bloco=486 tabela_etapas=desligada coleta_eventos=desligada recibo_explicito=sim tempos=nao_coletados cobertura_temporal=ausente eventos_globais_existentes=preservados\n");
            else
                std::printf("perfil_prefill modo=etapas instrumentado=sim benchmark_producao=nao eventos=486 bytes_driver=opacos_consulta_HIP cobertura=rota_externa_48camadas ausentes=Engram_previo,draft,decode,contadores_fisicos,NPU_isolada lacunas_HOST=incluidas transferencias=incluidas_sem_garantia_de_cercamento_fisico\n");
            if((o.perfil_prefill=="etapas_amostradas_HOST_E3" || o.perfil_prefill=="subetapas_amostradas_HOST_E3"))
                std::printf("perfil_HOST_E3 habilitado=1 capacidade_por_bloco=%zu eventos_HIP_adicionais=0 impressao_caminho_quente=nao exportacao=apos_retorno_normal_MOE_e_join_E3 escopo=paredes_HOST_nao_device\n",
                    prefill_grande::TelemetriaHOSTPrefill::CAPACIDADE);
            registrar_memoria_GPU(h,"perfil_prefill_eventos_reais_antes_Engram");
        }
        std::printf("serve reserva_prefill_grande_antes_engram=%llu logits_bytes=%llu maximo=%u\n",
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
            throw std::runtime_error("reserva dos draft-prefill estacionados repetida ou sem capacidade");
        uint32_t estacionaveis=0;
        for(const uint32_t total:totais) {
            const uint32_t blocos=total/capacidade+(total%capacidade ? 1u : 0u);
            estacionaveis=std::max(estacionaveis,blocos ? blocos-1 : 0u);
        }
        const uint32_t bancos=std::min(estacionaveis,limite);
        bytesResiduoDraft=prefill_grande::alinhar_bytes(uint64_t(capacidade)*dimensoes_modelo::HC_LARGURA*sizeof(float));
        for(uint32_t i=0;i<bancos;++i) {
            const auto endereco=mk_alocar(h.s,bytesResiduoDraft);
            if(!endereco) throw std::runtime_error(std::string("banco do draft-prefill estacionado: ")+mk_erro(h.s));
            residuosDraftEstacionado.push_back(endereco);
        }
        std::printf("serve reserva_draft_estacionado_antes_engram=%llu bancos=%u bytes_por_banco=%llu estacionaveis=%u teto=%s drenagem_ao_encher=%s\n",
            (unsigned long long)(bytesResiduoDraft*bancos),bancos,(unsigned long long)bytesResiduoDraft,estacionaveis,
            limite==UINT32_MAX ? "sem" : std::to_string(limite).c_str(),bancos<estacionaveis ? "sim" : "nao");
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
            if(erro!=hipSuccess) std::fprintf(stderr,"prefill evento liberar falhou: %s\n",hipGetErrorString(erro));
        }
        if(carimbosHOST) {
            const auto sincronia=hipDeviceSynchronize();
            const auto erro=sincronia==hipSuccess ? hipHostFree(carimbosHOST) : sincronia;
            if(erro!=hipSuccess) std::fprintf(stderr,"prefill carimbos liberar falhou: %s\n",hipGetErrorString(erro));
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
void preencher_pesos_B_montagem_E3(prefill_grande::npu::PoliticaPrefillE3& politica,const Plano& plano) {
    namespace npu=prefill_grande::npu;
    politica.pesosBImutaveisLista.clear();
    politica.pesosBImutaveis={};

    auto registrar_banco=[&](uint32_t camada,npu::OperadorPrefillE3 op,npu::ProjecaoDensaPrefillE3 proj,
                             const std::string& sufixo,uint64_t n_linhas,uint64_t k_colunas) {
        const auto& divisao=politica.divisoes[size_t(proj)];
        if(!divisao.presente || divisao.canaisGPU<=0 || divisao.canaisGPU>=int(n_linhas))
            throw std::runtime_error("B na montagem E3 sem divisão válida para camada "+std::to_string(camada));
        const std::string nome_binding=prefixo_prefill_grande(camada)+sufixo;
        const auto& peso=plano.bancos.at(plano.exigir(banco_do_binding(nome_binding)));
        if(peso.classe!="peso" || peso.dtype!="I8" ||
           peso.forma!=forma_texto({n_linhas,k_colunas}) ||
           !peso.endereco || peso.endereco%256)
            throw std::runtime_error("B na montagem E3: banco "+nome_binding+
                                     " fora do contrato INT8 (dtype="+peso.dtype+"; MXFP4 recusado na NPU)");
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
        throw std::runtime_error("B na montagem E3: nenhum par (camada, operador) denso selecionado");
    politica.pesosBImutaveis=politica.pesosBImutaveisLista.front();
}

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
    namespace npu=prefill_grande::npu;
    if(o.prefill_NPU.empty()) return nullptr;
    if(!h.dono || !reserva.extrasE3) throw std::runtime_error("prefill_NPU sem dono forte da sessão ou reserva E3");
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
        std::printf("prefill_NPU registro_fontes=%s diretorio=%s\n",o.prefill_NPU_fontes.c_str(),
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
        return "entre requisicoes da sessao aberta so o cabecalho requisicao <total> e aceito";
    static const std::string sintaxe="cabecalho requisicao fora da sintaxe requisicao <total> [reaproveitar=<n> [fnv=<hex>]]";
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
    if(!total || total>=contexto) return "total da requisicao fora de 1 a contexto-1";
    if(!campoReaproveitar.empty()) {
        if(campoReaproveitar.rfind("reaproveitar=",0)!=0 || !decimal(campoReaproveitar.substr(13),reaproveitar))
            return sintaxe;
        if(reaproveitar>=total) return "reaproveitar da requisicao fora de 0 a total-1";
    }
    if(!campoFNV.empty()) {
        const std::string hexa=campoFNV.rfind("fnv=",0)==0 ? campoFNV.substr(4) : std::string{};
        if(hexa.empty() || hexa.size()>16 || hexa.find_first_not_of("0123456789abcdefABCDEF")!=std::string::npos)
            return sintaxe;
        fnv=std::stoull(hexa,nullptr,16);
    }
    if(reaproveitar && campoFNV.empty()) return "reaproveitar maior que zero exige fnv=<hex> dos ids do prefixo";
    if(!reaproveitar && !campoFNV.empty()) return "fnv so com reaproveitar maior que zero";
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
        throw std::runtime_error("texto sem requisição admitida, ou sessão aberta com totais no argv ou sem contexto");
    const bool reaproveitarLote=!bases.empty();               ///< KVPREFIXO pelo lote textual (linha `retomar`)
    const bool reaproveitar=reaproveitarLote || prefixoSessao;  ///< KVPREFIXO ligado (lote ou sessão aberta)
    if(reaproveitarLote && (sessaoAberta || bases.size()!=totais.size() || !executor || bases.front()))
        throw std::runtime_error("prefixo reaproveitado exige uma base por requisição, executor grande e base 0 na primeira");
    if(prefixoSessao && (!sessaoAberta || !executor))
        throw std::runtime_error("prefixo reaproveitado na sessão exige sessão aberta e executor grande");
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
        std::fprintf(stderr,"sessao_aberta requisicao=%zu estado=recusada_na_primeira_linha\n",requisicao);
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
            responder_recusa(protocolo,"troca encerrada pela recusa da primeira linha; feche a entrada");
            continue;
        }
        if(!emRequisicao) {
            // Sessão aberta entre requisições: só o cabeçalho; recusa sem tocar laço, executor nem plug.
            CabecalhoRequisicao cabecalho;
            std::string motivo=ler_cabecalho_requisicao(linha,contexto,cabecalho);
            if(motivo.empty() && cabecalho.reaproveitar) {
                // KVPREFIXO: base e fnv conferidos contra o prefixo guardado antes de qualquer mudança de estado.
                if(!prefixoSessao) motivo="reaproveitamento do KV do prefixo indisponivel nesta troca (reaproveitar=0)";
                else if constexpr (requires { laco.posicao_prefixo_guardado(); laco.fnv_prefixo_guardado(); }) {
                    if(cabecalho.reaproveitar!=uint32_t(laco.posicao_prefixo_guardado()))
                        motivo="reaproveitar="+std::to_string(cabecalho.reaproveitar)+
                               " fora do prefixo guardado ("+std::to_string(laco.posicao_prefixo_guardado())+")";
                    else if(cabecalho.fnv!=laco.fnv_prefixo_guardado())
                        motivo="fnv dos ids do prefixo diferente do prefixo guardado";
                } else {
                    motivo="laco sem reaproveitamento do prefixo";
                }
            }
            if(!motivo.empty()) {
                responder_recusa(protocolo,motivo);
                std::fprintf(stderr,"sessao_aberta requisicao=%zu estado=cabecalho_recusado\n",requisicao);
                std::fflush(stderr);
                continue;
            }
            if(plug) {
                try { plug->abrir_requisicao_sessao(requisicao,cabecalho.total,cabecalho.reaproveitar); }
                catch(const std::invalid_argument& e) {
                    // Só a forma do pedido (capacidade do plano NPU): o plug não mudou nada.
                    responder_recusa(protocolo,e.what());
                    std::fprintf(stderr,"sessao_aberta requisicao=%zu estado=cabecalho_recusado_pelo_plug\n",requisicao);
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
                throw std::runtime_error("protocolo textual fechado");
            std::fprintf(stderr,"sessao_aberta requisicao=%zu total=%u base=%u estado=aberta\n",requisicao,totalSessao,
                         baseSessao);
            std::fflush(stderr);
            continue;
        }
        const bool linhaBloco=linha.rfind("bloco ",0)==0;
        if(terminou) throw std::runtime_error("texto após o último fim do plano textual");
        // KVPREFIXO no lote: a requisição com base > 0 abre pela linha `retomar <base> <fnv hexadecimal>`, antes de
        // qualquer outra; ela não passa pelo laço textual (não é bloco, passo nem fim) e responde `retomado <base>`.
        if(reaproveitarLote && (aguardandoRetomada || linha.rfind("retomar ",0)==0)) {
            unsigned long long base=0,fnv=0;
            char sobra=0;
            if(!aguardandoRetomada || linha.rfind("retomar ",0)!=0 ||
               std::sscanf(linha.c_str(),"retomar %llu %llx %c",&base,&fnv,&sobra)!=2 || base!=baseDe(requisicao))
                throw std::runtime_error("requisição com prefixo reaproveitado exige `retomar "+
                    std::to_string(baseDe(requisicao))+" <fnv>` como primeira linha");
            if constexpr (requires { laco.retomar_prefixo(int32_t{},uint64_t{}); laco.ids_prefixo_guardado(); }) {
                laco.retomar_prefixo(int32_t(base),uint64_t(fnv));
                idsRequisicao=laco.ids_prefixo_guardado();
            } else {
                throw std::runtime_error("laço sem reaproveitamento do prefixo");
            }
            if(std::fprintf(protocolo,"retomado %llu\n",base)<0 || std::fflush(protocolo))
                throw std::runtime_error("protocolo textual fechado");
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
                if(consumidos!=totalPrompt) throw std::runtime_error("fim textual antes de consumir o prompt");
                if(executor) executor->conferir_fim_lote();
                if(plug && sessaoAberta) plug->concluir_requisicao_sessao(requisicao);
                else if(plug && totais.size()==1) plug->conferir_prefixo_consumido();
                else if(plug) {
                    plug->concluir_requisicao_lote(requisicao);
                    if(requisicao+1==totais.size()) plug->conferir_lote_consumido();
                }
            } else if(consumidos<totalPrompt) {
                if(consumidos<prefixo) {
                    if(linha.rfind("bloco ",0)!=0) throw std::runtime_error("prefixo textual exige bloco2048");
                    std::istringstream partes(linha.substr(6));
                    int64_t posicao=-1,token=-1;
                    if(!(partes>>posicao) || posicao!=consumidos)
                        throw std::runtime_error("posição do prefixo textual fora do plano");
                    for(;;) {
                        partes>>std::ws;
                        if(partes.eof()) break;
                        if(!(partes>>token) || token<0 || token>INT32_MAX || ++avancar>linhaPrefixo)
                            throw std::runtime_error("bloco textual inválido");
                        tokensBloco.push_back(token);
                    }
                    if(avancar!=linhaPrefixo)
                        throw std::runtime_error("bloco textual não contém os "+std::to_string(linhaPrefixo)+" tokens do plano");
                    // Nas linhas do M8B o primeiro comando NPU é o do sub-bloco de 2048 na mesma posição; a linha
                    // final de um pedaço pode ter só a cauda (menos de 2048), que fica fora do plano NPU.
                    if(plug && linhaPrefixo>=2048) plug->validar_identidade_bloco(requisicao,2048,posicao);
                    posicaoBloco=posicao;
                } else if(linha.rfind("bloco ",0)==0) {
                    if(!executor || consumidos!=prefixo) throw std::runtime_error("cauda em bloco exige executor externo e prefixo completo");
                    std::istringstream partes(linha.substr(6));
                    int64_t posicao=-1,token=-1;
                    if(!(partes>>posicao) || posicao!=consumidos)
                        throw std::runtime_error("posição da cauda textual fora do plano");
                    for(;;) {
                        partes>>std::ws;
                        if(partes.eof()) break;
                        if(!(partes>>token) || token<0 || token>INT32_MAX || ++avancar>totalPrompt-prefixo)
                            throw std::runtime_error("bloco de cauda textual inválido");
                        tokensBloco.push_back(token);
                    }
                    if(avancar!=totalPrompt-prefixo) throw std::runtime_error("bloco de cauda não contém o resto do prompt");
                    posicaoBloco=posicao;
                } else {
                    const auto pedido=ler_pedido(linha);
                    if(pedido.posicao!=int32_t(consumidos)) throw std::runtime_error("cauda textual fora da ordem");
                    avancar=1;
                }
            } else if(linha.rfind("bloco ",0)==0 && continuacaoGPU) {
                if(!executor) throw std::runtime_error("continuação textual exige executor externo");
                std::istringstream partes(linha.substr(6));
                int64_t posicao=-1,token=-1;
                uint32_t tokens=0;
                if(!(partes>>posicao) || posicao<int64_t(totalPrompt))
                    throw std::runtime_error("continuação textual antes do fim do prompt");
                for(;;) {
                    partes>>std::ws;
                    if(partes.eof()) break;
                    if(!(partes>>token) || token<0 || token>INT32_MAX || ++tokens>=2048)
                        throw std::runtime_error("continuação textual inválida ou com M2048 (fora do plano NPU)");
                }
                if(!tokens) throw std::runtime_error("continuação textual sem tokens");
            } else if(linha.rfind("bloco ",0)==0 || linha.rfind("forcar ",0)==0) {
                throw std::runtime_error("geração textual exige passo ou mtp, sem novo prompt/replay forçado");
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
                throw std::runtime_error("laço sem reaproveitamento do prefixo");
            }
        }
        /**
         * Trata a recusa do laço na primeira linha: na sessão, desfaz a requisição; fora dela, encerra a troca.
         * @return void
         * @throws std::runtime_error recusa depois da retomada do prefixo (o laço já abriu a requisição)
         */
        const auto recusaDoLaco=[&] {
            if(retomadaNestaLinha)
                throw std::runtime_error("recusa do laço depois da retomada do prefixo guardado");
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
                throw std::runtime_error("protocolo textual fechado");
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
            if(std::fprintf(stderr,"carimbo_condutor requisicao=%zu tipo=%s consumidos_antes=%u depois_do_prompt=%u chegada_HOST_ns=%llu resposta_HOST_ns=%llu volta_HOST_ns=%llu escopo=resposta_0_sem_carimbo_do_laco\n",
                    requisicao,tipo,consumidos,linhaDepoisDoPrompt ? linhasDepoisDoPrompt+1 : 0u,
                    (unsigned long long)chegadaLinha,(unsigned long long)respostaLinha,
                    (unsigned long long)instante_HOST_ns())<0)
                throw std::runtime_error("carimbo do condutor não publicável");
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
                throw std::runtime_error("laço sem reaproveitamento do prefixo");
            }
        }
        if(linha=="fim") {
            linhasDepoisDoPrompt=0;
            idsRequisicao.clear();
            if(sessaoAberta) {
                std::fprintf(stderr,"sessao_aberta requisicao=%zu total=%u base=%u estado=concluida\n",requisicao,
                             totalSessao,baseSessao);
                std::fflush(stderr);
                emRequisicao=false;totalSessao=0;baseSessao=0;fnvSessao=0;consumidos=0;++requisicao;
            } else {
                if(++requisicao==totais.size()) terminou=true;
                consumidos=baseDe(requisicao);
                aguardandoRetomada=consumidos>0;
                if(reaproveitarLote && !terminou && !consumidos) {
                    if constexpr (requires { laco.invalidar_prefixo(); }) laco.invalidar_prefixo();
                    else throw std::runtime_error("laço sem reaproveitamento do prefixo");
                }
            }
        }
    }
    if(!entrada.eof() || entrada.bad() || (sessaoAberta ? emRequisicao : (!terminou && !recusada)))
        throw std::runtime_error("EOF textual sem o último fim confirmado ou leitura inválida");
    if(sessaoAberta) {
        if(plug) plug->conferir_sessao_consumida();
        std::fprintf(stderr,"sessao_aberta requisicoes=%zu estado=encerrada_pelo_EOF\n",requisicao);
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
            if(!vivo || !l.bytes) throw std::runtime_error("estado do prefixo guardado sem endereço: "+l.nome);
            const uint64_t bytes=prefill_grande::alinhar_bytes(l.bytes);
            const uint64_t banco=mk_alocar(h.s,bytes);
            if(!banco) throw std::runtime_error("banco do prefixo guardado "+l.nome+": "+mk_erro(h.s));
            copias_.push_back({vivo,banco,l.bytes,l.nome});
            bytesBanco_+=bytes;
        }
        if(copias_.empty() || !caches) throw std::runtime_error("prefixo guardado sem estados de recorrência ou sem caches QSA no alvo");
        std::printf("serve reserva_prefixo_guardado_antes_engram=%llu estados=%zu caches_QSA_fora=%zu\n",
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
        if(!guardado_) throw std::runtime_error("restauração do prefixo sem banco guardado");
        HIPW(hipDeviceSynchronize());
        for(const auto& c:copias_)
            HIPW(hipMemcpyAsync(reinterpret_cast<void*>(c.vivo),reinterpret_cast<const void*>(c.banco),size_t(c.bytes),
                                hipMemcpyDeviceToDevice,nullptr));
        HIPW(hipDeviceSynchronize());
    }
};

/**
 * Executa MTP sobre quatro capturas fixas, com pesos únicos e estado target compartilhado M1/M4.
 * @param h dono HOST dos recursos e da fronteira E3
 * @param o receita admitida antes da criação dos recursos
 * @param plano pesos reais carregados
 * @param cfg configuração do checkpoint
 * @param protocolo transporte de respostas do chamador
 * @return int zero após fechamento comprovado
 * @throws std::exception erro de admissão, execução, protocolo ou fechamento
 * @llmdoc O publicador só recebe aliases conferidos de buffers do verify. Temporários nunca são compartilhados
 *   pelo nome entre target/draft. O nível quente é único e alocado depois de todos os demais bancos; a conta usa
 *   memória física medida; na DLL, a linha MEMORIA_TROCA etapa=motor_apos_nivel_quente registra o dxcore local e
 *   não local com todas as reservas da troca feitas. Capturas só começam após as tabelas publicadas pelo LacoServeMTP e pelos adaptadores do
 *   re-draft, e acontecem todas antes do pronto (fora do replay histórico A16, que captura no primeiro uso).
 *   Com cabeça draft inteira, formas de re-draft e sem perfil amostrado, o decode MTP vai em lote
 *   (LoteDecodeMTPHIP, linha `serve decode_mtp modo=lote`); o lote pendente é concluído depois do protocolo.
 *   FALHA-E3-DPU: uma exceção do laço (ou da conclusão do lote decode) sai antes na linha `FALHA-SERVE-HOST`
 *   (relatar_falha_serve_HOST) e só então desenrola até a FronteiraLotePrefill.
 */
int servir_mtp(Host& h,const Opcoes& o,const Plano& plano,const json::Valor& cfg,std::FILE* protocolo) {
    struct Programa {
        std::vector<Ligacao> ls;
        std::vector<char> raw;
        std::vector<VinculoGPU> vs;
        std::vector<uint64_t> end;
    };
    auto carregar=[&](const std::string& programa,const std::string& manifesto) {
        Programa p;const auto man=ler_manifesto(manifesto);
        p.raw=ler_mkg1(programa,man.size());p.ls=ligar_programa(plano,man);
        p.end.resize(p.ls.size());p.vs.resize(p.ls.size());return p;
    };
    Programa p1=carregar(o.programa,o.manifesto),p4=carregar(o.programa_mtp,o.manifesto_mtp),
             referenciaDraft=carregar(o.programa_draft,o.manifesto_draft),
             pd=o.draft_cabeca=="podada" ? carregar(o.programa_draft_sem_cabeca,o.manifesto_draft_sem_cabeca) : std::move(referenciaDraft),
             pp=carregar(o.programa_publicar,o.manifesto_publicar);
    if(o.draft_cabeca=="podada") {
        for(const auto& l:pd.ls) if(l.categoria=="peso" && l.nome.rfind("global.lm_head.",0)==0)
            throw std::runtime_error("programa draft podado ainda contém bancos da cabeça completa");
        size_t estadosPreservados=0;
        for(const auto& l:referenciaDraft.ls) if(l.categoria=="estado") {
            const auto par=std::find_if(pd.ls.begin(),pd.ls.end(),[&](const Ligacao& d){return d.nome==l.nome;});
            if(par==pd.ls.end() || par->categoria!="estado" || par->tipo!=l.tipo ||
               par->elementos!=l.elementos || par->bytes!=l.bytes || par->imutavel!=l.imutavel ||
               par->proprio!=l.proprio)
                throw std::runtime_error("draft sem cabeça não preserva estado da referência: "+l.nome);
            ++estadosPreservados;
        }
        // @llmdoc O conjunto completo inclui scratch MoE; os quatro caches QSA são conferidos separadamente após alocar.
        if(!estadosPreservados || estadosPreservados!=size_t(std::count_if(pd.ls.begin(),pd.ls.end(),
            [](const Ligacao& l){return l.categoria=="estado";})))
            throw std::runtime_error("draft sem cabeça não preserva o conjunto completo de estados");
    }
    // draft-passo-m1x3 (opcional): as três passadas do draft num programa, estados aliasados aos do draft M1 abaixo.
    std::unique_ptr<Programa> pd3;
    if(!o.programa_draft3.empty()) pd3=std::make_unique<Programa>(carregar(o.programa_draft3,o.manifesto_draft3));
    // REDRAFT-FUNDIDO (opcional): draft-passo-m1x3-r<k>, o re-draft M=k e os três drafts num lançamento, k = 1..3.
    std::map<uint32_t,Programa> pd3Redraft;
    if(!o.programa_draft3_redraft.empty()) for(uint32_t k=1;k<=3;++k) {
        const auto base=std::filesystem::path(o.programa_draft3_redraft)/("draft-passo-m1x3-r"+std::to_string(k));
        pd3Redraft.emplace(k,carregar(base.string()+".mkg1",base.string()+".tsv"));
    }
    const auto b1=achar_buffers_serve(p1.ls,1),b4=achar_buffers_serve(p4.ls,4);
    std::map<uint32_t,Programa> programasRedraft;
    if(!o.redraft_diretorio.empty()) {
        const uint32_t maximo=o.prefill_grande ? 8 : 3;
        std::vector<uint32_t> formas;
        for(uint32_t m=1;m<=maximo;++m) formas.push_back(m);
        formas.insert(formas.end(),o.draft_prefill_formas.begin(),o.draft_prefill_formas.end());
        // As formas largas (draft_prefill_formas) seguem o mesmo caminho das M1..M8: estados aliasados aos do draft
        // M1, adaptador AdaptadorDraftPrefillHIP e captura antecipada; só o planejador do bloco as usa.
        for(const auto m:formas) {
            const auto base=std::filesystem::path(o.redraft_diretorio)/("redraft-m"+std::to_string(m));
            programasRedraft.emplace(m,carregar(base.string()+".mkg1",base.string()+".tsv"));
        }
    }
    std::map<uint32_t,Programa> prefills;
    std::vector<Programa*> alvos{&p1,&p4};
    if(!o.prefill_grande) for(const auto& [m,arquivo]:o.programas_prefill) {
        auto [it,inserido]=prefills.emplace(m,carregar(arquivo,o.manifestos_prefill.at(m)));
        if(!inserido) throw std::runtime_error("forma de prefill repetida");
        const auto b=achar_buffers_serve(it->second.ls);
        if(b.M!=m || cap_do_programa(it->second.ls)!=cap_do_programa(p1.ls) ||
           !b.engram() || b.slots_engram()!=b1.slots_engram() || b.estados.size()!=b1.estados.size())
            throw std::runtime_error("forma prefill incompatível com target MTP");
        for(const auto* e:b.estados) {
            const auto par=std::find_if(b1.estados.begin(),b1.estados.end(),[&](const Ligacao* l){ return l->nome==e->nome; });
            if(par==b1.estados.end() || (*par)->tipo!=e->tipo || (*par)->elementos!=e->elementos ||
               (*par)->bytes!=e->bytes || (*par)->imutavel!=e->imutavel)
                throw std::runtime_error("estado prefill/MTP divergente: "+e->nome);
        }
        alvos.push_back(&it->second);
    }
    if(!b1.engram() || !b4.engram() || b1.slots_engram()!=b4.slots_engram())
        throw std::runtime_error("MTP exige Engram completo e mesmo S nas duas formas target");
    const uint64_t S=b1.slots_engram();
    if(o.quente_linhas && o.quente_linhas!=S) throw std::runtime_error("quente_linhas diferente do programa MTP");
    const int32_t cap=int32_t(cap_resolvido(o,p1.ls));
    if(cap<8 || cap_do_programa(p4.ls)!=cap) throw std::runtime_error("CAP M1/M4 incompatível");
    // Todo estado target M4 deve ter exatamente o mesmo dtype e número de elementos no M1, e vice-versa.
    std::map<std::string,const Ligacao*> estados1,estados4;
    for(const auto& l:p1.ls) if(l.categoria=="estado") estados1.emplace(l.nome,&l);
    for(const auto& l:p4.ls) if(l.categoria=="estado") estados4.emplace(l.nome,&l);
    if(estados1.size()!=estados4.size()) throw std::runtime_error("conjunto de estados target M1/M4 diferente");
    for(const auto& [nome,l]:estados1) {
        const auto it=estados4.find(nome);
        if(it==estados4.end() || it->second->tipo!=l->tipo || it->second->elementos!=l->elementos)
            throw std::runtime_error("estado target incompatível: "+nome);
    }
    struct Estado { uint64_t endereco,elementos;uint32_t tipo; };
    std::map<std::string,Estado> estados;
    uint64_t bytes_proprios=0;
    auto alocar=[&](Programa& p,bool alvo) {
        for(const auto& l:p.ls) {
            if(l.nome=="global.engram.nivel_quente") continue;
            uint64_t endereco=0;
            if(!l.proprio) endereco=plano.bancos.at(size_t(l.banco_plano)).endereco;
            else if(alvo && l.categoria=="estado" && estados.count(l.nome)) endereco=estados.at(l.nome).endereco;
            else {
                const uint64_t bytes=(l.bytes+255)/256*256;
                endereco=mk_alocar(h.s,bytes);
                if(!endereco) throw std::runtime_error("alocação MTP "+l.nome+": "+mk_erro(h.s));
                HIPW(hipMemset(reinterpret_cast<void*>(endereco),0,size_t(bytes)));bytes_proprios+=bytes;
                if(alvo && l.categoria=="estado") estados.emplace(l.nome,Estado{endereco,l.elementos,l.tipo});
            }
            if(!endereco) throw std::runtime_error("binding MTP sem banco: "+l.nome);
            p.end[l.buffer]=endereco;p.vs[l.buffer]={endereco,l.elementos,l.tipo,l.imutavel?1u:0u};
        }
    };
    for(auto* p:alvos) alocar(*p,true);
    alocar(pd,false);
    if(o.draft_cabeca=="podada") {
        std::printf("draft sem_cabeca_vinculada caches_QSA=4 estados_totais=%zu bancos_proprios=sim\n",
            size_t(std::count_if(pd.ls.begin(),pd.ls.end(),[](const Ligacao& l){return l.categoria=="estado";})));
        std::fflush(stdout);
    }
    for(auto& [m,p]:programasRedraft) {
        (void)m;
        uint32_t estadosCompartilhados=0;
        for(const auto& l:p.ls) {
            uint64_t endereco=0;
            if(l.categoria=="estado") {
                const auto par=std::find_if(pd.ls.begin(),pd.ls.end(),[&](const Ligacao& d){return d.nome==l.nome;});
                if(par==pd.ls.end() || par->categoria!="estado" || par->tipo!=l.tipo ||
                   par->elementos!=l.elementos || par->bytes!=l.bytes || par->imutavel!=l.imutavel)
                    throw std::runtime_error("estado redraft sem par exato no draft M1: "+l.nome);
                endereco=pd.end.at(par->buffer);++estadosCompartilhados;
            } else if(!l.proprio) endereco=plano.bancos.at(size_t(l.banco_plano)).endereco;
            else {
                const auto bytes=prefill_grande::alinhar_bytes(l.bytes);
                endereco=mk_alocar(h.s,bytes);
                if(!endereco) throw std::runtime_error("alocação redraft "+l.nome+": "+mk_erro(h.s));
                HIPW(hipMemset(reinterpret_cast<void*>(endereco),0,size_t(bytes)));bytes_proprios+=bytes;
            }
            if(!endereco) throw std::runtime_error("binding redraft sem banco: "+l.nome);
            p.end[l.buffer]=endereco;p.vs[l.buffer]={endereco,l.elementos,l.tipo,l.imutavel?1u:0u};
        }
        if(estadosCompartilhados!=4) throw std::runtime_error("redraft não compartilha exatamente quatro caches QSA");
    }
    // Drafts unidos: todo estado (os quatro caches QSA e o TRAB do MoE) é o mesmo banco do draft M1; entradas e
    // temporários são próprios; pesos vêm do plano de carga.
    if(pd3) {
        size_t estadosCompartilhados=0;
        for(const auto& l:pd3->ls) {
            uint64_t endereco=0;
            if(l.categoria=="estado") {
                const auto par=std::find_if(pd.ls.begin(),pd.ls.end(),[&](const Ligacao& d){return d.nome==l.nome;});
                if(par==pd.ls.end() || par->categoria!="estado" || par->tipo!=l.tipo ||
                   par->elementos!=l.elementos || par->bytes!=l.bytes || par->imutavel!=l.imutavel)
                    throw std::runtime_error("estado dos drafts unidos sem par exato no draft M1: "+l.nome);
                endereco=pd.end.at(par->buffer);++estadosCompartilhados;
            } else if(!l.proprio) endereco=plano.bancos.at(size_t(l.banco_plano)).endereco;
            else {
                const auto bytes=prefill_grande::alinhar_bytes(l.bytes);
                endereco=mk_alocar(h.s,bytes);
                if(!endereco) throw std::runtime_error("alocação dos drafts unidos "+l.nome+": "+mk_erro(h.s));
                HIPW(hipMemset(reinterpret_cast<void*>(endereco),0,size_t(bytes)));bytes_proprios+=bytes;
            }
            if(!endereco) throw std::runtime_error("binding dos drafts unidos sem banco: "+l.nome);
            pd3->end[l.buffer]=endereco;pd3->vs[l.buffer]={endereco,l.elementos,l.tipo,l.imutavel?1u:0u};
        }
        if(estadosCompartilhados!=size_t(std::count_if(pd.ls.begin(),pd.ls.end(),
                                                         [](const Ligacao& l){return l.categoria=="estado";})))
            throw std::runtime_error("drafts unidos não compartilham o conjunto de estados do draft M1");
    }
    // REDRAFT-FUNDIDO: como os drafts unidos (estados do draft M1, pesos do plano, entradas e temporários próprios),
    // menos o resíduo do re-draft e o hidden da âncora, que são as linhas 0..k−1 e k do hidden do verify (o mesmo
    // endereço de onde o re-draft avulso e os drafts unidos copiam hoje, intacto até o verify seguinte): dois bindings
    // readonly sem cópia.
    if(!pd3Redraft.empty()) {
        const auto hv=std::find_if(p4.ls.begin(),p4.ls.end(),[](const Ligacao& l) {
            return l.nome=="global.hyper_connection_mixer.hyper_input";
        });
        if(hv==p4.ls.end() || hv->tipo!=1 || hv->elementos!=4ull*REDRAFT_LARGURA_HIDDEN)
            throw std::runtime_error("verify sem o hidden F32[4,10240] que o re-draft fundido lê");
        const uint64_t hiddenVerify=p4.end.at(hv->buffer);
        const uint64_t bytesLinha=uint64_t(REDRAFT_LARGURA_HIDDEN)*sizeof(float);
        // CABECA-PODADA-DRAFT: os bancos global.draft.cabeca_podada.{peso,escala,mapa} dos -r<k> são os do
        // draft-passo-m1x3 (mesmo nome, categoria, tipo e N), preenchidos uma vez na carga e, com draft_selecao_texto,
        // na cauda de cada requisição: o lançamento fundido usa a mesma cópia compacta que os drafts unidos avulsos.
        const auto podadaPd3=[&](const std::string& nome)->const Ligacao* {
            if(!pd3) return nullptr;
            const auto it=std::find_if(pd3->ls.begin(),pd3->ls.end(),[&](const Ligacao& d){return d.nome==nome;});
            return it==pd3->ls.end() ? nullptr : &*it;
        };
        const size_t podadosPd3=size_t(podadaPd3("global.draft.cabeca_podada.peso")!=nullptr)+
            size_t(podadaPd3("global.draft.cabeca_podada.escala")!=nullptr)+size_t(podadaPd3("global.draft.cabeca_podada.mapa")!=nullptr);
        for(auto& [k,p]:pd3Redraft) {
            size_t estadosCompartilhados=0,linhasVerify=0,podados=0;
            for(const auto& l:p.ls) {
                uint64_t endereco=0;
                if(l.categoria=="estado") {
                    const auto par=std::find_if(pd.ls.begin(),pd.ls.end(),[&](const Ligacao& d){return d.nome==l.nome;});
                    if(par==pd.ls.end() || par->categoria!="estado" || par->tipo!=l.tipo ||
                       par->elementos!=l.elementos || par->bytes!=l.bytes || par->imutavel!=l.imutavel)
                        throw std::runtime_error("estado dos drafts unidos com re-draft sem par exato no draft M1: "+l.nome);
                    endereco=pd.end.at(par->buffer);++estadosCompartilhados;
                } else if(l.nome.rfind("global.draft.cabeca_podada.",0)==0) {
                    const Ligacao* par=podadaPd3(l.nome);
                    if(!par || par->categoria!=l.categoria || par->tipo!=l.tipo || par->elementos!=l.elementos ||
                       par->bytes!=l.bytes || par->imutavel!=l.imutavel)
                        throw std::runtime_error("cabeça podada dos drafts unidos com re-draft sem par exato no draft-passo-m1x3: "+l.nome);
                    endereco=pd3->end.at(par->buffer);++podados;
                } else if(l.nome=="global.redraft.hyper_input" || l.nome=="global.hyper_connection_mixer.hyper_input") {
                    const bool residuo=l.nome=="global.redraft.hyper_input";
                    if(l.categoria!="entrada" || !l.imutavel || l.tipo!=1 ||
                       l.elementos!=(residuo ? uint64_t(k) : 1ull)*REDRAFT_LARGURA_HIDDEN)
                        throw std::runtime_error("binding de linha do verify fora do contrato: "+l.nome);
                    endereco=hiddenVerify+(residuo ? 0 : uint64_t(k)*bytesLinha);++linhasVerify;
                } else if(!l.proprio) endereco=plano.bancos.at(size_t(l.banco_plano)).endereco;
                else {
                    const auto bytes=prefill_grande::alinhar_bytes(l.bytes);
                    endereco=mk_alocar(h.s,bytes);
                    if(!endereco) throw std::runtime_error("alocação dos drafts unidos com re-draft "+l.nome+": "+mk_erro(h.s));
                    HIPW(hipMemset(reinterpret_cast<void*>(endereco),0,size_t(bytes)));bytes_proprios+=bytes;
                }
                if(!endereco) throw std::runtime_error("binding dos drafts unidos com re-draft sem banco: "+l.nome);
                p.end[l.buffer]=endereco;p.vs[l.buffer]={endereco,l.elementos,l.tipo,l.imutavel?1u:0u};
            }
            if(linhasVerify!=2 || estadosCompartilhados!=size_t(std::count_if(pd.ls.begin(),pd.ls.end(),
                                                                [](const Ligacao& l){return l.categoria=="estado";})))
                throw std::runtime_error("drafts unidos com re-draft sem as linhas do verify ou sem os estados do draft M1");
            if(podados!=podadosPd3 || (podados && podados!=3))
                throw std::runtime_error("drafts unidos com re-draft e draft-passo-m1x3 com cabeças diferentes (inteira x podada): regerar os -r<k> sobre o programa podado");
        }
    }
    // O publicador não aloca nenhum estado/temporário: uma view do verify, com dtype/shape exatos.
    uint32_t bonus_publicacao=UINT32_MAX;
    for(const auto& l:pp.ls) {
        const auto it=std::find_if(p4.ls.begin(),p4.ls.end(),[&](const Ligacao& v){return v.nome==l.nome;});
        if(it==p4.ls.end() || it->tipo!=l.tipo || it->elementos!=l.elementos || l.categoria=="peso")
            throw std::runtime_error("publicador sem buffer compatível do verify: "+l.nome);
        const uint64_t endereco=p4.end[it->buffer];
        if(!endereco) throw std::runtime_error("publicador aponta para buffer não alocado: "+l.nome);
        pp.end[l.buffer]=endereco;pp.vs[l.buffer]={endereco,l.elementos,l.tipo,l.imutavel?1u:0u};
        if(l.nome=="mtp.num_bonus") bonus_publicacao=l.buffer;
    }
    if(bonus_publicacao==UINT32_MAX) throw std::runtime_error("publicador sem mtp.num_bonus");
    size_t zeros_bytes=0;
    for(const auto* p:{&p1,&p4,&pd,&pp}) for(const auto& l:p->ls) if(l.categoria=="estado")
        zeros_bytes=std::max<size_t>(zeros_bytes,size_t((l.bytes+255)/256*256));
    const void* zeros=zeros_bytes ? reinterpret_cast<const void*>(h.copiar(nullptr,zeros_bytes)) : nullptr;
    HIPW(hipDeviceSynchronize());
    ReservaPrefillGrandeHIP reservaGrande(h,o);
    const auto plugE3=criar_plug_prefill_E3(h,o,plano,reservaGrande);
    // Com prefill_M8B=sim em linha única não há bloco intermediário para estacionar (o draft da parte M8B, quando a
    // linha tem resto, é concluído antes do resto, que reusa a arena). Com prefill_pedaco_M8B cada pedaço que não é o
    // último estaciona o seu draft num banco de capacidade_tokens_prefill linhas, como os blocos de 2048 da B3, até o
    // teto prefill_estacionamento_bancos.
    // Na sessão aberta o tamanho do prompt só chega no cabeçalho: os bancos cobrem o maior prompt admissível
    // (contexto − 1), até o mesmo teto, reservados uma vez e reusados por todas as requisições da sessão.
    if(o.prefill_grande && texto_interativo(o) &&
       (!o.prefill_M8B_maximo || o.prefill_pedaco_M8B))
        reservaGrande.reservar_residuos_draft(h,o.prefill_sessao_aberta ? std::vector<uint32_t>{o.contexto-1} :
            o.prefill_prompt_tokens,capacidade_tokens_prefill(o),o.prefill_estacionamento_bancos);
    const bool usarDraftBloco=o.prefill_grande && !o.redraft_diretorio.empty();
    ReservaDraftPrefillBlocoHIP reservaDraftBloco;
    if(usarDraftBloco)
        reservaDraftBloco.reservar(h.s,capacidade_tokens_prefill(o),LoteDraftPrefillHIP::segmentos_lote(
            capacidade_tokens_prefill(o),reservaGrande.residuosDraftEstacionado.size()));
    // KVPREFIXO: banco do prefixo guardado, antes do Engram, só com o reaproveitamento ligado (lista ou sessão).
    std::unique_ptr<GuardaPrefixoHIP> guardaPrefixo;
    if(prefixo_reaproveitado_ligado(o)) guardaPrefixo=std::make_unique<GuardaPrefixoHIP>(h,p1.ls,p1.end);
    std::unique_ptr<CabecaDraftHIP> cabecaDraft;
    if(o.draft_cabeca=="podada") {
        const auto alocarCompacto=[&](uint64_t bytes) {
            const auto alinhados=prefill_grande::alinhar_bytes(bytes);
            const auto endereco=mk_alocar(h.s,alinhados);
            if(!endereco) throw std::runtime_error(std::string("banco compacto draft: ")+mk_erro(h.s));
            bytes_proprios+=alinhados;return endereco;
        };
        cabecaDraft=std::make_unique<CabecaDraftHIP>(o.draft_selecao,alocarCompacto,o.prefill_blocos);
        const auto& peso=plano.bancos.at(plano.exigir("global.lm_head.peso"));
        const auto& escala=plano.bancos.at(plano.exigir("global.lm_head.escala"));
        if(peso.dtype!="I8" || peso.forma!=forma_texto({dimensoes_modelo::VOCABULARIO,dimensoes_modelo::OCULTO}) ||
           peso.bytes<uint64_t(dimensoes_modelo::VOCABULARIO)*dimensoes_modelo::OCULTO ||
           escala.dtype!="F32_ESCALA" || escala.forma!=forma_texto({dimensoes_modelo::VOCABULARIO}) ||
           escala.bytes<uint64_t(dimensoes_modelo::VOCABULARIO)*4)
            throw std::runtime_error("bancos completos da cabeça draft fora do contrato INT8 por canal");
        try { cabecaDraft->preparar_com_pesos(peso.endereco,escala.endereco); }
        catch(...) {
            std::fprintf(stderr,"draft preparo falhou pendente=%u sessao_preservada=sim\n",
                cabecaDraft->tem_trabalho_pendente()?1u:0u);
            throw;
        }
        std::printf("draft cabeca=podada tokens=32768 SHA256=%s alvo_cabeca=inteira manifesto_registro=%s\n",
            cabecaDraft->SHA256_selecao().c_str(),
            o.draft_selecao_manifesto.empty() ? "-" : o.draft_selecao_manifesto.c_str());std::fflush(stdout);
    }
    // CABECA-PODADA-DRAFT: draft-passo-m1x3 com a cabeça dos três drafts na cópia compacta de N linhas (CORPO 61 nas
    // faixas 448/384 e ARGMAX de PARTES parciais com o ID original; N = 32768, 36992, 49152, 65536 ou 69760). Os três
    // bancos são entradas próprias do programa, já alocadas e zeradas no laço dos drafts unidos; recebem aqui o mapa e
    // as linhas/escalas copiadas bit a bit da lm_head completa (sem requantizar), sem releitura nem conferência. Com draft_selecao_texto=sim (N = 36992 ou 69760), as CAUDA_TEXTO = 4224 linhas
    // depois da seleção de N − 4224 (32768 ou 65536, borda de faixa) são a cauda guiada pelo texto: na carga, cópias do
    // maior ID da seleção; em cada requisição, refeitas por cabecaTexto no primeiro mtp
    // (LacoServeMTP::registrar_cabeca_texto).
    std::function<void(const std::vector<int32_t>&)> cabecaTexto;
    if(pd3) {
        const auto ligacao3=[&](const char* nome)->const Ligacao* {
            const auto it=std::find_if(pd3->ls.begin(),pd3->ls.end(),[&](const Ligacao& l){return l.nome==nome;});
            return it==pd3->ls.end() ? nullptr : &*it;
        };
        const Ligacao* pesoPodado=ligacao3("global.draft.cabeca_podada.peso");
        const Ligacao* escalaPodada=ligacao3("global.draft.cabeca_podada.escala");
        const Ligacao* mapaPodado=ligacao3("global.draft.cabeca_podada.mapa");
        const bool podada3=pesoPodado || escalaPodada || mapaPodado;
        if(podada3!=!o.draft_selecao.empty())
            throw std::runtime_error("draft-passo-m1x3 com cabeça podada exige draft_selecao, e draft_selecao exige o programa podado");
        if(podada3) {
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
            const auto selecao=carregar_selecao_cabeca_draft(o.draft_selecao,o.draft_selecao_texto ? N-CAUDA_TEXTO : N);
            const auto& peso=plano.bancos.at(plano.exigir("global.lm_head.peso"));
            const auto& escala=plano.bancos.at(plano.exigir("global.lm_head.escala"));
            if(peso.dtype!="I8" || peso.forma!=forma_texto({dimensoes_modelo::VOCABULARIO,dimensoes_modelo::OCULTO}) ||
               peso.bytes<uint64_t(dimensoes_modelo::VOCABULARIO)*dimensoes_modelo::OCULTO ||
               escala.dtype!="F32_ESCALA" || escala.forma!=forma_texto({dimensoes_modelo::VOCABULARIO}) ||
               escala.bytes<uint64_t(dimensoes_modelo::VOCABULARIO)*4)
                throw std::runtime_error("bancos completos da cabeça draft fora do contrato INT8 por canal");
            const uint64_t pesoDestino=pd3->end.at(pesoPodado->buffer),escalaDestino=pd3->end.at(escalaPodada->buffer),
                           mapaDestino=pd3->end.at(mapaPodado->buffer);
            const uint64_t divergencias=mk_alocar(h.s,256);
            if(!divergencias) throw std::runtime_error(std::string("contadores da cabeça podada: ")+mk_erro(h.s));
            bytes_proprios+=256;
            const uint64_t pesoCompleto=peso.endereco,escalaCompleta=escala.endereco;
            // Janela de J = 32768 linhas a partir de `primeira` (preparar_pesos de cabeca_podada.h copia exatamente J
            // linhas pelo mapa): com janelas em 0, J, ... e a última em N − J, toda linha é copiada; a sobreposição
            // regrava os mesmos bytes. Espera o fim; a cópia não é relida nem conferida.
            const auto compactar=[=](uint64_t primeira) {
                HIPW(hipDeviceSynchronize());
                const auto* mapa=reinterpret_cast<const int32_t*>(mapaDestino)+primeira;
                hipLaunchKernelGGL(::megakernel::draft_podado::preparar_pesos,dim3(80),dim3(256),0,nullptr,
                    reinterpret_cast<const uint8_t*>(pesoCompleto),reinterpret_cast<const float*>(escalaCompleta),mapa,
                    reinterpret_cast<uint8_t*>(pesoDestino)+primeira*dimensoes_modelo::OCULTO,
                    reinterpret_cast<float*>(escalaDestino)+primeira);
                HIPW(hipGetLastError());
                HIPW(hipDeviceSynchronize());
            };
            std::vector<int32_t> mapa(selecao.ids);
            mapa.resize(N,selecao.ids.back());
            HIPW(hipMemcpy(reinterpret_cast<void*>(mapaDestino),mapa.data(),N*4,hipMemcpyHostToDevice));
            for(uint64_t b=0;b<N;b+=J) compactar(std::min(b,N-J));
            std::printf("draft cabeca=podada3 tokens=%llu faixas=%llu selecao=%zu cauda_texto=%llu SHA256=%s alvo_cabeca=inteira manifesto_registro=%s\n",
                (unsigned long long)N,(unsigned long long)partes,selecao.ids.size(),(unsigned long long)(N-selecao.ids.size()),
                selecao.SHA256.c_str(),o.draft_selecao_manifesto.empty() ? "-" : o.draft_selecao_manifesto.c_str());
            std::fflush(stdout);
            if(o.draft_selecao_texto) {
                constexpr int64_t VOCABULARIO_LOGICO=248077;
                const std::vector<int32_t> base(selecao.ids);
                cabecaTexto=montar_cauda_texto_podada({pesoCompleto,escalaCompleta,pesoDestino,escalaDestino,mapaDestino,
                                                       divergencias},base,N-base.size(),base.size(),VOCABULARIO_LOGICO,
                                                      false);
            }
        }
    }
    uint64_t minimo_engram=std::max<uint64_t>(64,uint64_t(o.prefill_grande)*ENGRAM_CABECAS);
    for(const auto& [m,p]:prefills) { (void)p;minimo_engram=std::max(minimo_engram,uint64_t(m)*ENGRAM_CABECAS); }
    // Memória com KV, arena e bancos já reservados, logo antes da sondagem do nível quente: sem esta fronteira, uma
    // recusa da sondagem não deixa nenhuma medida entre a reserva dos bancos e a falha.
    marcar_memoria_troca("motor_antes_nivel_quente");
    const auto conta=engram::dimensionar_nivel_quente(2ull<<30,S,minimo_engram);
    const uint64_t quente_end=mk_alocar(h.s,(conta.bytes+255)/256*256);
    if(!quente_end) throw std::runtime_error(std::string("nível quente MTP: ")+mk_erro(h.s));
    HIPW(hipMemset(reinterpret_cast<void*>(quente_end),0,size_t((conta.bytes+255)/256*256)));
    for(auto* p:alvos) for(const auto& l:p->ls) if(l.nome=="global.engram.nivel_quente") {
        p->end[l.buffer]=quente_end;p->vs[l.buffer]={quente_end,l.elementos,l.tipo,1};
    }
    const engram::TabelaPLE tabela(o.pesos);
    engram::NivelQuente quente(S,tabela.linhas(),reinterpret_cast<uint8_t*>(quente_end),1,true);
    const auto livre_apos_nivel=registrar_memoria_GPU(h,"MTP_apos_NivelQuente");
    // MEMORIA262K: dxcore local e não local com todas as reservas da troca feitas (KV, arena, bancos, nível quente),
    // antes da prontidão; só sincroniza e consulta, como as demais fronteiras MEMORIA_TROCA.
    marcar_memoria_troca("motor_apos_nivel_quente");
    if(livre_apos_nivel<(2ull<<30)) {
        const auto sondado=engram::sondar_memoria_livre(2ull<<30,2ull<<30);
        std::printf("MEMORIA reserva_sondada_bytes=%llu criterio=alocabilidade_nao_residencia\n",(unsigned long long)sondado);
        std::fflush(stdout);
    }
    const float escala=tabela.escala();
    for(auto* p:alvos) for(const auto& l:p->ls) if(l.nome=="global.engram.escala")
        mk(mk_escrever(h.s,p->end[l.buffer],&escala,4),h.s,"escala Engram MTP");
    const int64_t vocab=cfg["vocab_size"].inteiro(),eos=cfg["eos_token_id"].inteiro();
    constexpr bool conferirZeragem=false;
    ExecutorHIP e1(h,p1.raw,p1.vs,p1.ls,p1.end,&tabela,&quente,eos,o.modo_serve,zeros,zeros_bytes,conferirZeragem),
                e4(h,p4.raw,p4.vs,p4.ls,p4.end,&tabela,&quente,eos,o.modo_serve,zeros,zeros_bytes,conferirZeragem),
                ed(h,pd.raw,pd.vs,pd.ls,pd.end,nullptr,nullptr,eos,o.modo_serve,zeros,zeros_bytes,conferirZeragem),
                ep(h,pp.raw,pp.vs,pp.ls,pp.end,nullptr,nullptr,eos,o.modo_serve,zeros,zeros_bytes,conferirZeragem);
    if(cabecaDraft) {
        const auto exigirEntradaCabeca=[&](const char* nome,uint32_t tipo,uint64_t elementos) {
            const auto it=std::find_if(pd.ls.begin(),pd.ls.end(),[&](const Ligacao& l){return l.nome==nome;});
            if(it==pd.ls.end() || it->tipo!=tipo || it->elementos!=elementos || it->categoria=="peso")
                throw std::runtime_error(std::string("binding da cabeça draft externa incompatível: ")+nome);
            return pd.end.at(it->buffer);
        };
        const auto ativacao=exigirEntradaCabeca("global.draft.d1.mtp.hyper_connection_mixer.mix.saida",2,
                                                dimensoes_modelo::OCULTO);
        const auto saida=exigirEntradaCabeca("global.draft.d1",4,1);
        ed.configurar_cabeca_draft([&,ativacao,saida] {
            try { return cabecaDraft->executar(ativacao,saida); }
            catch(...) {
                std::fprintf(stderr,"draft cabeca falhou pendente=%u sessao_preservada=sim\n",
                    cabecaDraft->tem_trabalho_pendente()?1u:0u);
                throw;
            }
        });
    }
    e4.configurar_publicacao(ep,bonus_publicacao);
    if(o.series) e1.imprimir_passos="target_m1";  // prefill e transições M1 do laço MTP
    if(!o.despejo.empty()) {
        e1.pedir_despejo(o.despejo+"/m1",o.despejar,o.despejo_de,o.despejo_ate);
        e4.pedir_despejo(o.despejo+"/m4",o.despejar,o.despejo_de,o.despejo_ate);
    }
    LacoServeMTP laco(p1.ls,e1,p4.ls,e4,pd.ls,ed,int32_t(o.contexto),cap,vocab,eos);
    std::unique_ptr<ExecutorHIP> ed3;
    if(pd3) {
        ed3=std::make_unique<ExecutorHIP>(h,pd3->raw,pd3->vs,pd3->ls,pd3->end,nullptr,nullptr,eos,o.modo_serve,zeros,zeros_bytes,
                                          conferirZeragem);
        laco.registrar_drafts_unidos(pd3->ls,*ed3);
    }
    if(cabecaTexto) laco.registrar_cabeca_texto(cabecaTexto);
    std::map<uint32_t,std::unique_ptr<ExecutorHIP>> executoresPrefixo;
    std::map<uint32_t,std::unique_ptr<AdaptadorDraftPrefillHIP<ExecutorHIP>>> adaptadoresPrefill;
    std::map<uint32_t,std::unique_ptr<AdaptadorRedraftMTP<ExecutorHIP>>> adaptadoresRedraft;
    std::map<uint32_t,ExecutorDraftPrefillMTP*> vistasPrefill;
    std::map<uint32_t,ExecutorRedraftMTP*> vistasRedraft;
    PaginasQSA paginasDraft;paginasDraft.preparar(int32_t(o.contexto));
    const auto tabelaDraft=paginasDraft.tabela_programa((uint64_t(o.contexto)+15)/16,int32_t(o.contexto)-1);
    for(auto& [m,p]:programasRedraft) {
        auto executor=std::make_unique<ExecutorHIP>(h,p.raw,p.vs,p.ls,p.end,nullptr,nullptr,eos,o.modo_serve,zeros,zeros_bytes,
                                                    conferirZeragem);
        auto* dispositivo=executor.get();
        executoresPrefixo.emplace(m,std::move(executor));
        if(m<=3) {
            auto adaptador=std::make_unique<AdaptadorRedraftMTP<ExecutorHIP>>(p.ls,*dispositivo,m,tabelaDraft,vocab);
            vistasRedraft.emplace(m,adaptador.get());adaptadoresRedraft.emplace(m,std::move(adaptador));
        }
        if(o.prefill_grande) {
            auto adaptador=std::make_unique<AdaptadorDraftPrefillHIP<ExecutorHIP>>(p.ls,*dispositivo,p.end,pd.ls,pd.end,m,tabelaDraft,vocab);
            vistasPrefill.emplace(m,adaptador.get());adaptadoresPrefill.emplace(m,std::move(adaptador));
        }
    }
    if(!vistasRedraft.empty()) laco.registrar_redraft(vistasRedraft);
    std::map<uint32_t,std::unique_ptr<ExecutorHIP>> executoresUnidosRedraft;
    for(auto& [k,p]:pd3Redraft) {
        auto ex=std::make_unique<ExecutorHIP>(h,p.raw,p.vs,p.ls,p.end,nullptr,nullptr,eos,o.modo_serve,zeros,zeros_bytes,
                                              conferirZeragem);
        laco.registrar_drafts_unidos_redraft(k,p.ls,*ex);
        executoresUnidosRedraft.emplace(k,std::move(ex));
    }
    std::unique_ptr<ExecutorPrefillGrandeHIP> executorGrande;
    std::unique_ptr<LoteDraftPrefillHIP> loteDraft;
    std::unique_ptr<ExecutorDraftPrefillBlocoHIP> draftBloco;  ///< DRAFT-PREFILL-BLOCO, vivo durante o laço
    if(o.prefill_grande) {
        const bool carimbosGpuEfetivo=(h.perfilPrefill!=nullptr);
        executorGrande=std::make_unique<ExecutorPrefillGrandeHIP>(plano,p1.ls,p1.end,tabela,quente,
            reservaGrande.arena,reservaGrande.bytes,o.prefill_grande,o.contexto,o.prefill_blocos,o.prefill_blocos,
            reinterpret_cast<float*>(reservaGrande.logits),reservaGrande.inicio,reservaGrande.fim,eos,o.prefill_CPU,
            o.prefill_CPU_modo=="serial" ? soma_cpu::ModoCalculoNgram::SERIAL_CHAMADOR : soma_cpu::ModoCalculoNgram::WORKER_ANTECIPADO,
            h.perfilPrefill,reinterpret_cast<moe_grande::ControleDiagnosticoMOE*>(reservaGrande.diagnosticoRota),
            true,  // paredes HOST por fase (perfil_HOST_E3) em todo bloco: alimentam engram_espera_ms do servidor
            reservaGrande.reservaHC,h.donoHCAtencao.get(),h.donoPublicacaoHCAtencao.get());
        if(carimbosGpuEfetivo)
            executorGrande->configurar_carimbos(reservaGrande.eventoCarimbo,reservaGrande.carimbosHOST,
                reservaGrande.carimbosDispositivo,reservaGrande.nsPorTiqueGPU);
        executorGrande->registrar_plug_E3(plugE3.get());
        if(o.prefill_M8B_maximo) executorGrande->configurar_M8B(o.prefill_M8B_maximo);
        executorGrande->configurar_tokens_fixados(reservaGrande.tokensFixados,capacidade_tokens_prefill(o));
        {
            ControlesGDN controlesLigacao;
            controlesLigacao.preparar(p1.ls,1,cap_do_programa(p1.ls));
            executorGrande->preparar_ligacao_reaproveitada(controlesLigacao,tabelaDraft);
        }
        if(!o.despejo.empty()) executorGrande->configurar_despejo(o.despejo+"/prefill_grande",o.despejar,o.despejo_de,o.despejo_ate);
        if(!o.despejo_residuo_prefill.empty()) executorGrande->configurar_despejo_residuo(o.despejo_residuo_prefill);
        laco.registrar_prefill_grande(*executorGrande,vistasPrefill);
        if(!reservaGrande.residuosDraftEstacionado.empty())
            laco.registrar_residuos_draft_estacionado(reservaGrande.residuosDraftEstacionado,reservaGrande.bytesResiduoDraft);
        if(guardaPrefixo) laco.registrar_guarda_prefixo(*guardaPrefixo);
        loteDraft=std::make_unique<LoteDraftPrefillHIP>(h,o.prefill_grande,LoteDraftPrefillHIP::segmentos_lote(
            capacidade_tokens_prefill(o),reservaGrande.residuosDraftEstacionado.size()));
        laco.registrar_lote_draft_prefill(*loteDraft);
        std::printf("serve draft_prefill modo=lote\n");
        if(usarDraftBloco) {
            const auto& redraft1=programasRedraft.at(1);
            draftBloco=std::make_unique<ExecutorDraftPrefillBlocoHIP>(
                resolver_draft_prefill_bloco(redraft1.ls,redraft1.end,plano.gdn_mxfp4_modo==5 || plano.gdn_mxfp4_modo==6),
                reservaDraftBloco.orcamento,reservaDraftBloco.arena,reservaDraftBloco.orcamento.bytes,
                reservaDraftBloco.inicio,reservaDraftBloco.fim,
                reservaDraftBloco.stagingTokens,reservaDraftBloco.stagingAnteriores);
            laco.registrar_draft_prefill_bloco(*draftBloco);
            std::printf("serve draft_prefill caminho=bloco linhas=%u blocos=%u\n",
                reservaDraftBloco.orcamento.linhas,reservaDraftBloco.orcamento.blocos);
        }
        std::fflush(stdout);
    }
    // Decode MTP em lote (drafts encadeados, verify com a publicação, re-draft adiado). A cabeça draft externa, o
    // perfil395 amostrado e o diagnóstico MOE exigem o executar síncrono, e sem as formas de re-draft não há lote do
    // passo: nesses casos o decode segue síncrono por lançamento, por configuração.
    const bool decodeEmLote=!cabecaDraft && !vistasRedraft.empty();
    std::unique_ptr<LoteDecodeMTPHIP> loteDecode;
    if(decodeEmLote) {
        loteDecode=std::make_unique<LoteDecodeMTPHIP>(h);
        laco.registrar_lote_decode(*loteDecode);
    }
    std::printf("serve decode_mtp modo=%s drafts_unidos=%d\n",decodeEmLote ? "lote" : "sincrono",decodeEmLote && ed3 ? 1 : 0);
    std::fflush(stdout);
    std::map<uint32_t,std::unique_ptr<ExecutorHIP>> executores_prefill;
    for(auto& [m,p]:prefills) {
        auto ex=std::make_unique<ExecutorHIP>(h,p.raw,p.vs,p.ls,p.end,&tabela,&quente,eos,o.modo_serve,zeros,zeros_bytes,
                                              conferirZeragem);
        if(o.series) ex->imprimir_passos="prefill_m"+std::to_string(m);
        if(!o.despejo.empty()) ex->pedir_despejo(o.despejo+"/prefill_m"+std::to_string(m),o.despejar,o.despejo_de,o.despejo_ate);
        laco.registrar_prefill(p.ls,*ex);
        executores_prefill.emplace(m,std::move(ex));
    }
    // Captura antecipada: todas as formas do serve capturam aqui, fora da primeira requisição.
    if(o.gdn_mxfp4 || plano.mtp_moe_mxfp4)
        throw std::runtime_error("gdn_mxfp4/mtp_moe_mxfp4 no modo MTP exige serve_lote");
    {
        laco.publicar_tabelas();
        const auto c0=std::chrono::steady_clock::now();
        size_t capturas=0;
        for(auto* ex:{&e1,&e4,&ed,&ep}) { ex->capturar();++capturas; }
        if(ed3) { ed3->capturar();++capturas; }
        for(auto& [k,ex]:executoresUnidosRedraft) { (void)k;ex->capturar();++capturas; }
        for(auto& [m,ex]:executoresPrefixo) { (void)m;ex->capturar();++capturas; }
        for(auto& [m,ex]:executores_prefill) { (void)m;ex->capturar();++capturas; }
        std::printf("serve MTP capturas_antecipadas=%zu tempo=%.1fms\n",capturas,
                    std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-c0).count());
        std::fflush(stdout);
    }
    std::printf("serve MTP pronto k=3 prefill_formas=%zu prefill_grande=%u redraft_formas=%zu cabeca_draft=%s proprios_sem_quente=%llu %s cap=%d\n",prefills.size(),
                o.prefill_grande,programasRedraft.size(),o.draft_cabeca.c_str(),(unsigned long long)bytes_proprios,conta.resumo().c_str(),cap);
    std::fflush(stdout);
    std::ifstream arquivo_pedidos;
    std::istringstream protocoloCongelado(o.protocoloPrefill);
    std::istream* entrada=&std::cin;
    if(!o.prefill_lote.empty() || o.prefill_total_tokens || o.prefill_NPU_tokens) entrada=&protocoloCongelado;
    else if(!o.pedidos.empty()) {
        arquivo_pedidos.open(o.pedidos);
        if(!arquivo_pedidos) throw std::runtime_error("arquivo de pedidos ilegível: "+o.pedidos);
        entrada=&arquivo_pedidos;
    }
    FronteiraLotePrefill fronteiraTexto(texto_interativo(o) ? &h.donoE3 : nullptr);
    // FALHA-E3-DPU: a causa sai no stderr antes de o desenrolar chegar ao destrutor de fronteiraTexto, que espera o
    // dono E3 com prazo (relatar_falha_serve_HOST), e fica registrada nela para o relato do prazo esgotado; o laço, a
    // ordem e o relançamento da exceção são os mesmos.
    const auto n=[&] {
        try {
            const auto contagem=texto_interativo(o) ?
                rodar_serve_texto(laco,*entrada,protocolo,o.prefill_prompt_tokens,o.prefill_continuacao_GPU,
                                  executorGrande.get(),plugE3.get(),o.prefill_sessao_aberta,o.contexto,
                                  o.prefill_prefixo_reaproveitado,o.prefill_prefixo_sessao) :
                laco.rodar(*entrada,protocolo);
            laco.concluir_lote_decode();
            return contagem;
        } catch(...) {
            relatar_falha_serve_HOST(texto_interativo(o) ? "texto" : "rodar",std::current_exception());
            fronteiraTexto.registrar_falha(std::current_exception());
            throw;
        }
    }();
    if(!entrada->eof() || entrada->bad()) throw std::runtime_error("falha de leitura do protocolo MTP");
    h.trocaRecusada=n.recusada;
    concluir_E3_HOST(h);
    std::printf("RESULTADO serve_mtp ok entradas_comprometidas=%llu requisicoes=%llu\n",
                (unsigned long long)n.passos,(unsigned long long)n.requisicoes);
    const char* nomes[]={"target_m1","verify_m4","draft_m1","publicar_ple"};size_t i=0;
    for(const auto* ex:{&e1,&e4,&ed,&ep}) {
        std::printf("MTP %s lancamentos=%llu captura=%.3fms hipEvent %s | parede %s\n",nomes[i++],
                    (unsigned long long)ex->lancamentos,ex->captura_ms,ex->ms.resumo("ms").c_str(),ex->parede.resumo("ms").c_str());
    }
    // Drafts unidos só lançam no lote (enfileirar_execucao não alimenta as séries): a contagem prova o uso da forma.
    if(ed3) std::printf("MTP drafts_unidos lancamentos=%llu captura=%.3fms\n",(unsigned long long)ed3->lancamentos,ed3->captura_ms);
    for(const auto& [k,ex]:executoresUnidosRedraft)
        std::printf("MTP drafts_unidos_redraft k=%u lancamentos=%llu captura=%.3fms\n",k,(unsigned long long)ex->lancamentos,
                    ex->captura_ms);
    // Prefixos M1..M3: re-draft avulso e janelas do draft-prefill juntos (o mesmo executor serve aos dois).
    for(const auto& [m,ex]:executoresPrefixo)
        if(m<=3) std::printf("MTP prefixo m=%u lancamentos=%llu\n",m,(unsigned long long)ex->lancamentos);
    if(o.series) {
        i=0;
        for(const auto* ex:{&e1,&e4,&ed,&ep}) imprimir_series(nomes[i++],*ex);
        for(const auto& [m,ex]:executores_prefill) imprimir_series(("prefill_m"+std::to_string(m)).c_str(),*ex);
    }
    return 0;
}

#include "servir_lote_justaposto.h"

/**
 * modo=serve depois da carga: liga o programa, abre o Engram e atende o protocolo até o fim do stdin.
 *
 * @param h host (sessão, bancos de peso carregados)
 * @param o opções
 * @param plano plano com os bancos de peso
 * @param cfg text_config (vocabulário e EOS do n-gram)
 * @param protocolo fluxo do protocolo (separar_protocolo)
 * @return int 0 = fim do stdin
 * @throws std::runtime_error: os do ligar_programa, achar_buffers_serve, Engram, LacoServe e ExecutorHIP
 * @llmdoc O nível quente usa o banco do vínculo, alocado por último pelo ligar_bancos com o S do programa (que tem de
 *   caber em (memória livre − 2 GiB) / 160), nunca abaixo de 16·M; o CAP da GDN é o do programa; a escala F32 é o BF16 exato da tabela. As linhas de
 *   diagnóstico vão para o stderr (o descritor 1 já é ele). O modo do programa estático (o.modo_serve) vai para o
 *   ExecutorHIP, que o aplica na captura do primeiro passo. Todos os bancos privados das formas, os estados
 *   compartilhados e a origem zerada já estão alocados antes da conta do nível quente. O consumo real do driver
 *   é observado pelo dimensionamento, sem substituir bytes reais por uma reserva nominal dos manifestos.
 *   No controle comum GPU/NPU e na intervenção E3 legada do serve simples, uma
 *   parede steady_clock abrange o primeiro atendimento até o retorno do último
 *   bloco do prompt, inclusive entreblocos. Carga/montagem ficam antes; os15M1
 *   seguintes ficam depois. Não há soma de tempos. Lote com despejos seletivos
 *   declara tomada funcional, não clean; o controle A/B215 continua sem despejos.
 *   Com serve_lote=<N>, o serve MTP em lote justaposto (servir_mtp_lote, servir_lote_justaposto.h).
 */
int servir(Host& h,const Opcoes& o,const Plano& plano,const json::Valor& cfg,std::FILE* protocolo) {
    if(o.serve_lote) return servir_mtp_lote(h,o,plano,cfg,protocolo);
    if(!o.programa_mtp.empty()) return servir_mtp(h,o,plano,cfg,protocolo);
    const auto man=ler_manifesto(o.manifesto);
    const auto mkg1=ler_mkg1(o.programa,man.size());
    const auto ls=ligar_programa(plano,man);
    const BuffersServe bs=achar_buffers_serve(ls);
    if(bs.M!=1) throw std::runtime_error("programa principal do serve exige a forma decode M1");
    const uint32_t cap=cap_resolvido(o,ls);
    // O gather Engram do MKG1 lê o nível quente inteiro com a quantidade fixada na emissão (S·160 do manifesto, gerador
    // --engram-slots) e a admissão exige quantidade = elementos do vínculo: o S é o do programa, conferido contra a
    // memória livre − 2 GiB pela mesma conta (dimensionar_nivel_quente recusa S acima dela).
    const uint64_t s_programa=bs.engram() ? bs.slots_engram() : 0;
    if(o.quente_linhas && s_programa && o.quente_linhas!=s_programa)
        throw std::runtime_error("quente_linhas="+std::to_string(o.quente_linhas)+" diferente do S do programa ("+
                                 std::to_string(s_programa)+"); gere o programa com --engram-slots");
    // Origem zerada do zerar da abertura (cópia device→device, ExecutorHIP::zerar): do tamanho do maior estado, alocada
    // antes do nível quente para entrar na conta da memória livre dele.
    size_t zeros_bytes=0;
    for(const auto* e:bs.estados) zeros_bytes=std::max<size_t>(zeros_bytes,size_t((e->bytes+255)/256*256));
    const void* zeros=zeros_bytes ? reinterpret_cast<const void*>(h.copiar(nullptr,zeros_bytes)) : nullptr;
    HIPW(hipDeviceSynchronize());
    std::map<uint32_t,std::pair<std::vector<char>,std::vector<Ligacao>>> prefills_reservados;
    uint64_t reserva_prefill=0,minimo_engram=uint64_t(ENGRAM_CABECAS)*bs.M;
    if(!o.prefill_grande) for(const auto& [m,arquivo]:o.programas_prefill) {
        const auto manifesto=ler_manifesto(o.manifestos_prefill.at(m));
        auto programa=ler_mkg1(arquivo,manifesto.size());
        auto ligacoes=ligar_programa(plano,manifesto);
        const auto b=achar_buffers_serve(ligacoes);
        if(b.M!=m || b.slots_engram()!=s_programa || b.engram()!=bs.engram() ||
           cap_resolvido(o,ligacoes)!=cap || b.estados.size()!=bs.estados.size())
            throw std::runtime_error("forma prefill incompatível antes da reserva");
        std::map<std::string,bool> nomes_estados;
        for(const auto* e:b.estados) {
            const auto it=std::find_if(bs.estados.begin(),bs.estados.end(),[&](const Ligacao* l){return l->nome==e->nome;});
            if(it==bs.estados.end() || !nomes_estados.emplace(e->nome,true).second || (*it)->tipo!=e->tipo ||
               (*it)->elementos!=e->elementos || (*it)->bytes!=e->bytes || (*it)->imutavel!=e->imutavel)
                throw std::runtime_error("estado de prefill incompatível: "+e->nome);
        }
        // Estados já são os bancos do decode; reserva só das entradas/temporários privados, sem duplicar KV/GDN.
        for(const auto& l:ligacoes) if(l.proprio && l.categoria!="estado" && l.nome!="global.engram.nivel_quente") {
            if(l.bytes>UINT64_MAX-255 || reserva_prefill>UINT64_MAX-((l.bytes+255)/256*256))
                throw std::runtime_error("reserva do prefill excede U64");
            reserva_prefill+=(l.bytes+255)/256*256;
        }
        minimo_engram=std::max(minimo_engram,uint64_t(m)*ENGRAM_CABECAS);
        prefills_reservados.emplace(m,std::make_pair(std::move(programa),std::move(ligacoes)));
    }
    std::printf("serve reserva_prefill_antes_engram=%llu estados_compartilhados=%zu S_solicitado=%llu\n",
                (unsigned long long)reserva_prefill,bs.estados.size(),(unsigned long long)s_programa);
    std::vector<VinculoGPU> vs;std::vector<uint64_t> enderecos;
    engram::ContaNivelQuente conta;
    uint64_t proprios=ligar_bancos(h,plano,ls,vs,enderecos,bs.engram_quente,s_programa ? s_programa : o.quente_linhas,
                                   minimo_engram,&conta,nullptr,0,bs.engram());
    struct FormaPrefill {
        std::vector<char> programa;
        std::vector<Ligacao> ligacoes;
        std::vector<VinculoGPU> vinculos;
        std::vector<uint64_t> enderecos;
        std::unique_ptr<ExecutorHIP> executor;
        std::unique_ptr<LacoServe> laco;
        uint64_t bytes_proprios=0;
    };
    std::map<std::string,std::pair<Ligacao,uint64_t>> estados;
    for(const auto* e:bs.estados)
        if(!estados.emplace(e->nome,std::make_pair(*e,enderecos[e->buffer])).second)
            throw std::runtime_error("estado repetido: "+e->nome);
    std::map<uint32_t,std::unique_ptr<FormaPrefill>> formas;
    uint64_t prefill_alocado=0;
    for(auto& [m,reservado]:prefills_reservados) {
        auto f=std::make_unique<FormaPrefill>();
        f->programa=std::move(reservado.first);
        f->ligacoes=std::move(reservado.second);
        const auto b=achar_buffers_serve(f->ligacoes);
        f->bytes_proprios=ligar_bancos(h,plano,f->ligacoes,f->vinculos,f->enderecos,b.engram_quente,0,0,nullptr,
                                       &estados,0,b.engram());
        prefill_alocado+=f->bytes_proprios;
        formas.emplace(m,std::move(f));
    }
    if(prefill_alocado!=reserva_prefill) throw std::runtime_error("bancos privados do prefill diferem do inventário");
    ReservaPrefillGrandeHIP reservaGrande(h,o);
    const auto plugE3=criar_plug_prefill_E3(h,o,plano,reservaGrande);
    if(o.prefill_grande) minimo_engram=std::max(minimo_engram,uint64_t(o.prefill_grande)*ENGRAM_CABECAS);
    if(bs.engram()) {
        registrar_memoria_GPU(h,"M1_antes_dimensionar_Engram");
        conta=engram::dimensionar_nivel_quente(2ull<<30,s_programa ? s_programa : o.quente_linhas,minimo_engram);
        registrar_memoria_GPU(h,"M1_apos_dimensionar_Engram");
        proprios+=ligar_nivel_quente(h,*bs.engram_quente,conta,vs,enderecos);
        const uint64_t endereco_quente=enderecos[bs.engram_quente->buffer];
        for(auto& [m,f]:formas) {
            (void)m;
            const auto b=achar_buffers_serve(f->ligacoes);
            f->enderecos[b.engram_quente->buffer]=endereco_quente;
            f->vinculos[b.engram_quente->buffer]={endereco_quente,conta.bytes,b.engram_quente->tipo,
                                                b.engram_quente->imutavel ? 1u : 0u};
            std::printf("serve alias_engram M=%u endereco=%llu bytes=%llu estados_compartilhados=%zu\n",m,
                        (unsigned long long)endereco_quente,(unsigned long long)conta.bytes,estados.size());
        }
    }
    const int64_t vocab=cfg["vocab_size"].inteiro(),eos=cfg["eos_token_id"].inteiro();
    std::unique_ptr<engram::TabelaPLE> tabela;
    std::unique_ptr<engram::NivelQuente> quente;
    if(bs.engram()) {
        tabela=std::make_unique<engram::TabelaPLE>(o.pesos);
        registrar_memoria_GPU(h,"M1_antes_construir_NivelQuente");
        std::printf("MEMORIA host_antes_NivelQuente %s\n",memoria_host().c_str());std::fflush(stdout);
        quente=std::make_unique<engram::NivelQuente>(conta.linhas,tabela->linhas(),
                                                     reinterpret_cast<uint8_t*>(enderecos[bs.engram_quente->buffer]),
                                                     1,true);
        const uint64_t livre_apos_nivel=registrar_memoria_GPU(h,"M1_apos_construir_NivelQuente");
        std::printf("MEMORIA host_apos_NivelQuente %s\n",memoria_host().c_str());std::fflush(stdout);
        if(livre_apos_nivel<(2ull<<30)) {
            const uint64_t sondado=engram::sondar_memoria_livre(2ull<<30,2ull<<30);
            std::printf("MEMORIA reserva_sondada_bytes=%llu criterio=alocabilidade_nao_residencia\n",(unsigned long long)sondado);
            registrar_memoria_GPU(h,"M1_apos_sondar_reserva");
        }
        const float escala=tabela->escala();
        mk(mk_escrever(h.s,enderecos[bs.engram_escala->buffer],&escala,4),h.s,"mk_escrever(escala do Engram)");
    }
    size_t livre=0,total=0;HIPW(hipMemGetInfo(&livre,&total));
    std::printf("serve programa_bytes=%zu buffers=%zu proprios=%.3fGB controles_gdn=%zu comprimentos=%zu tabelas_qsa=%zu estados=%zu "
                "engram=%s slots=%llu vocabulario=%lld eos_ple=%lld contexto=%u cap=%u memoria_livre=%.2fGiB %s\n",
                mkg1.size(),ls.size(),proprios/1e9,size_t(std::count_if(ls.begin(),ls.end(),[](const Ligacao& l){ return termina_com(l.nome,".controle"); })),
                bs.comprimentos.size(),bs.tabelas.size(),bs.estados.size(),bs.engram() ? "sim" : "nao",
                (unsigned long long)conta.linhas,(long long)vocab,(long long)eos,o.contexto,cap,livre/1073741824.0,
                memoria_host().c_str());
    std::fflush(stdout);
    std::string diretorio_despejo=o.despejo;
    if((!o.pedidos.empty() || !o.prefill_lote.empty()) && !o.despejo.empty()) {
        if(std::filesystem::exists(o.despejo))
            throw std::runtime_error("diretório de despejo da prova já existe: "+o.despejo);
        diretorio_despejo=(std::filesystem::path(o.despejo)/"requisicao-0000").string();
    }
    ExecutorHIP ex(h,mkg1,vs,ls,enderecos,tabela.get(),quente.get(),eos,o.modo_serve,zeros,zeros_bytes);
    if(o.series) ex.imprimir_passos="m1";
    if(!o.despejo.empty()) {
        const size_t n=ex.pedir_despejo(diretorio_despejo,o.despejar,o.despejo_de,o.despejo_ate);
        if(!o.prefill_lote.empty()) {
            const int32_t total=int32_t(o.casosPrefillLote.front().tokens);
            ex.selecionar_faixa_despejo(total,total+14);
        }
        std::printf("despejo dir=%s buffers=%zu posicoes=%d-%d\n",diretorio_despejo.c_str(),n,o.despejo_de,o.despejo_ate);
        std::fflush(stdout);
    }
    LacoServe laco(ls,ex,int32_t(o.contexto),int32_t(cap),vocab,eos);
    laco.configurar_gdn_mxfp4(o.gdn_mxfp4!=0);
    if(o.gdn_mxfp4 && (!o.prefill_grande || !o.programas_prefill.empty() || !o.pedidos.empty() || !o.prefill_lote.empty()))
        throw std::runtime_error("gdn_mxfp4=sim no serve sem MTP exige prefill_grande sem programas_prefill, pedidos nem prefill_lote");
    std::unique_ptr<ExecutorPrefillGrandeHIP> executorGrande;
    if(o.prefill_grande) {
        if(!tabela || !quente) throw std::runtime_error("prefill grande exige Engram real da sessão");
        executorGrande=std::make_unique<ExecutorPrefillGrandeHIP>(plano,ls,enderecos,*tabela,*quente,
            reservaGrande.arena,reservaGrande.bytes,o.prefill_grande,o.contexto,o.prefill_blocos,o.prefill_blocos,
            reinterpret_cast<float*>(reservaGrande.logits),reservaGrande.inicio,reservaGrande.fim,eos,o.prefill_CPU,
            o.prefill_CPU_modo=="serial" ? soma_cpu::ModoCalculoNgram::SERIAL_CHAMADOR : soma_cpu::ModoCalculoNgram::WORKER_ANTECIPADO,
            h.perfilPrefill,reinterpret_cast<moe_grande::ControleDiagnosticoMOE*>(reservaGrande.diagnosticoRota),
            (o.perfil_prefill=="etapas_amostradas_HOST_E3" || o.perfil_prefill=="subetapas_amostradas_HOST_E3"),
            reservaGrande.reservaHC,h.donoHCAtencao.get(),h.donoPublicacaoHCAtencao.get());
        executorGrande->registrar_plug_E3(plugE3.get());
        if(o.prefill_M8B_maximo) executorGrande->configurar_M8B(o.prefill_M8B_maximo);
        executorGrande->configurar_tokens_fixados(reservaGrande.tokensFixados,capacidade_tokens_prefill(o));
        if(!o.despejo.empty()) {
            executorGrande->configurar_despejo(o.despejo+"/prefill_grande",o.despejar,o.despejo_de,o.despejo_ate);
            if(!o.prefill_lote.empty()) executorGrande->selecionar_logits_finais_lote(o.casosPrefillLote.front().tokens);
        }
        if(!o.despejo_residuo_prefill.empty()) executorGrande->configurar_despejo_residuo(o.despejo_residuo_prefill);
        laco.registrar_prefill_grande(*executorGrande);
        laco.configurar_gdn_mxfp4(o.gdn_mxfp4!=0);
        std::printf("serve rota_prefill=estatica_externa capacidade=%u CPU_logico=%u grade=%u\n",
            o.prefill_grande,o.prefill_CPU,o.prefill_blocos);std::fflush(stdout);
    }
    const FronteiraLotePrefill fronteiraLote((!o.prefill_lote.empty() || !o.prefill_prompt_tokens.empty()) ? &h.donoE3 : nullptr);
    if(o.programas_prefill.empty() && o.pedidos.empty() && o.prefill_lote.empty()) {
        const auto n=!o.prefill_prompt_tokens.empty() ?
            rodar_serve_texto(laco,std::cin,protocolo,o.prefill_prompt_tokens,false,executorGrande.get(),plugE3.get()) :
            laco.rodar(std::cin,protocolo);
        h.trocaRecusada=n.recusada;
        concluir_E3_HOST(h);
        std::printf("RESULTADO serve ok passos=%llu requisicoes=%llu lancamentos=%llu engram_faltas=%llu engram_acertos=%llu "
                    "despejados=%llu captura=%.1fms tempo_hipEvent %s | parede_replay %s | sobra_replay %s | engram %s | "
                    "escritas %s | leitura_argmax %s | passo_host %s\n",(unsigned long long)n.passos,
                    (unsigned long long)n.requisicoes,(unsigned long long)ex.lancamentos,(unsigned long long)ex.faltas,
                    (unsigned long long)ex.acertos,(unsigned long long)ex.despejados,ex.captura_ms,ex.ms.resumo("ms").c_str(),
                    ex.parede.resumo("ms").c_str(),ex.sobra_replay.resumo("ms").c_str(),ex.engram.resumo("ms").c_str(),
                    ex.escritas.resumo("ms").c_str(),ex.leitura.resumo("ms").c_str(),ex.passo_host.resumo("ms").c_str());
        return 0;
    }
    // Os bancos das formas já estão residentes antes do Engram; só os executores são construídos aqui.
    for(auto& [m,f]:formas) {
        const auto b=achar_buffers_serve(f->ligacoes);
        if(b.engram()) {
            const float escala=tabela->escala();
            mk(mk_escrever(h.s,f->enderecos[b.engram_escala->buffer],&escala,4),h.s,"mk_escrever(escala do Engram, prefill)");
        }
        f->executor=std::make_unique<ExecutorHIP>(h,f->programa,f->vinculos,f->ligacoes,f->enderecos,tabela.get(),
                                                  quente.get(),eos,o.modo_serve,zeros,zeros_bytes);
        if(!o.despejo.empty()) f->executor->pedir_despejo(diretorio_despejo,o.despejar,o.despejo_de,o.despejo_ate);
        f->laco=std::make_unique<LacoServe>(f->ligacoes,*f->executor,int32_t(o.contexto),int32_t(cap),vocab,eos);
        HIPW(hipMemGetInfo(&livre,&total));
        std::printf("serve prefill M=%u programa_bytes=%zu proprios=%llu memoria_livre=%.2fGiB estados_compartilhados=%zu\n",
                    m,f->programa.size(),(unsigned long long)f->bytes_proprios,livre/1073741824.0,estados.size());
    }
    std::fflush(stdout);
    // `pedidos` troca só a origem das linhas; roteamento, laços e conta são os mesmos do stdin.
    std::ifstream arquivo_pedidos;
    std::istringstream protocoloCongelado(o.protocoloPrefill);
    std::istream* entrada=&std::cin;
    if(!o.prefill_lote.empty() || o.prefill_total_tokens || o.prefill_NPU_tokens) entrada=&protocoloCongelado;
    else if(!o.pedidos.empty()) {
        arquivo_pedidos.open(o.pedidos);
        if(!arquivo_pedidos) throw std::runtime_error("arquivo de pedidos ilegível: "+o.pedidos);
        entrada=&arquivo_pedidos;
    }
    LacoServe* ativo=&laco;
    uint64_t requisicao=0;
    bool novo_diretorio=false;
    uint32_t totalPrefill=o.prefill_total_tokens ? o.prefill_total_tokens : o.prefill_NPU_tokens;
    std::chrono::steady_clock::time_point inicioPrefill{};  ///< parede única, nunca soma de pedidos
    uint32_t blocosPrefill=0;  ///< atendimentos reais do prompt, sem os passos M1
    std::string linha;
    while(std::getline(*entrada,linha)) {
        if(!o.prefill_lote.empty()) {
            if(requisicao>=o.casosPrefillLote.size()) throw std::runtime_error("protocolo após último fim do lote");
            totalPrefill=o.casosPrefillLote[size_t(requisicao)].tokens;
        }
        if(!linha.empty() && linha.back()=='\r') linha.pop_back();
        LacoServe* destino=&laco;
        int64_t posicao=0;
        uint32_t tokens=1;
        if(linha=="fim") destino=ativo;
        else if(linha.rfind("bloco ",0)==0) {
            std::istringstream partes(linha.substr(6));
            tokens=0;
            if(!(partes>>posicao)) throw std::runtime_error("bloco sem posição");
            for(;;) {
                partes>>std::ws;
                if(partes.eof()) break;
                int64_t token=-1;
                if(!(partes>>token) || token<0 || token>=vocab || token>INT32_MAX ||
                   ++tokens>(o.prefill_grande ? o.prefill_grande : 64))
                    throw std::runtime_error("token do bloco inválido ou acima da capacidade reservada");
            }
            if(!o.prefill_grande) {
                if(tokens!=1 && !formas.count(tokens)) throw std::runtime_error("forma do bloco ausente: M="+std::to_string(tokens));
                if(tokens!=1) destino=formas.at(tokens)->laco.get();
            }
        } else {
            const auto pedido=ler_pedido(linha);
            posicao=pedido.posicao;
            if(pedido.token>=vocab) throw std::runtime_error("token fora do vocabulário");
        }
        if(linha!="fim" && (posicao<0 || posicao>=o.contexto || int64_t(tokens)>int64_t(o.contexto)-posicao))
            throw std::runtime_error("pedido além do contexto reservado");
        if(!o.prefill_lote.empty() && linha.rfind("bloco ",0)==0) {
            if(!plugE3) throw std::runtime_error("lote sem coordenador NPU explícito");
            plugE3->validar_identidade_bloco(requisicao,tokens,posicao);
        }
        if(novo_diretorio && linha!="fim" && (!o.pedidos.empty() || !o.prefill_lote.empty()) && !o.despejo.empty()) {
            char nome[64];std::snprintf(nome,sizeof nome,"requisicao-%04llu",(unsigned long long)requisicao);
            diretorio_despejo=(std::filesystem::path(o.despejo)/nome).string();
            if(!std::filesystem::create_directory(diretorio_despejo))
                throw std::runtime_error("diretório da requisição já existe: "+diretorio_despejo);
            ex.mudar_diretorio_despejo(diretorio_despejo);
            if(!o.prefill_lote.empty()) {
                ex.selecionar_faixa_despejo(int32_t(totalPrefill),int32_t(totalPrefill)+14);
                if(!executorGrande) throw std::runtime_error("despejo lote sem executor externo");
                executorGrande->selecionar_logits_finais_lote(totalPrefill);
            }
            for(auto& [m,f]:formas) { (void)m;f->executor->mudar_diretorio_despejo(diretorio_despejo); }
            novo_diretorio=false;
        }
        const bool blocoPrefill=totalPrefill && linha.rfind("bloco ",0)==0;
        const bool ultimoBlocoPrefill=blocoPrefill && uint64_t(posicao)+tokens==totalPrefill;
        const auto inicio_pedido=std::chrono::steady_clock::now();
        if(blocoPrefill && !blocosPrefill) inicioPrefill=inicio_pedido;
        if(linha=="fim" && !o.prefill_lote.empty()) {
            if(!executorGrande || !plugE3 || blocosPrefill!=totalPrefill/2048)
                throw std::runtime_error("fim lote sem executor ou prompt inteiro concluído");
            executorGrande->conferir_fim_lote();
            plugE3->concluir_requisicao_lote(requisicao);
        }
        if(destino!=ativo) destino->continuar_de(*ativo);
        const std::string resposta=destino->atender(linha);
        std::chrono::steady_clock::time_point retornoUltimoBloco{};
        if(ultimoBlocoPrefill) retornoUltimoBloco=std::chrono::steady_clock::now();
        const double parede_pedido=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-inicio_pedido).count();
        if(blocoPrefill) {
            ++blocosPrefill;
            if(ultimoBlocoPrefill) {
                // @llmdoc Uma diferença de dois instantes reais: inclui entreblocos,
                // logs/respostas intermediários, sem inferência GPU ou soma de parciais.
                const double paredeTotal=std::chrono::duration<double,std::milli>(retornoUltimoBloco-inicioPrefill).count();
                if(!o.prefill_lote.empty())
                    std::fprintf(stderr,"prefill_total tokens_prompt=%u blocos=%u parede_ms=%.6f NPU=1 argmax_final=%s requisicao=%llu caso=%s%s\n",
                        totalPrefill,blocosPrefill,paredeTotal,resposta.substr(7).c_str(),
                        (unsigned long long)requisicao,o.casosPrefillLote[size_t(requisicao)].identificador.c_str(),
                        o.despejo.empty() ? "" : " despejos=incluidos finalidade=funcional_nao_clean");
                else if(o.prefill_total_tokens)
                    std::fprintf(stderr,"prefill_total tokens_prompt=%u blocos=%u parede_ms=%.6f NPU=%u argmax_final=%s\n",
                        totalPrefill,blocosPrefill,paredeTotal,unsigned(!o.prefill_NPU.empty()),resposta.substr(7).c_str());
                if(o.prefill_NPU_tokens)
                    std::fprintf(stderr,"prefill_NPU_total tokens_prompt=%u blocos=%u parede_ms=%.6f argmax_final=%s despejos=%s\n",
                        totalPrefill,blocosPrefill,paredeTotal,resposta.substr(7).c_str(),
                        o.despejo.empty() ? "desligados" : "incluidos");
                std::fflush(stderr);
            }
        }
        ativo=destino;
        if((!o.pedidos.empty() || !o.prefill_lote.empty()) && linha!="fim")
            std::printf("serve pedido requisicao=%llu posicao=%lld tokens=%u argmax=%s parede_ms=%.6f\n",
                        (unsigned long long)requisicao,(long long)posicao,tokens,resposta.substr(7).c_str(),parede_pedido);
        if(linha=="fim") {
            ++requisicao;novo_diretorio=true;
            if(!o.prefill_lote.empty()) blocosPrefill=0;
        }
        if(std::fprintf(protocolo,"%s\n",resposta.c_str())<0 || std::fflush(protocolo))
            throw std::runtime_error("saída do protocolo fechada");
    }
    if(!entrada->eof() || entrada->bad()) throw std::runtime_error("falha de leitura do protocolo do serve");
    if(!o.prefill_lote.empty()) {
        if(requisicao!=o.casosPrefillLote.size() || !plugE3)
            throw std::runtime_error("lote terminou sem todos os fins previstos");
        plugE3->conferir_lote_consumido();
    }
    for(const auto& [m,f]:formas) {
        const auto& e=*f->executor;
        std::printf("RESULTADO prefill M=%u lancamentos=%llu captura=%.1fms tempo_hipEvent %s | passo_host %s\n",
                    m,(unsigned long long)e.lancamentos,e.captura_ms,e.ms.resumo("ms").c_str(),e.passo_host.resumo("ms").c_str());
    }
    const auto n=ativo->contagem();
    uint64_t lancamentos=ex.lancamentos,faltas=ex.faltas,acertos=ex.acertos,despejados=ex.despejados;
    double capturas_ms=ex.captura_ms;
    for(const auto& [m,f]:formas) {
        (void)m;
        lancamentos+=f->executor->lancamentos;faltas+=f->executor->faltas;acertos+=f->executor->acertos;
        despejados+=f->executor->despejados;capturas_ms+=f->executor->captura_ms;
    }
    concluir_E3_HOST(h);
    std::printf("RESULTADO serve ok passos=%llu requisicoes=%llu lancamentos=%llu engram_faltas=%llu engram_acertos=%llu "
                "despejados=%llu capturas_total=%.1fms decode_captura=%.1fms decode_tempo_hipEvent %s | decode_parede_replay %s | "
                "decode_sobra_replay %s | decode_engram %s | decode_escritas %s | decode_leitura_argmax %s | decode_passo_host %s\n",
                (unsigned long long)n.passos,(unsigned long long)n.requisicoes,(unsigned long long)lancamentos,
                (unsigned long long)faltas,(unsigned long long)acertos,(unsigned long long)despejados,capturas_ms,ex.captura_ms,
                ex.ms.resumo("ms").c_str(),ex.parede.resumo("ms").c_str(),ex.sobra_replay.resumo("ms").c_str(),
                ex.engram.resumo("ms").c_str(),ex.escritas.resumo("ms").c_str(),ex.leitura.resumo("ms").c_str(),
                ex.passo_host.resumo("ms").c_str());
    if(o.series) {
        imprimir_series("m1",ex);
        for(const auto& [m,f]:formas) imprimir_series(("prefill_m"+std::to_string(m)).c_str(),*f->executor);
    }
    return 0;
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
 *   nunca é fence: ela só torna a falha explícita para a recuperação pela unificada. A retenção da pendência HIP sem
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
        const Opcoes o=ler_opcoes(argc,argv);
        if(o.modo!="serve" || o.so_carga || !o.amostra.empty() || !o.carregar)
            throw std::runtime_error("motor residente: só modo=serve com programa e carga, sem so_carga nem amostra");
        marcar_memoria_troca("motor_inicio");
        if(!o.prefill_lote.empty()) {
            std::fprintf(stderr,"LOTE prefill plano_admitido_antes_HIP=sim requisicoes=%zu comandos=%u pesos_cargas=1 bancos_reusados=sim residencia_fisica_nao_prometida=sim fonte=%s\n",
                o.casosPrefillLote.size(),prefill_grande::npu::comandos_plano_E3(politica_prefill_E3(o)),o.prefill_lote.c_str());
            std::fflush(stderr);
        }
        if(o.prefill_total_tokens) {
            std::fprintf(stderr,"CONTROLE prefill_total plano=blocos2048 tokens=%u blocos=%u NPU=%u requisicoes=1 protocolo_integral_admitido=sim fonte=%s\n",
                o.prefill_total_tokens,o.prefill_total_tokens/2048,unsigned(!o.prefill_NPU.empty()),o.pedidos.c_str());
            std::fflush(stderr);
        }
        if(o.prefill_NPU_tokens) {
            std::fprintf(stderr,"INTERVENCAO NPU plano=blocos2048 camada=0 operador=entrada_GDN tokens=%u comandos=%u requisicoes=1 protocolo_integral_admitido=sim numerica_multibloco=pendente fonte=%s\n",
                o.prefill_NPU_tokens, o.prefill_NPU_tokens/2048, o.pedidos.c_str());
            std::fflush(stderr);
        }
        const auto t_inicio=std::chrono::steady_clock::now();
        HIPW(hipSetDevice(0));
        hipDeviceProp_t prop{};HIPW(hipGetDeviceProperties(&prop,0));
        int coop=0,khz=0;
        HIPW(hipDeviceGetAttribute(&coop,hipDeviceAttributeCooperativeLaunch,0));
        HIPW(hipDeviceGetAttribute(&khz,hipDeviceAttributeWallClockRate,0));
        if(khz<=0) throw std::runtime_error("wallclock sem frequência");
        size_t livre0=0,total=0;HIPW(hipMemGetInfo(&livre0,&total));
        std::printf("dispositivo=%s arch=%s multiProcessorCount=%d warpSize=%d cooperativo=%d wallclock_khz=%d "
                    "memoria_livre=%.2fGiB total=%.2fGiB\n",prop.name,prop.gcnArchName,prop.multiProcessorCount,prop.warpSize,
                    coop,khz,livre0/1073741824.0,total/1073741824.0);
        h.s=mk_criar(o.hsaco.c_str());
        if(!h.s) throw std::runtime_error(std::string("mk_criar: ")+(mk_erro(nullptr) ? mk_erro(nullptr) : "?"));
        if(o.serve_lote || !o.prefill_NPU.empty() || o.perfil_prefill!="desligado")
            h.dono=std::shared_ptr<void>(h.s,[](void* sessao) { destruir_sessao_verificada(sessao); });
        mk(mk_configurar_grid_operacional(h.s,o.grid),h.s,"mk_configurar_grid_operacional");
        if(!o.programas_prefill.empty()) {
            // O prefill M64 passa do padrão legado de 100.000 tarefas: ativa o teto já admitido pelo parser (D-R32-2),
            // como o pré-voo de CPU; as arenas continuam dimensionadas pelo programa real.
            const uint32_t limite=mk_limite_tarefas();
            mk(mk_configurar_limite_tarefas(h.s,limite),h.s,"mk_configurar_limite_tarefas(prefill)");
            std::printf("serve limite_tarefas=%u (prefill)\n",limite);
        }

        // 1. Plano (cabeçalhos dos shards + config) e alocação dos bancos (peso e estado; a PLE n-gram e a torre visual
        //    ficam fora: F1/F8).
        const auto p0=std::chrono::steady_clock::now();
        const json::Valor cfg=ler_config(o.config);
        Plano plano=montar_plano(o.cabecalhos,cfg,o.contexto,o.lote,o.m,o.gdn_mxfp4);
        std::printf("plano bancos=%zu tensores_gpu=%zu tensores_fora=%llu ple_fora_da_gpu=%.2fGB tempo=%.0fms\n",plano.bancos.size(),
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
            std::printf("ponteiro_banco tipo=%d (device=%d) device=%d gerenciado=%d\n",int(at.type),int(hipMemoryTypeDevice),
                        at.device,int(at.isManaged));
        }
        for(auto& [k,v]:por_dtype) std::printf("bancos %s n=%llu bytes=%llu (%.3f GB)\n",k.c_str(),(unsigned long long)v.first,
                                                 (unsigned long long)v.second,v.second/1e9);

        // 2. Carga do cru (shard a shard, tensor a tensor).
        for(size_t i=0;i<do_plano.size();++i) plano.bancos[do_plano[i]].endereco=h.bancos[i].endereco;
        const auto r=carregar_pesos(plano,o.pesos);
        std::printf("carga shards=%llu tensores=%llu (int8=%llu mxfp4=%llu bruto=%llu) ausentes=%llu sem_banco=%llu lidos=%.3fGB "
                    "gpu=%.3fGB tempo=%.1fs (%.2f GB/s lidos)\n",(unsigned long long)r.shards,(unsigned long long)r.tensores,
                    (unsigned long long)r.int8,(unsigned long long)r.mxfp4,(unsigned long long)r.bruto,
                    (unsigned long long)r.tensores_ausentes,(unsigned long long)r.tensores_sem_banco,r.bytes_lidos/1e9,
                    r.bytes_gpu/1e9,r.segundos,r.segundos>0 ? r.bytes_lidos/1e9/r.segundos : 0.0);
        // O serve só liga programa sobre os pesos todos lidos: shard que falta é erro.
        if(r.tensores_ausentes) throw std::runtime_error("carga: "+std::to_string(r.tensores_ausentes)+
                                                         " tensores em shards ausentes ou truncados em "+o.pesos);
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
        std::printf("RESULTADO carga bancos_peso=%zu bancos_bytes=%llu (%.3f GB) memoria_livre_depois_da_carga=%.2fGiB "
                    "de %.2fGiB %s tempo_total=%.1fs\n",h.bancos.size(),(unsigned long long)total_bytes,total_bytes/1e9,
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
        std::printf("RESULTADO host falhou excecao: %s\n",e.what());
        std::fflush(stdout);
        if(h.perfilPrefill) h.perfilPrefill->reter_se_pendente();
        (void)encerrar_E3_com_prazo(h.donoE3,"catch_main",std::current_exception(),&std::_Exit);
        return 2;
    } catch(...) {
        std::printf("RESULTADO host falhou excecao_nao_padrao=sim\n");
        std::fflush(stdout);
        if(h.perfilPrefill) h.perfilPrefill->reter_se_pendente();
        (void)encerrar_E3_com_prazo(h.donoE3,"catch_main",std::current_exception(),&std::_Exit);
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
        std::fprintf(stderr,"RESULTADO motor recusou interface: nula ou sem argumentos argc=%d\n",
                     residentes ? residentes->argc : -1);
        fechar_CRT_da_troca();
        return 2;
    }
    std::string relato;
    if(!descritores_da_troca(*residentes,relato)) {
        std::fprintf(stderr,"RESULTADO motor recusou descritores: %s\n",relato.c_str());
        fechar_CRT_da_troca();
        return 2;
    }
    int rc=executar_motor(residentes->argc,residentes->argv,*residentes);
    marcar_memoria_troca("motor_apos_host");  // Host e todos os locais do motor já destruídos
    // O módulo hiprtc do Engram (gravação do passo) é um static da DLL que só guarda o handle: sem o hipModuleUnload
    // cada troca deixaria um módulo carregado no runtime HIP do residente.
    try {
        const hipError_t s=hipDeviceSynchronize();
        if(s!=hipSuccess) throw std::runtime_error(std::string("hipDeviceSynchronize antes do descarregamento: ")+hipGetErrorString(s));
        const bool havia=megakernel::engram::descarregar_gravar_passo();
        std::printf("MEMORIA_TROCA modulo_engram_descarregado=%d\n",havia ? 1 : 0);
    } catch(const std::exception& e) {
        std::fprintf(stderr,"RESULTADO motor falhou ao descarregar módulos: %s\n",e.what());
        rc=2;
    }
    marcar_memoria_troca("motor_apos_modulos");
    fechar_CRT_da_troca();
    return rc;
}
