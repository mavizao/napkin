// Descritor do programa estático (DestinoCalib, símbolo mk_calibracao_global) e os registros por entrada: o HOST
// (mk_calibracao_cadeia, ou a prova da INTEG no lançamento direto) arma o programa de produção (bit 8192, modo CADEIA)
// e o grafo da captura (mk_captura_cadeia) copia o descritor ativo no global antes de cada lançamento do persistente.
// Responsabilidades: modos e ABI do DestinoCalib, do programa estático por CTA e dos registros. Os bits de medição que
// o programa de produção recusa (carga, afinidade, stores locais, fusão, cercas 1/2) continuam definidos porque fazem
// parte da ABI do descritor.
// @package megakernel.native.gfx1151
// @llmdoc PORTE-395: cabeçalho do alvo gfx1151; a descrição e as responsabilidades estão no comentário de abertura acima.
#pragma once
#include <cstddef>
#include <cstdint>
#include "alvo_gpu.h"  // MK_ALVO_LISTA_CADEIA_MAXIMA (tabela runtime/alvo_gpu.py)

namespace megakernel::calibracao {
inline constexpr const char* SIMBOLO="mk_calibracao_global";
inline constexpr uint32_t MODO_ACQUIRE=1, MODO_RELEASE=2;
inline constexpr uint32_t LISTA_MAXIMA=1u<<16, REPS_MAXIMAS=64;
// E-TARGET (P2-CANDIDATOS, seção E-TARGET): o modo CADEIA aceita o forward inteiro (t2c0: 211 699 tarefas). L25 (D5,
// D-MI300-10): o limite é o do formato, não mais 2^18 (que só bloqueava: o t4c0 do gfx942, ~276 mil tarefas, ficava
// fora do programa estático). O índice da entrada nos `pais` usa os bits 0..29 (bit 30 = PAI_GRUPO, bit 31 =
// PAI_INTRA); bandeiras, contadores e registros são endereçados em 64 bits (uint64_t(idx)*BANDEIRA_PASSO,
// uint64_t(rep)*n+idx) e prog_off/memo da VALIDA-LOTE são u32 com valores <= n. O limite de 2^16 continua para
// descritores sem o modo CADEIA.
// O valor é o da tabela por alvo (runtime/alvo_gpu.py lista_cadeia_maxima); o serving recusa o grafo maior.
inline constexpr uint32_t LISTA_CADEIA_MAXIMA=MK_ALVO_LISTA_CADEIA_MAXIMA;
// E-TARGET (P2-CANDIDATOS §83; D-P5-11): o executor de CADEIA como forward de PRODUÇÃO. Bit 8192:
// o programa estático cobre TODAS as tarefas da lista (inclusive o `fim`); uma repetição, sem veneno, instantâneo nem
// restauração (o estado é o real). Validação em lote no início (prevalidar() completo: opcode implementado e
// validar_tarefa de todas as tarefas, falhar() com o índice) e barreira de grid antes da 1ª entrada: nenhuma tarefa
// executa antes de todas estarem validadas. DEF-A3: latch_entrar na entrada, erro conferido antes de cada entrada e nas
// esperas (prazo limite_espera); em erro nenhuma bandeira é publicada. No fim, cada CTA
// soma as próprias tarefas em concluidas e marca visitas = 2; o bloco 0 fecha cabeca/cauda/publicadas = ntarefas depois
// da barreira final (o HOST confere esses contadores). No CDNA os corpos são lidos com a seletiva B-L1, sem buffer_inv; no
// gfx1151 (sem B-L1) a produção exige o bit 8 (MODO_CADEIA_INV), ver pedido_valido abaixo.
inline constexpr uint32_t MODO_CADEIA_PRODUCAO=8192;
// VALIDA-LOTE (P2-CANDIDATOS, seção VALIDA-LOTE): bit 16384, só com o bit 8192 (produção). A validação em lote sai
// do caminho crítico do lançamento sem relaxar guarda (D-P3-1 permite mudar o MOMENTO):
// (1) parte DESCRITOR (opcode implementado, entrada do programa dentro de ntarefas, prevalidar_tarefa por classe:
//     validador inteiro na classe DESCRITOR, descritor_parcial na DESCRITOR_E_VIVA) uma vez por memo: DestinoCalib.carga
//     aponta para uint32_t[1+n] do HOST (zerado na criação) e carga_bytes é a época. O 1º lançamento valida todas as
//     entradas (todas as lanes do grid), grava a marca de cada entrada em memo[1+i] e passa pela barreira de grid antes
//     da 1ª entrada (nada executa antes); o bloco 0 grava memo[0] = época depois da barreira final, sem erro. Com
//     memo[0] == época, os lançamentos seguintes não validam nem fazem a barreira inicial. O conteúdo de tarefas/
//     acessos/vínculos é fixo por memo: a captura (mk_captura_cadeia) o restaura das cópias de origem a cada replay;
//     quem muda descritor tem de usar memo novo (o HOST cria um por captura).
// (2) parte VIVA (classes VIVA e DESCRITOR_E_VIVA: valores produzidos no próprio forward) no momento certo: a CTA dona
//     valida a entrada depois da espera dos pais e antes do corpo. Recusa: falhar() com a
//     tarefa, sem corpo e sem bandeira (DEF-A3: as outras param na próxima entrada ou espera).
inline constexpr uint32_t MODO_VALIDA_MEMO=16384;
// VALIDA-VIVA2 (P2-CANDIDATOS, seção VALIDA-VIVA2): EntradaCadeia.reservado bit 4 = entrada
// VIVA cujos valores lidos pela parte viva do validador não têm produtor no lançamento (prova por entrada do HOST,
// runtime/cadeia_estatica_mi300.py, `viva_cedo`). A CTA dona valida essas entradas no INÍCIO do lançamento (as 128
// threads, só as entradas da própria lista, sem barreira de grid), com o mesmo validador e as mesmas recusas, antes
// de executar qualquer entrada; a admissão antes do corpo não repete a parte viva delas. Só GDN_RECONSTRUIR (CORPO 8,
// classe DESCRITOR_E_VIVA): outra tarefa com a marca é recusada (DESCRITOR_INVALIDO).
inline constexpr uint32_t ENTRADA_VIVA_CEDO=16;
inline constexpr uint32_t lista_maxima(uint32_t modo) { return (modo&4u) ? LISTA_CADEIA_MAXIMA : LISTA_MAXIMA; }

// 64 B por (rep, tarefa): t0 antes da admissão mínima, t1 início do corpo, t2 fim do corpo (todas as lanes),
// t3 depois da cerca pós-corpo (= t2 sem o bit 2). det: deltas de 16 bits das marcas do corpo (perfil-salto 3),
// mesma codificação do registro R52 (a partir de t1). reservado = HW_ID do CTA (CU/SH/SE), para achar CTAs no mesmo CU.
struct alignas(16) RegistroCalib {
    uint32_t tarefa, cta, rep, xcc;
    uint64_t t0, t1, t2, t3, det, reservado;
};
static_assert(sizeof(RegistroCalib)==64,"RegistroCalib ABI64");

// B-EXP (docs/entregas/B-EXP-2026-10-11.md): modo CADEIA = programa estático por CTA. A CTA b executa as entradas
// programa[prog_off[b]..prog_off[b+1]) em ordem (ordem topológica comum, montada pelo HOST); cada entrada espera as
// bandeiras dos pais (poll sc1), executa o corpo e publica a própria bandeira (stores sc1 + s_waitcnt + barreira +
// store sc1 de época, o modo 1 do P5-HANDOFF). Bit 8: buffer_inv sc1 depois do poll. Bit 16: pré-carga do peso da
// entrada (wave 1) durante a espera. Entre repetições (fora da medição): instantâneo dos segmentos escritos, veneno
// 0xFF e barreira de grid. Bit 32 (carga): as CTAs sem lista (b >= ctas_cadeia) leem a região `carga` em streaming
// enquanto as da cadeia trabalham (GDN/MoE concorrentes sintéticos). Só medição; recusado no programa de produção.
inline constexpr uint32_t MODO_CADEIA=4, MODO_CADEIA_INV=8, MODO_CADEIA_PRE=16, MODO_CADEIA_CARGA=32;
// B-CORPO (docs/entregas/B-CORPO-2026-10-11.md): bit 64 = corpos HC especializados (descritor resolvido antes da
// prontidão, cargas numa leva, anel fundo).
inline constexpr uint32_t MODO_CADEIA_CORPO=64;
inline constexpr uint32_t MODO_MAXIMO=127;
// B-MOE (diagnóstico, D-P5-6 exceção 2): bit 1024 = FASES (era 256 na B-MOE; o 256 é a AFINIDADE desde a B-ATIV). O registro
// troca o HW_ID por dois deltas de 16 bits a partir de t0: fim do poll das bandeiras e fim do acquire. Só registro.
inline constexpr uint32_t MODO_CADEIA_FASES=1024;
inline constexpr uint32_t BANDEIRA_PASSO=32;  // uma bandeira (uint32) por linha de 128 B
inline constexpr uint32_t PAIS_MAXIMOS=1024, PRE_MAXIMO_BYTES=65536, SEGMENTOS_MAXIMOS=1u<<16;
struct alignas(16) EntradaCadeia {
    uint32_t tarefa, idx, pais_inicio, pais_n;       // idx: índice na cadeia (bandeira, registro)
    uint32_t pre_buffer, pre_nseg, pre_seg_bytes, reservado;  // pré-carga: nseg segmentos de pre_seg_bytes (16 | x)
    uint64_t pre_inicio_bytes, pre_passo_bytes;       // a partir de vinculos[pre_buffer].endereco
};
static_assert(sizeof(EntradaCadeia)==48,"EntradaCadeia ABI48");
struct alignas(16) SegmentoCadeia {                   // bytes escritos pela cadeia (veneno e instantâneo)
    uint32_t buffer, reservado;
    uint64_t inicio_bytes, bytes, destino;            // destino: deslocamento no instantâneo de uma repetição
};
static_assert(sizeof(SegmentoCadeia)==32,"SegmentoCadeia ABI32");

struct alignas(16) DestinoCalib {
    uint64_t lista;      // uint32_t[n] (ids de tarefa da lista)
    uint64_t saida;      // RegistroCalib[reps*n]
    uint32_t n, modo, reps, ativo;
    uint32_t barreira, grid_programa;  // grid_programa: só no modo CADEIA (== gridDim.x)
    uint64_t programa;   // EntradaCadeia[n]
    uint64_t prog_off;   // uint32_t[grid_programa+1]
    uint64_t pais;       // uint32_t[] (idx dos pais na cadeia)
    uint64_t bandeiras;  // uint32_t[n*BANDEIRA_PASSO], zeradas pelo HOST antes do lançamento
    uint64_t segmentos;  // SegmentoCadeia[nsegmentos]
    uint64_t instantaneo;// reps * bytes_rep (u8)
    uint64_t bytes_rep;
    uint32_t nsegmentos, ctas_cadeia;  // ctas_cadeia: CTAs com lista (as demais só fazem carga no bit 32)
    uint64_t carga, carga_bytes;       // bit 32: região só de leitura para o streaming sintético
    uint32_t contadores, reservado_leque;  // LEQUE-LARGO: contadores de grupo nas linhas n..n+contadores-1 das bandeiras
};
static_assert(sizeof(DestinoCalib)==128,"DestinoCalib ABI128");
// B-L1 (native/b_l1.h): bit 256 = afinidade XCD no plano do HOST (grupos fatia→soma na classe blockIdx%8; só muda a
// atribuição); bit 512 = stores locais: a entrada com EntradaCadeia.reservado bit 0 (produtora local) grava os parciais
// e a bandeira com escopo workgroup (sc0, ficam no L2 do XCD). Bandeira = ((rep+1)<<4)|xcc da produtora; o pai com o
// bit PAI_INTRA no índice é lido no mesmo XCD: o consumidor confere o xcc (diferente = DESCRITOR_INVALIDO, nunca bits).
// Exige o bit 256 e é incompatível com o inv (bit 8): a seletiva é a proposta sem acquire. (Eram 64/128 na B-L1; na
// B-ATIV o 64 é o corpo da B-CORPO e o 128 é a ativação na LDS.)
inline constexpr uint32_t MODO_CADEIA_AFINIDADE=256, MODO_CADEIA_LOCAL=512;
inline constexpr uint32_t ENTRADA_LOCAL=1, PAI_INTRA=0x80000000u;
// B-ATIV (native/b_ativ_hc.h): bit 128 = os corpos HC especializados (bit 64)
// leem a ativação dinâmica uma vez (sc1) para a LDS e a reaproveitam de lá dentro da tarefa.
inline constexpr uint32_t MODO_CADEIA_ATIV=128;
// B-GDN (P2-CANDIDATOS, seção B-GDN): bloco GDN como cadeia.
// (1) Sempre: segmento com SegmentoCadeia.reservado bit 0 (SEGMENTO_RESTAURAR) é estado vivo lido e
//     gravado no lugar (conv_state): em vez do veneno, é salvo antes da repetição 0 em instantaneo[reps*bytes_rep +
//     destino] e restaurado depois de cada repetição, inclusive a última (o forward parte do estado do frame).
// (2) Bit 2048 (fusão "último a chegar"): a entrada com ENTRADA_TEM_CONSUMIDOR (reservado bits 16..31 = índice da
//     entrada consumidora no programa), depois de publicar a própria bandeira, soma 1 na palavra 1 da linha da bandeira
//     da consumidora; a que leva o contador a k·(rep+1) (k = reservado bits 8..15 da consumidora, ENTRADA_FUNDIDA) executa
//     a consumidora na mesma CTA, logo em seguida (espera dos pais, corpo, bandeira). As fundidas ficam no fim do
//     programa, fora de toda lista (prog_off[grid] = n - fundidas). O 1024 fica livre (B-MOE usa FASES=256, que colide
//     com a AFINIDADE da B-ATIV e deve mudar de bit no merge).
inline constexpr uint32_t MODO_CADEIA_FUSAO=2048;
inline constexpr uint32_t SEGMENTO_RESTAURAR=1, ENTRADA_FUNDIDA=2, ENTRADA_TEM_CONSUMIDOR=4;
// LEQUE-LARGO (P2-CANDIDATOS, seção LEQUE-LARGO): bit 4096 = contador de chegada por grupo
// no lugar do poll de uma bandeira por pai nos leques largos (o HOST agrupa as consumidoras com o mesmo conjunto de
// pais). Cada produtora do grupo (EntradaCadeia.reservado bit 3 = ENTRADA_GRUPO, bits 16..31 = contador) publica a
// própria bandeira como sempre e, em seguida, soma 1 (atômico relaxado de agente) na linha n + contador das bandeiras.
// A consumidora recebe, no lugar desses pais, uma entrada PAI_GRUPO | k << 19 | contador por contador do grupo e
// espera o valor k·(rep+1) com o mesmo poll sc1 das bandeiras (o contador cresce k por repetição; as repetições são
// separadas por barreira de grid e o HOST zera as linhas antes do lançamento: época no valor, sem sentinela). A ordem
// de memória da produtora é a da bandeira (P5-HANDOFF modo 1: s_waitcnt + barreira antes da thread 0 publicar), e a
// leitura da consumidora continua sc1 (seletiva B-L1). Não combina com a fusão (2048) nem com stores locais (512).
inline constexpr uint32_t MODO_CADEIA_GRUPO=4096;
inline constexpr uint32_t ENTRADA_GRUPO=8, PAI_GRUPO=0x40000000u, GRUPO_K_BITS=10, GRUPO_SUB_BITS=19;
inline constexpr uint32_t GRUPO_SUB_MASCARA=(1u<<GRUPO_SUB_BITS)-1u, GRUPO_K_MAXIMO=(1u<<GRUPO_K_BITS)-1u;
inline constexpr uint32_t CONTADORES_MAXIMOS=1u<<16;
#define pedido_valido pedido_valido_sem_producao
inline bool pedido_valido_base(uint32_t n,uint32_t reps,uint32_t modo);
inline bool pedido_valido(uint32_t n,uint32_t reps,uint32_t modo) {
    if (!(modo&MODO_CADEIA_GRUPO)) return pedido_valido_base(n,reps,modo);
    if (!(modo&MODO_CADEIA) || (modo&MODO_CADEIA_LOCAL)) return false;
    if (modo&MODO_CADEIA_FUSAO) return false;
    return pedido_valido_base(n,reps,modo&~MODO_CADEIA_GRUPO);
}
inline bool pedido_valido_base(uint32_t n,uint32_t reps,uint32_t modo) {
    if (modo&(MODO_CADEIA_INV|MODO_CADEIA_PRE|MODO_CADEIA_CARGA|MODO_CADEIA_AFINIDADE|MODO_CADEIA_LOCAL|MODO_CADEIA_FASES)) {
        if (!(modo&MODO_CADEIA)) return false; }
    if ((modo&MODO_CADEIA_LOCAL) && (!(modo&MODO_CADEIA_AFINIDADE) || (modo&MODO_CADEIA_INV))) return false;
    if ((modo&MODO_CADEIA_CORPO) && !(modo&MODO_CADEIA)) return false;
    if ((modo&MODO_CADEIA_ATIV) && !(modo&MODO_CADEIA_CORPO)) return false;
    if ((modo&MODO_CADEIA) && (modo&3)) return false;
    if ((modo&MODO_CADEIA_FUSAO) && (!(modo&MODO_CADEIA) || (modo&(MODO_CADEIA_AFINIDADE|MODO_CADEIA_LOCAL)))) return false;
    return n<=lista_maxima(modo) && (n==0 || (reps && reps<=REPS_MAXIMAS)) && (modo&~MODO_CADEIA_FUSAO)<=2047;
}
#undef pedido_valido
// E-TARGET: o bit 8192 só com o modo CADEIA, uma repetição e sem carga/afinidade/local/fusão (o HOST exige
// também nsegmentos == 0: sem veneno nem restauração).
// PORTE-395 F6: no gfx1151 o bit 8 (MODO_CADEIA_INV, acquire de agente depois do poll) é OBRIGATÓRIO na produção: sem o
// B-L1 (desligado neste alvo) as cargas dos corpos não levam glc e o L0/GL1 podem servir a linha velha de um pai de
// outra CTA. No CDNA a produção usava a seletiva B-L1 e recusava o inv; aqui é o contrário. O programa estático do
// gerador (programa_sintetico_395.py, MODO_PRODUCAO_GFX1151) sempre pede o bit 8.
inline bool pedido_valido(uint32_t n,uint32_t reps,uint32_t modo) {
    if (modo&MODO_VALIDA_MEMO) { if (!(modo&MODO_CADEIA_PRODUCAO)) return false; modo&=~MODO_VALIDA_MEMO; }
    if (!(modo&MODO_CADEIA_PRODUCAO)) return pedido_valido_sem_producao(n,reps,modo);
    if (!(modo&MODO_CADEIA) || reps!=1 || !(modo&MODO_CADEIA_INV)
        || (modo&(MODO_CADEIA_CARGA|MODO_CADEIA_AFINIDADE|MODO_CADEIA_LOCAL))) return false;
    if (modo&MODO_CADEIA_FUSAO) return false;
    return pedido_valido_sem_producao(n,reps,modo&~MODO_CADEIA_PRODUCAO);
}
} // namespace megakernel::calibracao
