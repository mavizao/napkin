// Laço do programa estático do core composto: validação em duas partes. Incluído por native/despacho_r57.h (no fim
// de persistente.hip, depois de todos os validadores).
//
// Por que é equivalente (auditoria por classe; reauditar a cada validador novo ou alterado):
//   validar_tarefa(c,t) é uma função pura dos descritores (tarefas/acessos/parâmetros), dos metadados dos
//   vínculos (endereço, elementos, dtype, imutável), de blockDim e — em alguns validadores — de VALORES
//   produzidos na lista ou do CTA. Os descritores e os vínculos do frame são escritos só pelo HOST (cópias de
//   origem da captura), antes do lançamento; nenhum corpo os escreve (const no ConfigRuntime; o único const_cast é
//   em parciais QSA, que são dados). Logo, para as classes abaixo, o valor calculado na validação em lote do início
//   do lançamento é o mesmo que a validação antes do corpo calcularia.
//   DESCRITOR: o validador inteiro só lê descritor/metadados/blockDim:
//     - faixa HC: CORPO 2 (selecionar_gemm_hc_bf16; com R72 também validar_gemm_hc_gsu das fatias GSU/soma e
//       validar_gemm_hc_up32, só metadados); CORPO 0/1 com opcode genérico da lista (generica_descritor; com R72 o
//       HC_INJETAR CORPO 1 do combine+norma vai a validar_combine_norma, só metadados); CORPO 0 com o PLE_GATE a16
//       (PORTE-395 PLE-CORPO: ple_gate_a16_forma -> contrato_ple_gate_a16, só metadados dos vínculos e blockDim);
//     - faixa GDN: CORPO 4 (contrato densa), 7 (contrato PREPARAR + genérico com a[3] BF16), 9 com 11 acessos (T4
//       fundido), 27 acessos (G2 R84: contrato_gdn_g2, só gdn_span/parâmetros) ou 8 acessos (MACDECAY +
//       genérico), 10 com ENTRADA_ISOLADA 0 (publicar: só spans), 11 (GDN_GATE + genérico), 12 (COPIAR +
//       genérico);
//     - faixa MoE: CORPO 40..59 (validar_moe_composto só aceita as formas W8A16 e W4A16, cujos contratos em
//       moe_w8a16.h e moe_w4a16.h leem descritor, parâmetros e metadados dos vínculos). Os ids de rota são valor
//       produzido na lista e nenhum validador nem corpo do MoE do gfx1151 confere a faixa deles: os corpos W8A16 e
//       W4A16 não têm latch (sem atomicCAS nem EstadoU5).
//   DESCRITOR_E_VIVA: descritor prevalidado + parte viva antes do corpo (validador = descritor && vivo, mesma
//     expressão, em operacoes.h): CORPO 6 com ENTRADA_ISOLADA 0 (conv pool: slots/cursores), CORPO 8
//     (reconstrução: slot/write_pos), CORPO 9 com 15 acessos e TAMANHO 1 (T1 records: slot/cu_seqlens/write_pos).
//   VIVA (validador inteiro antes do corpo, como antes): CORPO 6 com ENTRADA_ISOLADA >= 1 (conv R73 e conv+preparação
//     G1: r73_i32 lê slot_in/slot_out/aceites/cu_seqlens), CORPO 10 com ENTRADA_ISOLADA >= 1 (publisher R73 e
//     publisher só de estado G2: r73_pub_escritor lê slot/cu_seqlens/write_pos), QSA (scores/ids,
//     qsa_parciais_cta_admitida usa blockIdx),
//     PLE 13..19 (PLE_HASH ids, publicação do caller), Saída U6 (token/num_bonus, metadados draft U4b), GEMM
//     expert (id de rota), PUBLICAR_ESTADO/GDN_RECONSTRUIR genéricos, GDN_PREPARAR com coeficiente PREFIXO
//     (lê o peso), CORPO desconhecido e qualquer opcode fora da lista.
// P2-DEQUEUE: perfil-salto 2 do P1 mediu 10–15 µs por tarefa nas classes VIVA
//   acima (QSA 9,8; conv/publisher GDN R73/G1/G2 14,5) contra ~0,3 µs nas prevalidadas. Aqui a parte de
//   descritor desses validadores vai para a prevalidação e só o que lê valor vivo fica antes do corpo:
//     - QSA: DESCRITOR (validar só lê descritor/metadados/blockDim), exceto CORPO 28 com split64 (blockIdx) e
//       CORPO 31 U4b (valores da lista): DESCRITOR_E_VIVA por qsa_composto::validar_descritor/validar_vivo;
//     - Saída U6: DESCRITOR, exceto CORPOS 60 (id), 65 e 67 (num_bonus): DESCRITOR_E_VIVA (p2_*_descritor/_vivo);
//     - CORPO 6 com ENTRADA_ISOLADA 1 (conv R73) e >= 2 (conv+preparação G1) e CORPO 10 com ENTRADA_ISOLADA 1
//       (publisher R73) e 2 (publisher G2): DESCRITOR_E_VIVA (spans no descritor; slots/cursores/write_pos vivos).
//   descritor_parcial/viva_parcial seguem a MESMA seleção de validar_tarefa (validar_gdn_composto,
//   validar_saida_composta, qsa_composto::validar), então descritor && vivo == validador para toda tarefa da
//   classe. Mesmas recusas, mesma tarefa e ordem (TAREFA_REPETIDA -> OPCODE_NAO_IMPLEMENTADO -> validador -> DEF-A3);
//   nenhum bound relaxado. Diferencial CPU (prevalidação num estado vivo, validação antes do corpo noutro) em tests/test_p2_dequeue.py.
// Erro: a prevalidação NÃO sinaliza nada; só grava a classe em visitas[t] (bits 8..10). A admissão da tarefa
// chama falhar() com o mesmo código e a mesma tarefa, no mesmo ponto em que o validador falharia.
// @package megakernel.native.gfx1151
// @llmdoc PORTE-395: cabeçalho do alvo gfx1151; a descrição e as responsabilidades estão no comentário de abertura acima.
#pragma once
#include "validacao_p2_dequeue.h"
// P5-VALIDACAO (sobre a P2-DEQUEUE): contrato inteiro do conv G1 e dos
// corpos PLE 13..19 (exceto PLE_GATHER) na prevalidação, classe DESCRITOR, no lugar da admissão no caminho crítico.
// Medição que motiva (perfil-salto 2, pedido p4cp-s2, CONTA-DO-PASSO-P4 §3.1): validar na admissão 3,9 µs no conv
// G1 (parte viva P2) e 18–24 µs em cada op PLE do CP (classe VIVA), contra 0,13 µs nas classes prevalidadas.
// Equivalência (D-P3-1: nenhuma verificação some; a recusa continua na admissão da mesma tarefa, mesmo código):
//   o validador inteiro dessas tarefas só lê descritor/metadados/blockDim e VALORES de vínculos com imutavel==1;
//   classe DESCRITOR só quando esses vínculos são imutáveis (conferido aqui, só metadados). Valor de vínculo
//   imutável não muda durante o lançamento: (1) todo contrato recusa acesso com escrita (modo&2) em vínculo
//   imutável (laço genérico de validar_tarefa, gdn_span, contratos QSA/MoE/HC/PLE), e tarefa recusada não
//   executa; (2) o HOST recusa vínculo mutável que sobreponha qualquer outro (sessao_runtime.cpp); (3) o HOST só
//   escreve os controles 'entrada' (cópias do ModelRunner) antes do lançamento, na mesma stream. Logo o validador
//   na prevalidação decide o mesmo que na admissão. Vínculo não imutável: classe anterior (P2), sem mudança.
//   Leituras de valor por corpo: 6 G1 -> si/so/cu (controles 6T+3.. ou 7T+4..; aceites só span); 13 -> slots a[1];
//   14 publishers PLE -> controles a[3..7]; 15 PLE_HASH -> starts a[2], sizes/offsets a[4..5]; 15 PLE_GATE, 16, 17,
//   18 -> nenhuma; 19 -> controles a[3..7]. PLE_GATHER lê ids produzidos na lista (hash): continua VIVA.
// Diferencial CPU (prevalidação num estado, admissão noutro, só valores de vínculos mutáveis mudando entre os dois):
// tests/test_p5_validacao.py.
namespace megakernel::operadores {
enum class ClasseValidacao : uint32_t { VIVA = 0, DESCRITOR = 1, DESCRITOR_E_VIVA = 2 };

// Opcode genérico cujo ramo de validar_tarefa (laço de acessos + ramo do opcode) só lê metadados.
__device__ inline bool generica_descritor(const ConfigRuntime& c,const TarefaGPU& t,Opcode op) {
    if (implementado_ple(op) || implementado_qsa(op) || implementado_moe(op) || implementado_saida(op))
        return false;
    switch (op) {
    case Opcode::COPIAR: case Opcode::SOMAR: case Opcode::NORMA: case Opcode::GDN_GATE:
    case Opcode::HC_ATIVAR: case Opcode::MLP_ATIVAR: case Opcode::HC_MISTURAR: case Opcode::HC_INJETAR:
    case Opcode::CONVOLUCAO: case Opcode::GDN_ATUALIZAR: case Opcode::GEMM_PARCIAL:
    case Opcode::SOMAR_PARCIAIS: case Opcode::FIM:
        return true;
    case Opcode::GEMM:
        return !gemm_expert(c,t);  // expert lê o id de rota da lista
    case Opcode::GDN_PREPARAR: {
        // O ramo genérico lê os coeficientes quando a[3] é PREFIXO (GGUF): fica vivo.
        if (t.acessos_quantidade<4) return true;
        const auto& a3=c.acessos[t.acessos_inicio+3];
        return a3.buffer<c.nbuffers && c.vinculos[a3.buffer].dtype!=gguf_vinculos::PREFIXO;
    }
    default:
        return false;
    }
}

// Acesso k da tarefa num vínculo imutável (guardas de índice: fora => false, classe anterior).
__device__ inline bool p5_imutavel(const ConfigRuntime& c,const TarefaGPU& t,uint64_t k) {
    if (k>=t.acessos_quantidade) return false;
    const uint32_t b=c.acessos[t.acessos_inicio+k].buffer;
    return b<c.nbuffers && c.vinculos[b].imutavel==1;
}
__device__ inline bool p5_imutaveis(const ConfigRuntime& c,const TarefaGPU& t,uint64_t k0,uint64_t k1) {
    for (uint64_t k=k0;k<=k1;++k) if (!p5_imutavel(c,t,k)) return false;
    return true;
}
// true: classe DESCRITOR (validador inteiro na prevalidação); false: classe anterior.
__device__ inline bool p5_descritor_gdn_ple(const ConfigRuntime& c,const TarefaGPU& t,uint64_t corpo,Opcode op) {
    switch (corpo) {
    case 6: {  // conv+preparação G1 (contrato_conv_prep_g1): g1_controles lê si (k), so (k+1), cu (k+3)
        const uint64_t e=parametro(c,t,Parametro::ENTRADA_ISOLADA),T=parametro(c,t,Parametro::CONTEXTO);
        if ((e!=2 && e!=3) || (T!=1 && T!=4)) return false;
        const uint64_t k=e==2 ? 6*T+3 : 7*T+4;
        return p5_imutavel(c,t,k) && p5_imutavel(c,t,k+1) && p5_imutavel(c,t,k+3);
    }
    case 13: return p5_imutavel(c,t,1);                            // contrato_snapshot_ple: slots
    case 14: return p5_imutaveis(c,t,3,7);                         // validar_publicacao_ple_caller: controles
    case 15:
        if (op==Opcode::PLE_GATHER) return false;                  // ids do hash (valor da lista)
        if (op==Opcode::PLE_HASH)                                  // validar_ple_caller: starts, sizes, offsets
            return p5_imutavel(c,t,2) && p5_imutaveis(c,t,4,5);
        return true;                                               // PLE_GATE (e recusas de forma): só metadados
    case 16: case 17: return true;                                 // contrato_bf16_ple / contrato_gemm_ple
    case 18: return generica_descritor(c,t,op);                    // contrato de forma + NORMA genérica
    case 19: return p5_imutaveis(c,t,3,7);                         // contrato_conv_ple_pool: controles
    default: return false;
    }
}

__device__ inline ClasseValidacao classe_validacao(const ConfigRuntime& c,const TarefaGPU& t) {
    const uint64_t corpo=parametro(c,t,Parametro::CORPO);
    const auto op=static_cast<Opcode>(t.opcode);
    switch (faixa_corpo(corpo)) {
    case FaixaCorpo::HC:
        if (corpo==2) return ClasseValidacao::DESCRITOR;
        // PORTE-395 PLE-CORPO: o PLE_GATE a16 (CORPO 0, ple_gate_a16_forma) é validado inteiro por contrato_ple_gate_a16,
        // que só lê descritor, metadados dos vínculos (ple_a16_faixa) e blockDim: classe DESCRITOR, como a NORMA PLE
        // a16 do CORPO 18. Sem isto cai em VIVA (implementado_ple) e o harness de admissão o recusa na faixa HC.
        if (ple_gate_a16_forma(c,t)) return ClasseValidacao::DESCRITOR;
        return generica_descritor(c,t,op) ? ClasseValidacao::DESCRITOR : ClasseValidacao::VIVA;
    case FaixaCorpo::GDN_PLE:
        // PORTE-395 INTEG: a recorrência da F3-GDN (CORPOS 6/9/11, ENTRADA_ISOLADA 7) só confere metadados no contrato;
        // o controle do passo (dado vivo) é conferido pelo próprio corpo, que grava DESCRITOR_INVALIDO se não valer.
        if (gdn_rec_forma(c,t)) return ClasseValidacao::DESCRITOR;
        if (p5_descritor_gdn_ple(c,t,corpo,op)) return ClasseValidacao::DESCRITOR;
        switch (corpo) {
        case 4: return ClasseValidacao::DESCRITOR;
        // R90: R73/G1 (CORPO 6, ENTRADA_ISOLADA 1/2/3) e publishers R73/G2 (CORPO 10, ENTRADA_ISOLADA 1/2) leem
        // controles por r73_i32 (valor de buffer): validador inteiro antes do corpo.
        // P2-DEQUEUE: publishers R73 (1) e G2 (2) e conv R73 (1) / G1 (>= 2) em duas partes, nas mesmas condições
        // de macro em que validar_gdn_composto os seleciona; o resto como antes.
        case 10: {
            const uint64_t e=parametro(c,t,Parametro::ENTRADA_ISOLADA);
            if (e==0) return ClasseValidacao::DESCRITOR;
            if (e==1) return ClasseValidacao::DESCRITOR_E_VIVA;
            if (e==2) return ClasseValidacao::DESCRITOR_E_VIVA;
            return ClasseValidacao::VIVA;
        }
        case 6: {
            const uint64_t e=parametro(c,t,Parametro::ENTRADA_ISOLADA);
            if (e==0) return ClasseValidacao::DESCRITOR_E_VIVA;
            if (e==1) return ClasseValidacao::DESCRITOR_E_VIVA;
            if (e>=2) return ClasseValidacao::DESCRITOR_E_VIVA;
            return ClasseValidacao::VIVA;
        }
        case 7: case 11: case 12:  // contrato de forma (2) + ramo genérico
            return generica_descritor(c,t,op) ? ClasseValidacao::DESCRITOR : ClasseValidacao::VIVA;
        case 8: return ClasseValidacao::DESCRITOR_E_VIVA;
        case 9:
            if (op==Opcode::GDN_ATUALIZAR && t.acessos_quantidade==15 && parametro(c,t,Parametro::TAMANHO)==1)
                return ClasseValidacao::DESCRITOR_E_VIVA;
            return generica_descritor(c,t,op) ? ClasseValidacao::DESCRITOR : ClasseValidacao::VIVA;
        default: return ClasseValidacao::VIVA;
        }
    case FaixaCorpo::MOE:
        // Toda a faixa 40..59 é DESCRITOR: validar_moe_composto não lê nenhum valor produzido no forward (ver o
        // cabeçalho). Mesmo validador, validado no memo/prevalidação.
        return corpo>=40 && corpo<=59 ? ClasseValidacao::DESCRITOR : ClasseValidacao::VIVA;
    case FaixaCorpo::QSA:
        return qsa_composto::validar_tem_parte_viva(c,t) ? ClasseValidacao::DESCRITOR_E_VIVA : ClasseValidacao::DESCRITOR;
    case FaixaCorpo::SAIDA:
        return corpo==60 || corpo==65 || corpo==67 ? ClasseValidacao::DESCRITOR_E_VIVA : ClasseValidacao::DESCRITOR;
    default:
        return ClasseValidacao::VIVA;
    }
}

// Parte de descritor de DESCRITOR_E_VIVA: validar_tarefa(t) == descritor_parcial(t) && viva_parcial(t).
// (faixa GDN_PLE -> validar_gdn_composto; CORPO 8 exige o opcode, como o case 8 de validar_gdn_composto.)
// P2-DEQUEUE: mesma seleção de validar_tarefa por faixa/CORPO/ENTRADA_ISOLADA (validar_gdn_composto,
// validar_saida_composta, qsa_composto::validar); cada par p2_*_descritor/_vivo é a divisão literal do contrato
// (native/validacao_p2_dequeue.h: contrato = descritor && vivo). Só são chamadas nas classes DESCRITOR_E_VIVA.
// @param c configuração de runtime com acessos e vínculos
// @param t tarefa da classe DESCRITOR_E_VIVA
// @return true se a parte de descritor do contrato vale
// @llmdoc O CORPO 4 é sempre DESCRITOR (validador inteiro na prevalidação) e não passa por aqui.
__device__ inline bool descritor_parcial(const ConfigRuntime& c,const TarefaGPU& t) {
    const uint64_t corpo=parametro(c,t,Parametro::CORPO);
    switch (faixa_corpo(corpo)) {
    case FaixaCorpo::QSA: return qsa_composto::validar_descritor(c,t);
    case FaixaCorpo::SAIDA:
        switch (corpo) {
        case 60: return p2_embedding_u6_descritor(c,t);
        case 65: return p2_selecionar_u6_descritor(c,t);
        case 67: return p2_ids_draft_u6_descritor(c,t);
        default: return validar_saida_composta(c,t,corpo);
        }
    default: break;
    }
    switch (corpo) {
    case 6: {
        if (parametro(c,t,Parametro::ENTRADA_ISOLADA)>=2) return p2_conv_prep_g1_descritor(c,t);
        if (parametro(c,t,Parametro::ENTRADA_ISOLADA)==1) return p2_conv_gdn_r73_descritor(c,t);
        return contrato_conv_gdn_pool_descritor(c,t);
    }
    case 8: return t.opcode==uint32_t(Opcode::GDN_RECONSTRUIR) && validar_reconstrucao_gdn_descritor(c,t);
    case 9: return validar_gdn_t1_records_descritor(c,t);
    case 10: {
        if (parametro(c,t,Parametro::ENTRADA_ISOLADA)==2) return p2_publicar_gdn_g2_descritor(c,t);
        if (parametro(c,t,Parametro::ENTRADA_ISOLADA)==1) return p2_publicar_gdn_r73_descritor(c,t);
        return contrato_publicar_gdn(c,t);
    }
    default: return false;
    }
}
__device__ inline bool viva_parcial(const ConfigRuntime& c,const TarefaGPU& t) {
    const uint64_t corpo=parametro(c,t,Parametro::CORPO);
    switch (faixa_corpo(corpo)) {
    case FaixaCorpo::QSA: return qsa_composto::validar_vivo(c,t);
    case FaixaCorpo::SAIDA:
        switch (corpo) {
        case 60: return p2_embedding_u6_vivo(c,t);
        case 65: return p2_selecionar_u6_vivo(c,t);
        case 67: return p2_ids_draft_u6_vivo(c,t);
        default: return true;
        }
    default: break;
    }
    switch (corpo) {
    case 6: {
        if (parametro(c,t,Parametro::ENTRADA_ISOLADA)>=2) return p2_conv_prep_g1_vivo(c,t);
        if (parametro(c,t,Parametro::ENTRADA_ISOLADA)==1) return p2_conv_gdn_r73_vivo(c,t);
        return contrato_conv_gdn_pool_vivo(c,t);
    }
    case 8: return validar_reconstrucao_gdn_vivo(c,t);
    case 9: return validar_gdn_t1_records_vivo(c,t);
    case 10: {
        if (parametro(c,t,Parametro::ENTRADA_ISOLADA)==2) return p2_publicar_gdn_g2_vivo(c,t);
        if (parametro(c,t,Parametro::ENTRADA_ISOLADA)==1) return p2_publicar_gdn_r73_vivo(c,t);
        return true;
    }
    default: return false;
    }
}

// Marcas em visitas[t] (bits 8..10; os bits 0..1 continuam 0/1/2 do protocolo de visitas).
constexpr uint32_t PRE_VALIDA=1u<<8, PRE_INVALIDA=1u<<9, PRE_NAO_IMPLEMENTADA=1u<<10,
    PRE_PARCIAL=PRE_VALIDA|PRE_INVALIDA, PRE_MASCARA=7u<<8, VISITA_MASCARA=0xffu;
__device__ inline uint32_t prevalidar_tarefa(const ConfigRuntime& c,const TarefaGPU& t) {
    if (!implementado(static_cast<Opcode>(t.opcode))) return PRE_NAO_IMPLEMENTADA;
    switch (classe_validacao(c,t)) {
    case ClasseValidacao::DESCRITOR: return validar_tarefa(c,t) ? PRE_VALIDA : PRE_INVALIDA;
    case ClasseValidacao::DESCRITOR_E_VIVA: return descritor_parcial(c,t) ? PRE_PARCIAL : PRE_INVALIDA;
    default: return 0u;
    }
}
} // namespace megakernel::operadores
