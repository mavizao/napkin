// PORTE-395: programa estático de produção de uma lista de tarefas (modo CADEIA de calibracao.h), só host.
// Responsabilidades:
//   1. montar o programa por CTA (EntradaCadeia, prog_off e pais) de qualquer lista de tarefas para um grid, em ordem
//      topológica por nível e rodízio entre as CTAs (montar_programa_tarefas): o núcleo único do passo sintético e
//      do serve do mk395_host (host_win) e das provas da INTEG (native/gfx1151/integ);
//   2. montar o descritor DestinoCalib desse programa com os vetores no device (montar_descritor), com a alocação
//      dada por quem chama (vetores da sessão no mk395_host, hipMalloc direto nas provas);
//   3. descrever a pré-carga do começo de cada linha do peso (PRE_HC_BAIXO_PEDACOS pedaços de 512 B) nas entradas do
//      down do HC do verify (marcar_pre_carga_hc_baixo, PRE-HC-BAIXO), quando quem chama liga o bit 16
//      (MODO_CADEIA_PRE) do modo.
// @package megakernel.native.gfx1151
// @llmdoc Header só de host, sem POSIX e sem HIP (compila no Windows com o ROCm 10.1 e no Linux). Depende de
//   grafo_abi.h (TarefaGPU, Opcode) e de calibracao.h (EntradaCadeia, DestinoCalib, modos). Toda recusa é exceção
//   (std::runtime_error); nada devolve valor padrão silencioso. O device recusa ainda o que só ele confere (grid do
//   lançamento, modo de produção, memo).
#pragma once
#include <algorithm>
#include <cstdint>
#include <map>
#include <stdexcept>
#include <utility>
#include <vector>
#include "grafo_abi.h"
#include "calibracao.h"

namespace megakernel::programa_estatico {

/** Programa estático por CTA (modo CADEIA de calibracao.h). */
struct ProgramaCadeia {
    std::vector<calibracao::EntradaCadeia> entradas;
    std::vector<uint32_t> prog_off, pais;
    uint32_t niveis=0;
    uint32_t contadores=0;  ///< contadores de grupo dos leques largos (0 = sem MODO_CADEIA_GRUPO)
};

/** Bits do programa estático de produção das provas e do serve: CADEIA | INV | PRODUCAO | VALIDA_MEMO (24588). */
inline constexpr uint32_t MODO_PRODUCAO_MEMO=calibracao::MODO_CADEIA|calibracao::MODO_CADEIA_INV|
                                             calibracao::MODO_CADEIA_PRODUCAO|calibracao::MODO_VALIDA_MEMO;

/**
 * Monta o programa estático de produção de uma lista de tarefas para um grid: todas as tarefas, com o FIM.
 *
 * @tparam Pais função (uint32_t i) -> std::pair<const uint32_t*, size_t> com os pais da tarefa i
 * @param tarefas tarefas da lista (id = posição)
 * @param pais_de pais de cada tarefa; todo pai tem id menor que o da filha
 * @param grid CTAs do lançamento (o grid operacional da captura ou o grid da prova)
 * @return ProgramaCadeia com n = tarefas da lista, idx = posição na ordem por nível
 * @throws std::runtime_error: grid zero, lista vazia, pai com id maior ou igual ao da filha, FIM com acessos,
 *   produtora em dois leques largos diferentes ou contadores de grupo acima do limite do descritor
 * @llmdoc Ordem global por (nível, id); a k-ésima tarefa vai para a CTA k mod grid; a lista de cada CTA fica em nível
 *   crescente, e todo pai tem nível menor: cada CTA sempre chega às entradas cujos pais já publicaram (sem impasse).
 *   pre_buffer = 0xffffffff (sem pré-carga); reservado = 0 salvo nas produtoras de leque largo (sem fusão nem validação
 *   cedo). O FIM (sentinela sem acessos nem corpo) entra sem pais, como no plano `producao` do CDNA
 *   (cadeia_estatica_mi300.py): o término do programa é a barreira final do executor, e no MKG1 do serve o FIM tem
 *   todas as outras tarefas como pais (48 916 no decode-m1), acima de PAIS_MAXIMOS. Leque largo (LEQUE-LARGO,
 *   calibracao.h, bit 4096): uma tarefa com mais de PAIS_MAXIMOS pais distintos espera contadores de grupo em vez de
 *   uma bandeira por pai. Cada conjunto de pais largo distinto é partido em blocos de até GRUPO_K_MAXIMO produtoras,
 *   um contador por bloco (reservado da produtora = ENTRADA_GRUPO | contador << 16); toda consumidora com o mesmo
 *   conjunto recebe as entradas PAI_GRUPO | k << GRUPO_SUB_BITS | contador. Uma produtora só soma num contador: se ela
 *   estiver em dois conjuntos largos diferentes, é erro. Sem leque largo, contadores = 0 e nenhuma entrada usa grupo.
 */
template<class Pais>
inline ProgramaCadeia montar_programa_tarefas(const std::vector<TarefaGPU>& tarefas,Pais pais_de,uint32_t grid) {
    if(!grid) throw std::runtime_error("programa estático com grid zero");
    if(tarefas.empty()) throw std::runtime_error("programa estático de uma lista vazia");
    const size_t nt=tarefas.size();
    const auto pais_entrada=[&](uint32_t t) -> std::pair<const uint32_t*,size_t> {
        if(tarefas[t].opcode!=uint32_t(Opcode::FIM)) return pais_de(t);
        if(tarefas[t].acessos_quantidade) throw std::runtime_error("FIM com acessos no programa estático de produção");
        return {nullptr,0};
    };
    std::vector<uint32_t> nivel(nt,0),ordem(nt);
    for(uint32_t i=0;i<nt;++i) {
        const auto [ps,n]=pais_entrada(i);
        for(size_t k=0;k<n;++k) {
            if(ps[k]>=i) throw std::runtime_error("pai com id maior ou igual ao da filha na lista do programa estático");
            nivel[i]=std::max(nivel[i],nivel[ps[k]]+1);
        }
        ordem[i]=i;
    }
    std::stable_sort(ordem.begin(),ordem.end(),[&](uint32_t a,uint32_t b){ return nivel[a]<nivel[b]; });
    std::vector<uint32_t> idx(nt);
    for(uint32_t k=0;k<nt;++k) idx[ordem[k]]=k;
    std::vector<std::vector<uint32_t>> listas(grid);
    for(uint32_t k=0;k<nt;++k) listas[k%grid].push_back(ordem[k]);
    ProgramaCadeia p;
    // Leques largos: conjunto de pais distintos -> entradas PAI_GRUPO; contador_de[t] = contador + 1 da produtora t.
    std::map<std::vector<uint32_t>,std::vector<uint32_t>> grupos;
    std::vector<uint32_t> contador_de(nt,0);
    std::vector<const std::vector<uint32_t>*> grupo_de(nt,nullptr);
    for(uint32_t t:ordem) {
        const auto [ps,n]=pais_entrada(t);
        if(n<=calibracao::PAIS_MAXIMOS) continue;
        std::vector<uint32_t> conjunto(ps,ps+n);
        std::sort(conjunto.begin(),conjunto.end());
        conjunto.erase(std::unique(conjunto.begin(),conjunto.end()),conjunto.end());
        if(conjunto.size()<=calibracao::PAIS_MAXIMOS) continue;  // pais repetidos: cabe na lista de bandeiras
        auto [it,novo]=grupos.try_emplace(conjunto);
        if(novo) for(size_t i0=0;i0<conjunto.size();i0+=calibracao::GRUPO_K_MAXIMO) {
            const size_t k=std::min<size_t>(calibracao::GRUPO_K_MAXIMO,conjunto.size()-i0);
            const uint32_t c=p.contadores++;
            if(p.contadores>calibracao::CONTADORES_MAXIMOS || c>calibracao::GRUPO_SUB_MASCARA)
                throw std::runtime_error("leque largo: contadores de grupo acima do limite do descritor");
            for(size_t j=i0;j<i0+k;++j) {
                const uint32_t produtora=conjunto[j];
                if(contador_de[produtora]) throw std::runtime_error("leque largo: produtora em dois conjuntos de pais largos");
                contador_de[produtora]=c+1;
            }
            it->second.push_back(calibracao::PAI_GRUPO|(uint32_t(k)<<calibracao::GRUPO_SUB_BITS)|c);
        }
        grupo_de[t]=&it->second;
    }
    for(uint32_t b=0;b<grid;++b) {
        p.prog_off.push_back(uint32_t(p.entradas.size()));
        for(uint32_t t:listas[b]) {
            const auto [ps,n]=pais_entrada(t);
            calibracao::EntradaCadeia e{};
            e.tarefa=t;e.idx=idx[t];e.pais_inicio=uint32_t(p.pais.size());
            e.pre_buffer=0xffffffffu;
            if(contador_de[t]) e.reservado=calibracao::ENTRADA_GRUPO|((contador_de[t]-1)<<16);
            if(grupo_de[t]) {
                p.pais.insert(p.pais.end(),grupo_de[t]->begin(),grupo_de[t]->end());
            } else {
                // Acima de PAIS_MAXIMOS só com pais repetidos (o conjunto distinto coube; o largo foi para grupo_de):
                // a lista vai sem repetição.
                std::vector<uint32_t> unicos;
                const uint32_t* lista=ps;
                size_t m=n;
                if(n>calibracao::PAIS_MAXIMOS) {
                    unicos.assign(ps,ps+n);
                    std::sort(unicos.begin(),unicos.end());
                    unicos.erase(std::unique(unicos.begin(),unicos.end()),unicos.end());
                    lista=unicos.data();m=unicos.size();
                }
                for(size_t k=0;k<m;++k) p.pais.push_back(idx[lista[k]]);
            }
            e.pais_n=uint32_t(p.pais.size())-e.pais_inicio;
            p.entradas.push_back(e);
            p.niveis=std::max(p.niveis,nivel[t]+1);
        }
    }
    p.prog_off.push_back(uint32_t(p.entradas.size()));
    if(p.pais.empty()) p.pais.push_back(0);
    return p;
}

/** Forma do down do HC W8A16 que recebe a pré-carga (PRE-HC-BAIXO): GEMM CORPO 2, K 10240, N 324 ou 320, M 4. */
inline constexpr uint32_t PRE_HC_BAIXO_CORPO=2,PRE_HC_BAIXO_K=10240,PRE_HC_BAIXO_N_INJECT=324,PRE_HC_BAIXO_N_FINAL=320,
                          PRE_HC_BAIXO_M=4;
/** Teto de bytes por entrada da pré-carga no device (pesos_pre::MAXIMO_BYTES, native/gfx1151/pesos_pre.h). */
inline constexpr uint64_t PRE_HC_BAIXO_MAXIMO_BYTES=262144;
/** Pedaço de K que um passo do anel do down lê por linha (qh_gemv_valu_anel, pesos_pre::PEDACO_UNIDADES · 16). */
inline constexpr uint32_t PRE_HC_BAIXO_PEDACO_BYTES=512;
/**
 * Pedaços de 512 B pré-carregados por linha (r134, verify-hcnorma-r2): os 4 primeiros dos 20 de K = 10240.
 * @llmdoc A pré-carga inteira (20 pedaços, 160 KiB por entrada, ~3,3 MiB por nível) caía na janela do MoE combinar e
 *   da HC norma, pais do down no caminho crítico do módulo, e os deixava 2–4× mais lentos (958b × 728). Com 4 pedaços
 *   são 2 KiB por linha, 32 KiB (uma leva da wave 1) por entrada de 16 linhas: os 4 primeiros passos do anel de cada
 *   bloco. Múltiplo de pesos_pre::PEDACO_UNIDADES, então o device mantém a ordem intercalada por pedaço.
 */
inline constexpr uint32_t PRE_HC_BAIXO_PEDACOS=4;
static_assert(PRE_HC_BAIXO_PEDACOS>=1 && PRE_HC_BAIXO_PEDACOS*PRE_HC_BAIXO_PEDACO_BYTES<=PRE_HC_BAIXO_K
              && PRE_HC_BAIXO_K%PRE_HC_BAIXO_PEDACO_BYTES==0,
              "PRE-HC-BAIXO: pedaços pré-carregados dentro da linha de K bytes");

/**
 * PRE-HC-BAIXO (frente hc-cima-espera-r1): descreve nas entradas do down do HC W8A16 do verify (M 4) a pré-carga do
 * peso da própria tarefa durante a espera dos pais (PESOS-PRE, bit 16 MODO_CADEIA_PRE de calibracao.h).
 *
 * @param p programa de montar_programa_tarefas (as entradas reconhecidas recebem os campos pre_*)
 * @param tarefas tarefas da lista (id = posição)
 * @param acessos tabela de acessos da lista
 * @param parametros tabela de parâmetros da lista
 * @return uint32_t entradas marcadas
 * @throws std::runtime_error: tarefa com a forma do down HC (GEMM, CORPO 2, K 10240, N 324/320, M 4) e acesso de peso
 *   fora do contrato do GEMV (a1 = linhas inicio..inicio+quantidade inteiras), ou região acima do teto do device
 * @llmdoc Contrato conferido = o span do acesso de peso a1 da tarefa, que o corpo já lê inteiro (qh_contrato_gemv
 *   confere o span e o FP8 de 1 B): quantidade linhas de K bytes a partir de inicio·K. Região pré-carregada (r134) = o
 *   começo de cada linha desse span: quantidade segmentos de PRE_HC_BAIXO_PEDACOS · 512 B, passo K, a partir de
 *   inicio·K; com o segmento múltiplo de 512 B o device pré-carrega na ordem intercalada por pedaço
 *   (pesos_pre::deslocamento), a mesma do anel do down, e cobre os primeiros passos de todas as linhas. Nenhum valor de
 *   tarefa muda: o device só lê a região (subconjunto do span) e descarta. As demais entradas ficam sem pré-carga
 *   (pre_buffer = 0xffffffff), como em montar_programa_tarefas; programas sem down M 4 (drafts, re-drafts salvo o redraft-m4, que
 *   marca 20, publicar, prefill) saem iguais. LOTE-PESOS-P2: o down na forma por vagas (2 ou 4 blocos de 3 + M acessos,
 *   um por vaga, com o mesmo peso; contratos_w8a16::gemv) é reconhecido pela contagem e pré-carrega a região do a1 do
 *   bloco 0, que é a mesma faixa de linhas lida por todas as vagas da tarefa.
 */
inline uint32_t marcar_pre_carga_hc_baixo(ProgramaCadeia& p,const std::vector<TarefaGPU>& tarefas,
                                          const std::vector<AcessoGPU>& acessos,
                                          const std::vector<ParametroGPU>& parametros) {
    const auto parametro=[&](const TarefaGPU& t,Parametro id) -> uint64_t {
        if(uint64_t(t.parametros_inicio)+t.parametros_quantidade>parametros.size())
            throw std::runtime_error("PRE-HC-BAIXO: parâmetros da tarefa fora da tabela");
        for(uint32_t i=t.parametros_inicio;i<t.parametros_inicio+t.parametros_quantidade;++i)
            if(parametros[i].id==uint32_t(id)) return uint64_t(parametros[i].valor_lo)|(uint64_t(parametros[i].valor_hi)<<32);
        return 0;
    };
    uint32_t marcadas=0;
    for(auto& e:p.entradas) {
        if(e.tarefa>=tarefas.size()) throw std::runtime_error("PRE-HC-BAIXO: entrada com tarefa fora da lista");
        const TarefaGPU& t=tarefas[e.tarefa];
        if(t.opcode!=uint32_t(Opcode::GEMM) || parametro(t,Parametro::CORPO)!=PRE_HC_BAIXO_CORPO
           || parametro(t,Parametro::K)!=PRE_HC_BAIXO_K || parametro(t,Parametro::M)!=PRE_HC_BAIXO_M
           || parametro(t,Parametro::FP8)) continue;
        const uint64_t n=parametro(t,Parametro::N);
        if(n!=PRE_HC_BAIXO_N_INJECT && n!=PRE_HC_BAIXO_N_FINAL) continue;
        // LOTE-PESOS-P2 / B7.3: a forma por vagas tem 2, 3 ou 4 blocos de 3 + M acessos com o mesmo peso (a1 do bloco 0)
        constexpr uint32_t BLOCO=3u+PRE_HC_BAIXO_M;
        if((t.acessos_quantidade!=BLOCO && t.acessos_quantidade!=2u*BLOCO &&
            t.acessos_quantidade!=3u*BLOCO && t.acessos_quantidade!=4u*BLOCO) ||
           uint64_t(t.acessos_inicio)+t.acessos_quantidade>acessos.size())
            throw std::runtime_error("PRE-HC-BAIXO: down HC com acessos fora do contrato do GEMV");
        const AcessoGPU& a=acessos[t.acessos_inicio+1];
        const uint64_t inicio=uint64_t(a.inicio_lo)|(uint64_t(a.inicio_hi)<<32);
        const uint64_t quantidade=uint64_t(a.quantidade_lo)|(uint64_t(a.quantidade_hi)<<32);
        if(!t.quantidade || t.inicio%4u || t.quantidade%4u || uint64_t(t.inicio)+t.quantidade>n
           || inicio!=uint64_t(t.inicio)*PRE_HC_BAIXO_K || quantidade!=uint64_t(t.quantidade)*PRE_HC_BAIXO_K)
            throw std::runtime_error("PRE-HC-BAIXO: acesso de peso do down HC fora das linhas da tarefa");
        if(quantidade>PRE_HC_BAIXO_MAXIMO_BYTES)
            throw std::runtime_error("PRE-HC-BAIXO: região da pré-carga acima do teto do device");
        e.pre_buffer=a.buffer;
        e.pre_nseg=t.quantidade;
        e.pre_seg_bytes=PRE_HC_BAIXO_PEDACOS*PRE_HC_BAIXO_PEDACO_BYTES;
        e.pre_inicio_bytes=inicio;
        e.pre_passo_bytes=PRE_HC_BAIXO_K;
        ++marcadas;
    }
    return marcadas;
}

/**
 * Descritor do programa estático de produção (DestinoCalib) com os vetores no device.
 *
 * @tparam Copiar função (const void* dados, size_t bytes) -> uint64_t: endereço device novo, alinhado a 256 B, com os
 *   bytes copiados (dados != nullptr) ou zerados (dados == nullptr); recusa é exceção
 * @param prog programa (montar_programa_tarefas)
 * @param modo bits de calibracao.h (CADEIA | INV | PRODUCAO, opcionalmente VALIDA_MEMO)
 * @param grid grid do lançamento (grid_programa = ctas_cadeia = grid)
 * @param copiar alocação de quem chama (dona dos vetores até o fim do uso do descritor)
 * @param saida recebe o endereço dos registros (RegistroCalib[n], zerados)
 * @param bandeiras recebe o endereço das bandeiras ((n + contadores) x 128 B, zeradas)
 * @return calibracao::DestinoCalib com ativo = 0 (quem arma é mk_captura_cadeia ou o lançamento direto da prova)
 * @throws std::runtime_error: programa vazio ou os de `copiar`
 * @llmdoc Com MODO_VALIDA_MEMO o memo uint32_t[1+n] vai em `carga` (zerado) e a época 1 em `carga_bytes`: o 1º
 *   lançamento valida a parte DESCRITOR de todas as entradas e a parte VIVA na CTA dona, depois dos pais. Programa com
 *   leque largo (prog.contadores > 0): o descritor leva MODO_CADEIA_GRUPO e os contadores, nas linhas n.. das
 *   bandeiras (zeradas junto).
 */
template<class Copiar>
inline calibracao::DestinoCalib montar_descritor(const ProgramaCadeia& prog,uint32_t modo,uint32_t grid,Copiar copiar,
                                                 uint64_t& saida,uint64_t& bandeiras) {
    const uint32_t n=uint32_t(prog.entradas.size());
    if(!n) throw std::runtime_error("descritor de um programa estático vazio");
    calibracao::DestinoCalib d{};
    saida=copiar(nullptr,size_t(n)*sizeof(calibracao::RegistroCalib));
    bandeiras=copiar(nullptr,(size_t(n)+prog.contadores)*calibracao::BANDEIRA_PASSO*4);
    d.saida=saida;d.n=n;d.modo=modo;d.reps=1;d.grid_programa=grid;d.ctas_cadeia=grid;
    if(prog.contadores) { d.modo|=calibracao::MODO_CADEIA_GRUPO;d.contadores=prog.contadores; }
    d.programa=copiar(prog.entradas.data(),prog.entradas.size()*sizeof(prog.entradas[0]));
    d.prog_off=copiar(prog.prog_off.data(),prog.prog_off.size()*4);
    d.pais=copiar(prog.pais.data(),prog.pais.size()*4);
    d.bandeiras=bandeiras;
    if(modo&calibracao::MODO_VALIDA_MEMO) { d.carga=copiar(nullptr,size_t(n+1)*4);d.carga_bytes=1; }
    return d;
}

}  // namespace megakernel::programa_estatico
