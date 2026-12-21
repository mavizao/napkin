// PORTE-395 HOST-SERVE: plano dos bancos de peso nos leiautes fundidos dos contratos da INTEG e transformação de cada
// tensor do checkpoint cru, sem HIP (testável na CPU).
// Responsabilidades:
//   1. classificar cada tensor do checkpoint MXFP4-PLEFP8 e dar-lhe o destino exigido pelos contratos de device
//      (docs/PORTE-GFX1151-STUBS.md §9.gdnrec, §9.moe, §9.qsahc):
//      - GDN: in_proj INT8 [16480][2560] na ordem qkv|z|b|a (`Lii.gdn.in_proj.peso`/`.escala`), out_proj INT8, conv1d,
//        A_log, dt_bias e norma em F32;
//      - QSA: entrada INT8 [13952][2560] = q_proj | k_proj | v_proj | indexer.index_qk_proj (`Lii.qsa.entrada.*`),
//        o_proj INT8, q_norm/k_norm/iq_norm/ik_norm em F32;
//      - HC (attn e mlp de cada camada, mixer final do MTP): down+inject INT8 [324][10240] (mixer: só o down, 320),
//        up INT8 [10240][320] com a linha r·2560 + d do checkpoint gravada em d·4 + r (escala na mesma ordem), norma F32;
//      - MoE do target: seis bancos MXFP4 ladrilhados [513] (`Lii.moe.gw/gs/uw/us/dw/ds`), router BF16 [512][2560] e
//        shared_expert_gate BF16 [2560] em bancos próprios;
//      - MTP: experts BF16 → INT8 por canal empilhados [513][N][K] + escala [513][N];
//      - o resto 2D BF16 (embedding, lm_head, fc do MTP, PLE key/value…) INT8 por canal; vetores fora dos contratos
//        e I64 seguem como vêm, cada um no seu banco;
//   2. transformar o cru de um tensor nos bytes do destino (INT8 por canal da int8_canal/v2, BF16 → F32, permutação
//      do up do HC, ladrilho MXFP4) e entregá-los a um callback (hipMemcpy no host, arquivo na prova de CPU);
//   3. ligar os nomes de buffer do emissor (runtime/emissor_w8a16_395.py) aos bancos (`banco_do_binding`).
// @package megakernel.host_win
// @llmdoc A regra do INT8 é a de modelo/pesos_mxfp4.py::_eh_int8 (REGRA_INT8 = "int8_canal/v2:router+shared_gate-bf16"):
//   todo BF16 2D, exceto `.mlp.gate.weight` e `.mlp.shared_expert_gate.weight`; a conta é a de
//   modelo/quantizacao_mx.py::quantizar_int8_por_canal. A fusão é só posição de linhas: o INT8 é por linha, então
//   quantizar cada parte e concatenar dá os mesmos bytes que quantizar a matriz fundida. Toda divergência de nome,
//   forma ou dtype é exceção.
#pragma once
#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <regex>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>
#include "json_minimo.h"
#include "../native/gfx1151/dimensoes_modelo.h"

namespace megakernel::host_win {

/** Banco alocado pelo host (peso, estado, fora ou f6 = área da prova sintética). */
struct Banco {
    std::string classe, nome, dtype, forma;
    uint64_t bytes=0;
    int camada=-1;
    uint64_t endereco=0;
    uint64_t bytes_delta_e8m0=0;  ///< > 0 quando o banco E8M0 MoE já reside comprimido em Delta-E8M0 na VRAM
};

/** Tensor do checkpoint (cabeçalho safetensors). */
struct TensorCru {
    std::string nome, dtype, shard;
    std::vector<uint64_t> forma;
    uint64_t inicio=0, bytes=0;  // deslocamento absoluto no arquivo (8 + cabeçalho + data_offsets[0])
};

/** Transformação de um tensor na carga. */
enum class Transformacao { BRUTO, INT8_CANAL, BF16_F32, MXFP4_PESO, MXFP4_ESCALA, MXFP4_DENSA_BF16, MXFP4_EXPERT_BF16 };

/** Destino de um tensor: banco(s), deslocamento e transformação. */
struct Destino {
    Transformacao t=Transformacao::BRUTO;
    uint32_t banco=0, banco_escala=0;  // índices em Plano::bancos; banco_escala no INT8 por canal e no MXFP4 denso
    uint64_t desl=0, desl_escala=0;    // bytes dentro dos bancos
    uint32_t lanes=0;                  // MXFP4: L lanes por linha do leiaute ladrilho
    bool permutar_hc=false;            // INT8 do up do HC: linha r·2560 + d → d·4 + r
};

/** Plano: bancos na ordem de alocação e destino de cada tensor carregado. */
struct Plano {
    std::vector<Banco> bancos;
    std::map<std::string,uint32_t> indice;
    std::vector<std::pair<TensorCru,Destino>> tensores;  // tensores que sobem para a GPU
    std::vector<std::pair<uint32_t,std::vector<float>>> calculados;  // bancos F32 calculados do config (RoPE)
    uint64_t fora_bytes=0, fora_tensores=0;
    bool gdn_mxfp4=false;  ///< true quando qualquer modo GDN MXFP4 (1..6) está ativo
    int gdn_mxfp4_modo=0;  ///< 0=INT8, 1=tudo, 2=sem_ab (b+a INT8), 3=out (só out_proj), 4=out_miolo, 5=qsa_sem_ab, 6=qsa_sem_ab_moe_int8
    bool mtp_moe_mxfp4=false;  ///< true no modo=5 ou opt-in MK395_MTP_MOE_MXFP4=1 (só experts MoE do MTP em MXFP4)
    /**
     * Banco pelo nome, criado na primeira vez.
     *
     * @param classe peso ou estado
     * @param nome nome do banco
     * @param dtype dtype no formato do 395
     * @param bytes tamanho (alinhado a 256 B aqui)
     * @param forma forma lógica (texto)
     * @param camada camada (48 = MTP, -1 = global)
     * @return uint32_t índice do banco
     * @throws std::runtime_error: banco reaberto com outro tamanho ou dtype
     */
    uint32_t banco(const std::string& classe,const std::string& nome,const std::string& dtype,uint64_t bytes,
                   const std::string& forma,int camada) {
        bytes=(bytes+255)/256*256;
        const auto it=indice.find(nome);
        if(it!=indice.end()) {
            const auto& b=bancos[it->second];
            if(b.bytes!=bytes || b.dtype!=dtype || b.classe!=classe) throw std::runtime_error("bank reopened with another format: "+nome);
            return it->second;
        }
        bancos.push_back({classe,nome,dtype,forma,bytes,camada,0});
        indice[nome]=uint32_t(bancos.size()-1);
        return uint32_t(bancos.size()-1);
    }
    /**
     * Índice de um banco existente.
     *
     * @param nome nome do banco
     * @return uint32_t índice
     * @throws std::runtime_error: banco ausente do plano
     */
    uint32_t exigir(const std::string& nome) const {
        const auto it=indice.find(nome);
        if(it==indice.end()) throw std::runtime_error("bank missing from the plan: "+nome);
        return it->second;
    }
};

constexpr uint32_t EXPERTS_BLOCOS=uint32_t(dimensoes_modelo::MOE_LINHAS_ROTEADOR),
    EXPERT_COMPARTILHADO=uint32_t(dimensoes_modelo::MOE_INDICE_COMPARTILHADO),
    CAMADA_MTP=uint32_t(dimensoes_modelo::CAMADA_MTP),
    FAIXAS_P4=320, E8M0_MAXIMO_KERNEL=240;
constexpr uint32_t L_GATE_UP=8, L_DOWN=4;  // moe_w4a16_bench.hip da F3-MoE (T = (K/32)/L, W = 32/L)
constexpr uint64_t GDN_LINHAS=uint64_t(dimensoes_modelo::GDN_LINHAS_ENTRADA),
    QSA_ENTRADA_LINHAS=uint64_t(dimensoes_modelo::ATENCAO_LINHAS_ENTRADA),
    HC_RAMOS=uint64_t(dimensoes_modelo::HC_RAMOS),
    HC_H=uint64_t(dimensoes_modelo::OCULTO),
    HC_BAIXO=uint64_t(dimensoes_modelo::HC_POSTO);
constexpr size_t SHARDS_CHECKPOINT=(dimensoes_modelo::MODELO_ID==2) ? 33u : 131u;

/**
 * Lê o cabeçalho de um shard safetensors.
 *
 * @param caminho arquivo (shard completo ou só o cabeçalho: os 8 bytes + o JSON)
 * @return std::vector<TensorCru> tensores do shard (sem __metadata__)
 * @throws std::runtime_error: arquivo ausente, cabeçalho truncado ou malformado
 */
inline std::vector<TensorCru> ler_cabecalho(const std::filesystem::path& caminho) {
    std::ifstream f(caminho,std::ios::binary);
    if(!f) throw std::runtime_error("missing shard: "+caminho.string());
    uint64_t n=0;
    f.read(reinterpret_cast<char*>(&n),8);
    if(!f || !n || n>(64ull<<20)) throw std::runtime_error("invalid safetensors header: "+caminho.string());
    std::string t(size_t(n),'\0');
    f.read(t.data(),std::streamsize(n));
    if(!f) throw std::runtime_error("truncated safetensors header: "+caminho.string());
    const auto raiz=json::analisar(t);
    std::vector<TensorCru> r;
    for(size_t j=0;j<raiz.chaves.size();++j) {
        const auto& k=raiz.chaves[j];const auto& v=raiz.valores[j];
        if(k=="__metadata__") continue;
        TensorCru x;
        x.nome=k;x.dtype=v["dtype"].str();x.shard=caminho.filename().string();
        for(const auto& d:v["shape"].lista) x.forma.push_back(uint64_t(d.inteiro()));
        const auto& o=v["data_offsets"].lista;
        if(o.size()!=2) throw std::runtime_error("invalid data_offsets: "+k);
        x.inicio=8+n+uint64_t(o[0].inteiro());x.bytes=uint64_t(o[1].inteiro()-o[0].inteiro());
        r.push_back(x);
    }
    return r;
}

/**
 * Lê e analisa o config.json (text_config).
 *
 * @param caminho config.json do checkpoint
 * @return json::Valor text_config (ou a raiz, se não houver)
 * @throws std::runtime_error: ausente ou malformado
 */
inline json::Valor ler_config(const std::filesystem::path& caminho) {
    std::ifstream f(caminho,std::ios::binary);
    if(!f) throw std::runtime_error("missing config.json: "+caminho.string());
    const std::string t((std::istreambuf_iterator<char>(f)),{});
    auto raiz=json::analisar(t);
    return raiz.tem("text_config") ? raiz["text_config"] : raiz;
}

/**
 * Forma como texto "[a, b, …]".
 *
 * @param f dimensões
 * @return std::string
 */
inline std::string forma_texto(const std::vector<uint64_t>& f) {
    std::string s="[";
    for(size_t i=0;i<f.size();++i) s+=(i?", ":"")+std::to_string(f[i]);
    return s+"]";
}

/**
 * Exige a forma e o dtype de um tensor.
 *
 * @param x tensor
 * @param dtype dtype exigido
 * @param forma forma exigida
 * @return void
 * @throws std::runtime_error: divergência
 */
inline void exigir_forma(const TensorCru& x,const char* dtype,const std::vector<uint64_t>& forma) {
    if(x.dtype!=dtype || x.forma!=forma)
        throw std::runtime_error("tensor with unexpected shape: "+x.nome+" "+x.dtype+forma_texto(x.forma)+", expected "+dtype+forma_texto(forma));
}

/**
 * Destino INT8 por canal numa faixa de linhas de um banco fundido (peso `<base>.peso` I8 [linhas][k] e escala
 * `<base>.escala` F32 [linhas]).
 *
 * @param p plano
 * @param base nome do banco sem o sufixo
 * @param linhas linhas totais do banco fundido
 * @param k colunas
 * @param linha0 primeira linha deste tensor no banco
 * @param camada camada do banco
 * @return Destino
 */
inline Destino destino_int8(Plano& p,const std::string& base,uint64_t linhas,uint64_t k,uint64_t linha0,int camada) {
    Destino d;
    d.t=Transformacao::INT8_CANAL;
    d.banco=p.banco("peso",base+".peso","I8",linhas*k,forma_texto({linhas,k}),camada);
    d.banco_escala=p.banco("peso",base+".escala","F32_ESCALA",linhas*4,forma_texto({linhas}),camada);
    d.desl=linha0*k;d.desl_escala=linha0*4;
    return d;
}

/**
 * Destino MXFP4 denso por bloco de 32 ladrilhado N16×K32 numa faixa de linhas de um banco fundido (peso
 * `<base>.peso` U8_MXFP4_DENSA [linhas/16][k/32][16][16 B] e escala `<base>.escala` E8M0_DENSA [linhas/16][k/32][16 B]).
 *
 * @param p plano
 * @param base nome do banco sem o sufixo
 * @param linhas linhas totais do banco fundido (exige múltiplo positivo de 16)
 * @param k colunas (exige múltiplo positivo de 32)
 * @param linha0 primeira linha deste tensor no banco (exige múltiplo de 16)
 * @param camada camada do banco
 * @return Destino
 * @throws std::runtime_error: k não múltiplo positivo de 32, linhas não múltiplo positivo de 16 ou linha0 não múltiplo de 16
 * @llmdoc Leiaute ladrilhado N16×K32 (produzido por ladrilhar_densa_mxfp4_n16): cada tile de 16 linhas × 1 grupo K32
 *   ocupa 256 B contíguos em `<base>.peso` e 16 B contíguos em `<base>.escala`.
 */
inline Destino destino_mxfp4_densa(Plano& p,const std::string& base,uint64_t linhas,uint64_t k,uint64_t linha0,int camada) {
    if(!k || k%32!=0)
        throw std::runtime_error("dense MXFP4 destination requires k to be a positive multiple of 32: "+base+" k="+std::to_string(k));
    if(!linhas || linhas%16!=0 || linha0%16!=0)
        throw std::runtime_error("dense MXFP4 destination requires linhas and linha0 to be multiples of 16: "+base+
                                 " linhas="+std::to_string(linhas)+" linha0="+std::to_string(linha0));
    Destino d;
    d.t=Transformacao::MXFP4_DENSA_BF16;
    d.banco=p.banco("peso",base+".peso","U8_MXFP4_DENSA",linhas*(k/2),forma_texto({linhas,k/2}),camada);
    d.banco_escala=p.banco("peso",base+".escala","E8M0_DENSA",linhas*(k/32),forma_texto({linhas,k/32}),camada);
    d.desl=linha0*(k/2);d.desl_escala=linha0*(k/32);
    return d;
}

/**
 * Destino F32 (BF16 do checkpoint convertido sem perda) num banco próprio.
 *
 * @param p plano
 * @param nome banco
 * @param x tensor (BF16)
 * @param camada camada
 * @return Destino
 * @throws std::runtime_error: tensor não BF16
 */
inline Destino destino_f32(Plano& p,const std::string& nome,const TensorCru& x,int camada) {
    if(x.dtype!="BF16") throw std::runtime_error("contract F32 vector is not BF16 in the checkpoint: "+x.nome);
    Destino d;
    d.t=Transformacao::BF16_F32;
    d.banco=p.banco("peso",nome,"F32",x.bytes*2,forma_texto(x.forma),camada);
    return d;
}

/**
 * Frequências do RoPE como a referência (modelo/operacoes.py::frequencias_rope): theta ** (−arange(0, rotary, 2) / rotary)
 * em F32.
 *
 * @param rotary dimensões rotacionadas (head_dim · partial_rotary_factor)
 * @param theta rope_theta
 * @return std::vector<float> rotary/2 frequências
 * @throws std::runtime_error: rotary diferente de 64 ou theta diferente de 1e7 (a tabela é só a do checkpoint)
 * @llmdoc Tabela dos bits F32 que o torch da referência produz (pow F32 vetorizado, 1 ULP): nenhuma potência da libm
 *   reproduz os 32 valores (powf e a potência em double acertam 30 de 32 no WSL), e o candidato tem de ler as mesmas
 *   frequências que o ouro. O teste confere a tabela contra a expressão da referência.
 */
inline std::vector<float> frequencias_rope(uint32_t rotary,double theta) {
    static constexpr uint32_t BITS[32]={0x3f800000,0x3f1ab32b,0x3ebaf81a,0x3e61f836,0x3e088d77,0x3da50957,0x3d47763f,
        0x3cf11176,0x3c91ad39,0x3c301052,0x3bd4ca14,0x3b80967d,0x3b1b690c,0x3abbd3ec,0x3a6301e2,0x3a092e02,0x39a5cb5f,
        0x394860c1,0x38f22ce3,0x3892587f,0x3830df51,0x37d5c442,0x37812dac,0x371c1fc4,0x36bcb0c0,0x36640cc6,0x3609cf4b,
        0x35a68e4c,0x35494c56,0x34f3499c,0x3493048e,0x3431af44};
    if(rotary!=64 || theta!=1e7) throw std::runtime_error("RoPE outside the checkpoint table: rotary="+std::to_string(rotary));
    std::vector<float> r(32);
    std::memcpy(r.data(),BITS,sizeof BITS);
    return r;
}

/**
 * Interpreta o valor da opção gdn_mxfp4 em código numérico canônico (0..6).
 *
 * @param v texto da opção ("0"|"nao", "1"|"sim", "2"|"sem_ab", "3"|"out", "4"|"out_miolo", "5"|"qsa_sem_ab", "6"|"qsa_sem_ab_moe_int8")
 * @return int 0=INT8, 1=tudo, 2=sem_ab, 3=out, 4=out_miolo, 5=qsa_sem_ab (GDN sem_ab + QSA + MTP MXFP4), 6=qsa_sem_ab_moe_int8 (MTP MoE em INT8)
 * @throws std::runtime_error: valor fora dos modos admitidos
 * @llmdoc Compartilhada por residente_pesos.hip, mk395_host.cpp e prova_leiaute_cpu.cpp para manter o contrato único.
 */
inline int interpretar_gdn_mxfp4(const std::string& v) {
    if(v=="0" || v=="nao") return 0;
    if(v=="1" || v=="sim") return 1;
    if(v=="2" || v=="sem_ab") return 2;
    if(v=="3" || v=="out") return 3;
    if(v=="4" || v=="out_miolo") return 4;
    if(v=="5" || v=="qsa_sem_ab") return 5;
    if(v=="6" || v=="qsa_sem_ab_moe_int8") return 6;
    throw std::runtime_error("gdn_mxfp4 accepts 0/nao, 1/sim, 2/sem_ab, 3/out, 4/out_miolo, 5/qsa_sem_ab or 6/qsa_sem_ab_moe_int8: "+v);
}

/**
 * Destino de um tensor de camada que tem leiaute de contrato (GDN, QSA, HC); false se não tiver.
 *
 * @param p plano
 * @param pre prefixo do banco (Lii ou mtp)
 * @param resto nome do tensor sem o prefixo da camada
 * @param x tensor
 * @param cam camada
 * @param d recebe o destino
 * @param gdn_mxfp4_modo modo MXFP4 (0..6):
 *   - 0 = `nao`: GDN, QSA e MTP em INT8;
 *   - 1 = `sim` (tudo GDN): `in_proj` cam>=1 e `out_proj` cam>=0 da GDN em MXFP4;
 *   - 2 = `sem_ab`: `in_proj` `qkv+z` cam>=1 e `out_proj` cam>=0 da GDN em MXFP4 (`b|a` em `Lii.gdn.in_proj_ab` INT8);
 *   - 3 = `out`: `in_proj` da GDN todo INT8 e `out_proj` cam>=0 em MXFP4;
 *   - 4 = `out_miolo`: `out_proj` da GDN nas camadas intermediárias (`3..CAMADA_MTP-5`) em MXFP4;
 *   - 5 = `qsa_sem_ab`: GDN `sem_ab` + QSA (`qsa.entrada` e `qsa.o_proj`, alvo e MTP) + MTP `fc_embedding`/`fc_hidden`
 *     e `mtp.moe.*` em MXFP4;
 *   - 6 = `qsa_sem_ab_moe_int8`: igual ao modo 5 para GDN, QSA e MTP `fc_*`, mantendo `mtp.moe.*` em INT8.
 * @return bool
 * @throws std::runtime_error: forma ou dtype fora do contrato
 * @llmdoc Em todos os modos MXFP4, `L00.gdn.in_proj` permanece INT8 para preservar `PesosBImutaveisE3` da NPU E3; HC,
 *   PLE, `lm_head` e `embed_tokens` permanecem em INT8/F32. Nos modos 2, 5 e 6 (`sem_ab`), `Lii.gdn.in_proj` preserva
 *   a forma `[GDN_LINHAS, H/2]` com as últimas `2*GDN_CABECAS_V` linhas zeradas e os pesos `b|a` ficam em
 *   `Lii.gdn.in_proj_ab` INT8.
 */
inline bool destino_contrato(Plano& p,const std::string& pre,const std::string& resto,const TensorCru& x,int cam,Destino& d,
                             int gdn_mxfp4_modo=0) {
    static const std::map<std::string,uint64_t> in_proj={
        {"qkv",0},
        {"z",uint64_t(dimensoes_modelo::GDN_CANAIS_CONV)},
        {"b",uint64_t(dimensoes_modelo::GDN_LINHA_PORTAS)},
        {"a",uint64_t(dimensoes_modelo::GDN_LINHA_PORTAS+dimensoes_modelo::GDN_CABECAS_V)}};
    static const std::map<std::string,uint64_t> entrada={
        {"q_proj",0},
        {"k_proj",uint64_t(dimensoes_modelo::ATENCAO_LINHAS_Q_PORTA)},
        {"v_proj",uint64_t(dimensoes_modelo::ATENCAO_DESLOCAMENTO_V)},
        {"indexer.index_qk_proj",uint64_t(dimensoes_modelo::ATENCAO_DESLOCAMENTO_INDEXADOR)}};
    static const std::map<std::string,std::string> normas_qsa={{"q_norm","q_norm"},{"k_norm","k_norm"},
        {"indexer.q_layernorm","iq_norm"},{"indexer.k_layernorm","ik_norm"}};
    static const std::regex re_in(R"(^linear_attn\.in_proj_(qkv|z|b|a)\.weight$)"),
        re_ent(R"(^self_attn\.(q_proj|k_proj|v_proj|indexer\.index_qk_proj)\.weight$)"),
        re_nq(R"(^self_attn\.(q_norm|k_norm|indexer\.q_layernorm|indexer\.k_layernorm)\.weight$)"),
        re_hc(R"(^(attn_hyper_connection|mlp_hyper_connection|hyper_connection_mixer)\.(input_mix_weight_down|block_inject_weight|input_mix_weight_up|hc_norm)\.weight$)");
    constexpr uint64_t H=uint64_t(dimensoes_modelo::OCULTO),
        GDN_CONV_CH=uint64_t(dimensoes_modelo::GDN_CANAIS_CONV),
        GDN_DV=uint64_t(dimensoes_modelo::GDN_DIM_V),
        GDN_HV=uint64_t(dimensoes_modelo::GDN_CABECAS_V),
        GDN_DC=uint64_t(dimensoes_modelo::GDN_DIM_CABECA),
        GDN_KCONV=uint64_t(dimensoes_modelo::GDN_CONV),
        ATN_Q_PORTA=uint64_t(dimensoes_modelo::ATENCAO_LINHAS_Q_PORTA),
        ATN_KV=uint64_t(dimensoes_modelo::ATENCAO_DIM_KV),
        ATN_DIM=uint64_t(dimensoes_modelo::ATENCAO_DIM),
        IDX_LIN=uint64_t(dimensoes_modelo::INDEXADOR_LINHAS),
        IDX_DIM=uint64_t(dimensoes_modelo::INDEXADOR_DIM_CABECA),
        ATN_DC=uint64_t(dimensoes_modelo::ATENCAO_DIM_CABECA);
    std::smatch g;
    if(std::regex_match(resto,g,re_in)) {
        const std::string parte=g[1];
        const uint64_t l0=in_proj.at(parte);
        const uint64_t n=parte=="qkv" ? GDN_CONV_CH : parte=="z" ? GDN_DV : GDN_HV;
        exigir_forma(x,"BF16",{n,H});
        if(cam>=1 && cam<int(CAMADA_MTP)) {
            if(gdn_mxfp4_modo==1) {
                d=destino_mxfp4_densa(p,pre+".gdn.in_proj",GDN_LINHAS,H,l0,cam);
            } else if(gdn_mxfp4_modo==2 || gdn_mxfp4_modo==5 || gdn_mxfp4_modo==6) {
                if(parte=="b" || parte=="a") {
                    d=destino_int8(p,pre+".gdn.in_proj_ab",2*GDN_HV,H,parte=="b" ? 0 : GDN_HV,cam);
                } else {
                    d=destino_mxfp4_densa(p,pre+".gdn.in_proj",GDN_LINHAS,H,l0,cam);
                }
            } else {
                d=destino_int8(p,pre+".gdn.in_proj",GDN_LINHAS,H,l0,cam);
            }
        } else {
            d=destino_int8(p,pre+".gdn.in_proj",GDN_LINHAS,H,l0,cam);
        }
        return true;
    }
    if(resto=="linear_attn.out_proj.weight") {
        exigir_forma(x,"BF16",{H,GDN_DV});
        const bool out_mx=(((gdn_mxfp4_modo>=1 && gdn_mxfp4_modo<=3) || gdn_mxfp4_modo==5 || gdn_mxfp4_modo==6) && cam>=0 && cam<int(CAMADA_MTP)) ||
                          (gdn_mxfp4_modo==4 && cam>=3 && cam<int(CAMADA_MTP)-4);
        d=out_mx ? destino_mxfp4_densa(p,pre+".gdn.out_proj",H,GDN_DV,0,cam)
                 : destino_int8(p,pre+".gdn.out_proj",H,GDN_DV,0,cam);
        return true;
    }
    if(resto=="linear_attn.conv1d.weight") { exigir_forma(x,"BF16",{GDN_CONV_CH,1,GDN_KCONV}); d=destino_f32(p,pre+".gdn.conv_w",x,cam); return true; }
    if(resto=="linear_attn.A_log") { exigir_forma(x,"BF16",{GDN_HV}); d=destino_f32(p,pre+".gdn.a_log",x,cam); return true; }
    if(resto=="linear_attn.dt_bias") { exigir_forma(x,"BF16",{GDN_HV}); d=destino_f32(p,pre+".gdn.dt_bias",x,cam); return true; }
    if(resto=="linear_attn.norm.weight") { exigir_forma(x,"BF16",{GDN_DC}); d=destino_f32(p,pre+".gdn.norma",x,cam); return true; }
    if(std::regex_match(resto,g,re_ent)) {
        const std::string parte=g[1];
        const uint64_t n=parte=="q_proj" ? ATN_Q_PORTA : parte=="indexer.index_qk_proj" ? IDX_LIN : ATN_KV;
        exigir_forma(x,"BF16",{n,H});
        if((gdn_mxfp4_modo==5 || gdn_mxfp4_modo==6) && cam>=0) {
            d=destino_mxfp4_densa(p,pre+".qsa.entrada",QSA_ENTRADA_LINHAS,H,entrada.at(parte),cam);
        } else {
            d=destino_int8(p,pre+".qsa.entrada",QSA_ENTRADA_LINHAS,H,entrada.at(parte),cam);
        }
        return true;
    }
    if(resto=="self_attn.o_proj.weight") {
        exigir_forma(x,"BF16",{H,ATN_DIM});
        d=((gdn_mxfp4_modo==5 || gdn_mxfp4_modo==6) && cam>=0) ? destino_mxfp4_densa(p,pre+".qsa.o_proj",H,ATN_DIM,0,cam)
                                                               : destino_int8(p,pre+".qsa.o_proj",H,ATN_DIM,0,cam);
        return true;
    }
    if(std::regex_match(resto,g,re_nq)) {
        const std::string n=normas_qsa.at(g[1]);
        exigir_forma(x,"BF16",{n[0]=='i' ? IDX_DIM : ATN_DC});
        d=destino_f32(p,pre+".qsa."+n,x,cam);
        return true;
    }
    if(std::regex_match(resto,g,re_hc)) {
        const std::string grupo=g[1],peca=g[2];
        const std::string base=pre+(grupo=="attn_hyper_connection" ? ".hc_attn" : grupo=="mlp_hyper_connection" ? ".hc_mlp" : ".hc_final");
        const uint64_t baixo=grupo=="hyper_connection_mixer" ? HC_BAIXO : HC_BAIXO+HC_RAMOS, R=HC_RAMOS*HC_H;
        if(peca=="input_mix_weight_down") { exigir_forma(x,"BF16",{HC_BAIXO,R}); d=destino_int8(p,base+".hc_down",baixo,R,0,cam); }
        else if(peca=="block_inject_weight") {
            if(baixo==HC_BAIXO) throw std::runtime_error("inject num HC without inject: "+x.nome);
            exigir_forma(x,"BF16",{HC_RAMOS,R}); d=destino_int8(p,base+".hc_down",baixo,R,HC_BAIXO,cam);
        } else if(peca=="input_mix_weight_up") {
            exigir_forma(x,"BF16",{R,HC_BAIXO}); d=destino_int8(p,base+".hc_up",R,HC_BAIXO,0,cam); d.permutar_hc=true;
        } else { exigir_forma(x,"BF16",{R}); d=destino_f32(p,base+".norma_hc",x,cam); }
        return true;
    }
    return false;
}

/**
 * Informa se os experts MoE da camada MTP devem ser quantizados em MXFP4 ladrilhado.
 *
 * @param gdn_mxfp4_modo modo MXFP4 (0..6)
 * @return bool verdadeiro no modo 5 ou quando MK395_MTP_MOE_MXFP4 é "1"/"sim" nos modos 0..4; falso no modo 6 ou
 *   quando vazia/"0"/"nao"
 * @throws std::runtime_error quando MK395_MTP_MOE_MXFP4 traz valor inválido ou é ativado junto com gdn_mxfp4_modo == 6
 * @llmdoc No modo 6 (`qsa_sem_ab_moe_int8`), `mtp.moe.*` é obrigatoriamente INT8: qualquer opt-in `1|sim` herdado do
 *   ambiente é recusado de forma explícita (fail-loud).
 */
inline bool mtp_moe_mxfp4_ativo(int gdn_mxfp4_modo) {
    if(gdn_mxfp4_modo==5) return true;
    const char* env=std::getenv("MK395_MTP_MOE_MXFP4");
    if(!env || env[0]=='\0' || std::strcmp(env,"0")==0 || std::strcmp(env,"nao")==0) return false;
    if(std::strcmp(env,"1")==0 || std::strcmp(env,"sim")==0) {
        if(gdn_mxfp4_modo==6)
            throw std::runtime_error("gdn_mxfp4=6 (qsa_sem_ab_moe_int8) keeps mtp.moe.* in INT8 and rejects MK395_MTP_MOE_MXFP4=1|sim");
        return true;
    }
    throw std::runtime_error(std::string("invalid MK395_MTP_MOE_MXFP4 (accepts 0|1|nao|sim): ")+env);
}

/**
 * Monta o plano a partir dos cabeçalhos e do config.
 *
 * @param pasta_cabecalhos diretório com os 131 shards (ou só os cabeçalhos deles, com os mesmos nomes)
 * @param config text_config
 * @param contexto tokens de contexto por requisição (capacidade do KV)
 * @param lote requisições simultâneas
 * @param m tokens por requisição por passo (M do MTP; até 64 no prefill em blocos)
 * @param gdn_mxfp4_modo modo MXFP4 (0=nao, 1=sim, 2=sem_ab, 3=out, 4=out_miolo, 5=qsa_sem_ab, 6=qsa_sem_ab_moe_int8)
 * @return Plano
 * @throws std::runtime_error: número de shards diferente de 131, modo inválido, tensor fora das classes conhecidas,
 *   forma inesperada ou banco fundido sem todas as partes
 * @llmdoc Experts do target: U8 obrigatório, formas [640,1280]/[640,80] (gate, up) e [2560,320]/[2560,20] (down). O
 *   estado do decode segue a conta do F6 (KV, GDN e conv da forma do gfx942) até a frente do estado ReplaySSM/QSA
 *   paginada: os buffers de estado do emissor são alocados pelo host a partir do manifesto do MKG1, não daqui.
 *   Ao fim, confere que cada banco fundido recebeu todas as linhas (soma dos bytes dos destinos = tamanho).
 */
inline Plano montar_plano(const std::filesystem::path& pasta_cabecalhos,const json::Valor& config,uint32_t contexto,
                          uint32_t lote,uint32_t m,int gdn_mxfp4_modo=0) {
    if(gdn_mxfp4_modo<0 || gdn_mxfp4_modo>6)
        throw std::runtime_error("gdn_mxfp4_modo outside 0..6: "+std::to_string(gdn_mxfp4_modo));
    std::vector<std::filesystem::path> shards;
    for(const auto& e:std::filesystem::directory_iterator(pasta_cabecalhos))
        if(e.path().extension()==".safetensors") shards.push_back(e.path());
    std::sort(shards.begin(),shards.end());
    if(shards.size()!=SHARDS_CHECKPOINT) throw std::runtime_error("expected "+std::to_string(SHARDS_CHECKPOINT)+" shards in "+pasta_cabecalhos.string()+", found "+std::to_string(shards.size()));
    std::vector<TensorCru> todos;
    for(const auto& s:shards) { auto v=ler_cabecalho(s); todos.insert(todos.end(),v.begin(),v.end()); }
    std::sort(todos.begin(),todos.end(),[](const TensorCru& a,const TensorCru& b){ return a.nome<b.nome; });
    Plano p;
    p.gdn_mxfp4_modo=gdn_mxfp4_modo;
    p.gdn_mxfp4=(gdn_mxfp4_modo!=0);
    p.mtp_moe_mxfp4=mtp_moe_mxfp4_ativo(gdn_mxfp4_modo);
    const std::regex re_camada(R"(^model\.language_model\.layers\.(\d+)\.(.*)$)"), re_mtp(R"(^mtp\.(layers\.\d+\.)?(.*)$)"),
        re_expert(R"(^mlp\.(experts\.(\d+)|shared_expert)\.(gate|up|down)_proj\.(weight_scale|weight)$)");
    auto sem_weight=[](const std::string& s){ return s.size()>7 && s.compare(s.size()-7,7,".weight")==0 ? s.substr(0,s.size()-7) : s; };
    for(const auto& x:todos) {
        if(x.nome.rfind("model.visual",0)==0) { ++p.fora_tensores; continue; }
        if(x.nome.find("ngram_embedding.shard_")!=std::string::npos) { p.fora_bytes+=x.bytes; ++p.fora_tensores; continue; }
        int cam=-1;std::string resto=x.nome,pre="global";
        std::smatch g;
        if(std::regex_match(x.nome,g,re_camada)) { cam=std::stoi(g[1]);resto=g[2];char b[8];std::snprintf(b,sizeof b,"L%02d",cam);pre=b; }
        else if(std::regex_match(x.nome,g,re_mtp)) { cam=int(CAMADA_MTP);resto=g[2];pre="mtp"; }
        else if(x.nome.rfind("model.language_model.",0)==0) resto=x.nome.substr(21);
        else if(x.nome!="lm_head.weight") throw std::runtime_error("tensor outside the plan: "+x.nome);
        Destino d;
        std::smatch e;
        if(destino_contrato(p,pre,resto,x,cam,d,gdn_mxfp4_modo)) {
        } else if(std::regex_match(resto,e,re_expert)) {
            const uint32_t ex=e[2].matched ? uint32_t(std::stoul(e[2])) : EXPERT_COMPARTILHADO;
            const std::string mat=e[3];const bool escala=e[4]=="weight_scale";
            if(ex>EXPERT_COMPARTILHADO) throw std::runtime_error("expert outside 0.."+std::to_string(EXPERT_COMPARTILHADO-1)+": "+x.nome);
            if(x.dtype=="U8") {  // target: MXFP4 cru do Quark -> ladrilho da F3
                constexpr uint64_t MOE_I=uint64_t(dimensoes_modelo::MOE_INTERMEDIARIO);
                const uint64_t linhas=mat=="down" ? HC_H : MOE_I,k=mat=="down" ? MOE_I : HC_H;
                const std::vector<uint64_t> esperada={linhas,escala ? k/32 : k/2};
                if(x.forma!=esperada || cam==int(CAMADA_MTP)) throw std::runtime_error("MXFP4 expert with unexpected shape: "+x.nome);
                const uint64_t bloco=linhas*(escala ? k/32 : k/2);
                d.t=escala ? Transformacao::MXFP4_ESCALA : Transformacao::MXFP4_PESO;
                d.banco=p.banco("peso",pre+".moe."+mat[0]+(escala ? "s" : "w"),escala ? "E8M0" : "U8_MXFP4",EXPERTS_BLOCOS*bloco,
                                "["+std::to_string(EXPERTS_BLOCOS)+", "+std::to_string(bloco)+"]",cam);
                d.desl=uint64_t(ex)*bloco;d.lanes=mat=="down" ? L_DOWN : L_GATE_UP;
            } else if(x.dtype=="BF16" && !escala && x.forma.size()==2) {  // MTP: BF16 -> MXFP4 ladrilhado (modo 5) ou INT8 por canal
                const uint64_t n=x.forma[0],k=x.forma[1];
                if(p.mtp_moe_mxfp4 && cam==int(CAMADA_MTP)) {
                    const uint64_t bloco_w=n*(k/2), bloco_s=n*(k/32);
                    d.t=Transformacao::MXFP4_EXPERT_BF16;
                    d.banco=p.banco("peso",pre+".moe."+mat+".peso","U8_MXFP4",EXPERTS_BLOCOS*bloco_w,
                                    "["+std::to_string(EXPERTS_BLOCOS)+", "+std::to_string(bloco_w)+"]",cam);
                    d.banco_escala=p.banco("peso",pre+".moe."+mat+".escala","E8M0",EXPERTS_BLOCOS*bloco_s,
                                           "["+std::to_string(EXPERTS_BLOCOS)+", "+std::to_string(bloco_s)+"]",cam);
                    d.desl=uint64_t(ex)*bloco_w;d.desl_escala=uint64_t(ex)*bloco_s;
                    d.lanes=mat=="down" ? L_DOWN : L_GATE_UP;
                } else {
                    d.t=Transformacao::INT8_CANAL;
                    d.banco=p.banco("peso",pre+".moe."+mat+".peso","I8",EXPERTS_BLOCOS*n*k,"["+std::to_string(EXPERTS_BLOCOS)+", "+std::to_string(n)+", "+std::to_string(k)+"]",cam);
                    d.banco_escala=p.banco("peso",pre+".moe."+mat+".escala","F32_ESCALA",EXPERTS_BLOCOS*n*4,"["+std::to_string(EXPERTS_BLOCOS)+", "+std::to_string(n)+"]",cam);
                    d.desl=uint64_t(ex)*n*k;d.desl_escala=uint64_t(ex)*n*4;
                }
            } else throw std::runtime_error("expert with unexpected dtype: "+x.nome+" "+x.dtype);
        } else if(resto=="mlp.gate.weight") {
            exigir_forma(x,"BF16",{uint64_t(dimensoes_modelo::EXPERTS),HC_H});
            d.banco=p.banco("peso",pre+".moe.router","BF16",x.bytes,forma_texto({uint64_t(dimensoes_modelo::EXPERTS),HC_H}),cam);
        } else if(resto=="mlp.shared_expert_gate.weight") {
            exigir_forma(x,"BF16",{1,HC_H});
            d.banco=p.banco("peso",pre+".moe.shared_gate","BF16",x.bytes,forma_texto({HC_H}),cam);
        } else if(x.dtype=="BF16" && x.forma.size()==2) {  // _eh_int8: todo BF16 2D fora do router/shared_gate (fc MTP MXFP4 nos modos 5/6)
            const std::string nome_sem=sem_weight(resto);
            if((gdn_mxfp4_modo==5 || gdn_mxfp4_modo==6) && cam==int(CAMADA_MTP) && (nome_sem=="fc_embedding" || nome_sem=="fc_hidden")) {
                d=destino_mxfp4_densa(p,pre+"."+nome_sem,x.forma[0],x.forma[1],0,cam);
            } else {
                d=destino_int8(p,pre+"."+nome_sem,x.forma[0],x.forma[1],0,cam);
            }
        } else if(x.dtype=="BF16" || x.dtype=="I64") {
            d.banco=p.banco("peso",pre+"."+sem_weight(resto),x.dtype,x.bytes,forma_texto(x.forma),cam);
        } else throw std::runtime_error("tensor outside the plan classes: "+x.nome+" "+x.dtype);
        p.tensores.push_back({x,d});
    }
    // Cobertura dos bancos fundidos: a soma dos bytes gravados por destino tem de fechar o banco (antes do 256 B).
    std::map<uint32_t,uint64_t> cobertos;
    for(const auto& [x,d]:p.tensores) {
        if(d.t==Transformacao::INT8_CANAL) { cobertos[d.banco]+=x.forma[0]*x.forma[1]; cobertos[d.banco_escala]+=x.forma[0]*4; }
        else if(d.t==Transformacao::MXFP4_DENSA_BF16) {
            const uint64_t n_pad=(x.forma[0]+15u)/16u*16u;
            cobertos[d.banco]+=n_pad*(x.forma[1]/2);
            cobertos[d.banco_escala]+=n_pad*(x.forma[1]/32);
        }
        else if(d.t==Transformacao::MXFP4_EXPERT_BF16) {
            cobertos[d.banco]+=x.forma[0]*(x.forma[1]/2);
            cobertos[d.banco_escala]+=x.forma[0]*(x.forma[1]/32);
        }
        else if(d.t==Transformacao::BF16_F32) cobertos[d.banco]+=x.bytes*2;
        else cobertos[d.banco]+=x.bytes;
    }
    for(const auto& [b,n]:cobertos) {
        uint64_t esperado_coberto=n;
        if(gdn_mxfp4_modo==2 || gdn_mxfp4_modo==5 || gdn_mxfp4_modo==6) {
            const auto& bk=p.bancos[b];
            const uint64_t linhas_ab=2*uint64_t(dimensoes_modelo::GDN_CABECAS_V);
            if(bk.dtype=="U8_MXFP4_DENSA" && bk.nome.size()>17 &&
               bk.nome.compare(bk.nome.size()-17,17,".gdn.in_proj.peso")==0) {
                const std::string ab=bk.nome.substr(0,bk.nome.size()-17)+".gdn.in_proj_ab.peso";
                (void)p.exigir(ab);
                esperado_coberto+=linhas_ab*(HC_H/2);
            } else if(bk.dtype=="E8M0_DENSA" && bk.nome.size()>19 &&
                      bk.nome.compare(bk.nome.size()-19,19,".gdn.in_proj.escala")==0) {
                const std::string ab=bk.nome.substr(0,bk.nome.size()-19)+".gdn.in_proj_ab.escala";
                (void)p.exigir(ab);
                esperado_coberto+=linhas_ab*(HC_H/32);
            }
        }
        if((esperado_coberto+255)/256*256!=p.bancos[b].bytes)
            throw std::runtime_error("incomplete fused bank: "+p.bancos[b].nome+" "+std::to_string(esperado_coberto)+" of "+std::to_string(p.bancos[b].bytes)+" B");
    }
    // Frequências do RoPE (QSA_PREPARAR a5, F32 [rotary/2]).
    {
        const auto freq=frequencias_rope(uint32_t(double(config["head_dim"].inteiro())*config["partial_rotary_factor"].numero),
                                         config["rope_parameters"]["rope_theta"].numero);
        p.calculados.push_back({p.banco("peso","global.rope_freq","F32",freq.size()*4,forma_texto({freq.size()}),-1),freq});
    }
    // Estado do decode (forma do F6; ver @llmdoc).
    const auto& tipos=config["layer_types"].lista;
    const uint64_t T=contexto,B=lote,BM=uint64_t(lote)*m,kvh=uint64_t(config["num_key_value_heads"].inteiro()),
        hd=uint64_t(config["head_dim"].inteiro()),cr=uint64_t(config["indexer_compress_ratio"].inteiro()),
        ihd=uint64_t(config["indexer_head_dim"].inteiro()),hv=uint64_t(config["linear_num_value_heads"].inteiro()),
        dk=uint64_t(config["linear_key_head_dim"].inteiro()),dv=uint64_t(config["linear_value_head_dim"].inteiro()),
        canais=2*uint64_t(config["linear_num_key_heads"].inteiro())*dk+hv*dv,h=uint64_t(config["hidden_size"].inteiro()),
        hc=uint64_t(config["hc_count"].inteiro());
    if(!T || T%cr || T%16) throw std::runtime_error("context must be a multiple of 16 and of the indexer compression");
    auto f=[](std::initializer_list<uint64_t> l){ return forma_texto(std::vector<uint64_t>(l)); };
    std::vector<int> cheias;
    for(size_t i=0;i<tipos.size();++i) if(tipos[i].str()=="full_attention") cheias.push_back(int(i));
    cheias.push_back(int(CAMADA_MTP));
    for(int i:cheias) {
        char b[8];std::snprintf(b,sizeof b,"L%02d",i);const std::string pre=i==int(CAMADA_MTP) ? "mtp" : b;
        for(const char* kv:{"k","v"}) p.banco("estado",pre+".qsa.cache_"+kv,"BF16",B*T*kvh*hd*2,f({B,T,kvh,hd}),i);
        p.banco("estado",pre+".qsa.indexador","BF16",B*(T/cr)*ihd*2,f({B,T/cr,ihd}),i);
        p.banco("estado",pre+".qsa.paginas","I32",B*(T/16)*4,f({B,T/16}),i);
    }
    for(size_t i=0;i<tipos.size();++i) if(tipos[i].str()=="linear_attention") {
        char b[8];std::snprintf(b,sizeof b,"L%02d",int(i));
        p.banco("estado",std::string(b)+".gdn.estado","F32",B*hv*dk*dv*4,f({B,hv,dk,dv}),int(i));
        p.banco("estado",std::string(b)+".gdn.conv","BF16",B*canais*12*2,f({B,canais,12}),int(i));
    }
    for(const auto& v:config["ple_layer_ids"].lista) {
        char b[8];std::snprintf(b,sizeof b,"L%02d",int(v.inteiro()));
        p.banco("estado",std::string(b)+".ple.conv","BF16",B*(HC_RAMOS*HC_H)*12*2,f({B,HC_RAMOS*HC_H,12}),int(v.inteiro()));
    }
    for(const char* k:{"a","b"}) p.banco("estado",std::string("global.hc.residual_")+k,"F32",BM*hc*h*4,f({BM,hc,h}),-1);
    p.banco("estado","global.ativacoes","F32",BM*65536*4,f({BM,65536}),-1);
    p.banco("estado","global.p4.chaves","I64",BM*FAIXAS_P4*8,f({BM,FAIXAS_P4}),-1);
    p.banco("estado","global.tokens","I64",BM*8,f({BM}),-1);
    return p;
}

/**
 * INT8 por canal de uma matriz BF16 (regra de modelo/quantizacao_mx.py::quantizar_int8_por_canal).
 *
 * @param bf16 elementos BF16 [n, k]
 * @param n linhas (canais de saída)
 * @param k colunas
 * @param q recebe I8 [n, k]
 * @param escala recebe F32 [n]
 * @return void
 * @throws std::runtime_error: valor não finito
 * @llmdoc escala = amax(|linha|) / 127 em F32 (linha zero: 1,0); q = nearbyint(v / escala) no arredondamento padrão
 *   (meio para o par, como torch.round), limitado a [-127, 127]. Linhas repartidas entre as threads do host.
 */
inline void quantizar_int8_canal(const uint16_t* bf16,uint64_t n,uint64_t k,int8_t* q,float* escala) {
    const uint32_t nt=std::max(1u,std::min(16u,std::thread::hardware_concurrency()));
    std::atomic<bool> nao_finito{false};
    auto faixa=[&](uint64_t a,uint64_t z) {
        for(uint64_t r=a;r<z;++r) {
            const uint16_t* l=bf16+r*k;
            float amax=0;
            for(uint64_t j=0;j<k;++j) {
                const uint32_t b=uint32_t(l[j])<<16;float v;std::memcpy(&v,&b,4);
                if(!std::isfinite(v)) nao_finito=true;
                amax=std::max(amax,std::fabs(v));
            }
            const float s=amax>0 ? amax/127.0f : 1.0f;
            escala[r]=s;
            for(uint64_t j=0;j<k;++j) {
                const uint32_t b=uint32_t(l[j])<<16;float v;std::memcpy(&v,&b,4);
                q[r*k+j]=int8_t(std::min(127.0f,std::max(-127.0f,std::nearbyint(v/s))));
            }
        }
    };
    std::vector<std::thread> ts;
    const uint64_t passo=(n+nt-1)/nt;
    for(uint32_t t=0;t<nt;++t) { const uint64_t a=t*passo,z=std::min(n,a+passo); if(a<z) ts.emplace_back(faixa,a,z); }
    for(auto& t:ts) t.join();
    if(nao_finito) throw std::runtime_error("non-finite BF16 weight cannot be quantized to INT8");
}

/**
 * Quantiza uma matriz BF16 em MXFP4 denso por bloco de 32 elementos ao longo de K (OCP MXFP4: E2M1 + escala E8M0).
 *
 * @param bf16 elementos BF16 [linhas, k]
 * @param linhas linhas da matriz
 * @param k colunas (múltiplo positivo de 32)
 * @param saida_peso recebe U8 [linhas, k/2] com dois códigos E2M1 por byte (par no nibble baixo, ímpar no alto)
 * @param saida_escala recebe U8 [linhas, k/32] com a escala E8M0 de cada bloco de 32
 * @return void
 * @throws std::runtime_error: k não múltiplo positivo de 32 ou valor BF16 não finito
 * @llmdoc Para cada bloco de 32 elementos: se max_abs == 0, grava escala 0 e 16 bytes zero; caso contrário escolhe o
 *   menor expoente E8M0 tal que max_abs / 2^(e8m0-127) <= 6,0 (limitado a [0, E8M0_MAXIMO_KERNEL]) e arredonda cada
 *   elemento dividido pela escala para o código E2M1 mais próximo com empate para o código par (ties-to-even),
 *   canonicalizando -0,0 (0x8) para +0,0 (0x0) sempre que mag == 0.
 */
inline void quantizar_bf16_mxfp4_bloco32(const uint16_t* bf16,uint64_t linhas,uint64_t k,
                                         std::vector<uint8_t>& saida_peso,std::vector<uint8_t>& saida_escala) {
    if(!k || k%32!=0)
        throw std::runtime_error("quantizar_bf16_mxfp4_bloco32 requires k to be a positive multiple of 32: k="+std::to_string(k));
    const uint64_t blocos_k=k/32;
    const uint64_t bytes_linha=k/2;
    saida_peso.resize(size_t(linhas*bytes_linha));
    saida_escala.resize(size_t(linhas*blocos_k));
    if(!linhas) return;
    const uint32_t nt=linhas<64 ? 1u : std::max(1u,std::min(16u,std::thread::hardware_concurrency()));
    std::atomic<bool> nao_finito{false};
    auto faixa=[&](uint64_t a,uint64_t z) {
        float x[32];
        uint8_t c[32];
        for(uint64_t r=a;r<z;++r) {
            const uint16_t* linha_bf16=bf16+r*k;
            uint8_t* linha_peso=saida_peso.data()+r*bytes_linha;
            uint8_t* linha_escala=saida_escala.data()+r*blocos_k;
            for(uint64_t g=0;g<blocos_k;++g) {
                const uint16_t* bloco=linha_bf16+g*32;
                float max_abs=0.0f;
                for(uint32_t i=0;i<32;++i) {
                    const uint32_t bits=uint32_t(bloco[i])<<16;
                    float v;
                    std::memcpy(&v,&bits,4);
                    if(!std::isfinite(v)) nao_finito=true;
                    x[i]=v;
                    const float av=std::fabs(v);
                    if(av>max_abs) max_abs=av;
                }
                uint8_t* dst_peso=linha_peso+g*16;
                if(max_abs==0.0f) {
                    linha_escala[g]=0;
                    std::memset(dst_peso,0,16);
                    continue;
                }
                uint32_t bits_max=0;
                std::memcpy(&bits_max,&max_abs,4);
                const int exp_max=int((bits_max>>23)&0xFFu)-127;
                const int exp_s=(max_abs>6.0f*std::ldexp(1.0f,exp_max-2)) ? (exp_max-1) : (exp_max-2);
                const uint8_t e8m0=uint8_t(std::clamp(exp_s+127,0,int(E8M0_MAXIMO_KERNEL)));
                linha_escala[g]=e8m0;
                const float inv_esc=std::ldexp(1.0f,127-int(e8m0));
                for(uint32_t i=0;i<32;++i) {
                    const float v=x[i]*inv_esc;
                    const uint8_t sinal=(v<0.0f) ? 8u : 0u;
                    const float av=std::fabs(v);
                    uint8_t mag=7u;
                    if(av<=0.25f) mag=0u;
                    else if(av<0.75f) mag=1u;
                    else if(av<=1.25f) mag=2u;
                    else if(av<1.75f) mag=3u;
                    else if(av<=2.5f) mag=4u;
                    else if(av<3.5f) mag=5u;
                    else if(av<=5.0f) mag=6u;
                    c[i]=(mag==0u) ? 0u : uint8_t(sinal|mag);
                }
                for(uint32_t b=0;b<16;++b) {
                    dst_peso[b]=uint8_t((c[2*b]&0xFu)|((c[2*b+1]&0xFu)<<4));
                }
            }
        }
    };
    if(nt==1u) {
        faixa(0,linhas);
    } else {
        std::vector<std::thread> ts;
        const uint64_t passo=(linhas+nt-1)/nt;
        for(uint32_t t=0;t<nt;++t) {
            const uint64_t a=t*passo,z=std::min(linhas,a+passo);
            if(a<z) ts.emplace_back(faixa,a,z);
        }
        for(auto& t:ts) t.join();
    }
    if(nao_finito) throw std::runtime_error("non-finite BF16 weight cannot be quantized to MXFP4");
}

/**
 * Canonicaliza os dois nibbles E2M1 empacotados em um byte, mapeando `-0,0` (`0x8`) para `+0,0` (`0x0`).
 *
 * @param b byte com dois códigos E2M1 (par no nibble baixo, ímpar no alto)
 * @return uint8_t byte canonicalizado sem nibbles `0x8`
 * @llmdoc Elimina a bifurcação de entropia entre `+0,0` e `-0,0` preservando valor numérico idêntico.
 */
inline uint8_t canonicalizar_par_e2m1(uint8_t b) noexcept {
    uint8_t lo = uint8_t(b & 0x0Fu);
    uint8_t hi = uint8_t((b >> 4) & 0x0Fu);
    if (lo == 0x08u) lo = 0x00u;
    if (hi == 0x08u) hi = 0x00u;
    return uint8_t(lo | (hi << 4));
}

/**
 * Reordena um bloco MXFP4 (peso ou escala de uma matriz de um expert) do leiaute natural para o ladrilho da F3-MoE.
 *
 * @param natural bytes naturais (peso [linhas][K/2] ou escala [linhas][K/32])
 * @param linhas linhas da matriz
 * @param k entrada (elementos)
 * @param lanes L lanes por linha
 * @param escala true = bloco de escalas (1 B por grupo), false = pesos (16 B por grupo)
 * @param ladrilho recebe o bloco reordenado (mesmo tamanho)
 * @return void
 * @llmdoc Especificação de moe_w4a16_device.h (Geometria::desl_peso/desl_escala): G = K/32, T = G/L, W = 32/L; o
 *   grupo (linha, g) vai para q·T·512 + t·512 + lane·16 (peso) ou q·T·32 + t·32 + lane (escala), com q = linha/W,
 *   t = g/L e lane = (linha%W)·L + g%L. Nos pesos (`!escala`), canonicaliza `-0,0 -> +0,0` em cada nibble E2M1.
 */
inline void ladrilhar_bloco(const uint8_t* natural,uint64_t linhas,uint64_t k,uint32_t lanes,bool escala,uint8_t* ladrilho) {
    const uint64_t G=k/32,T=G/lanes,W=32/lanes,u=escala ? 1 : 16;
    for(uint64_t l=0;l<linhas;++l) for(uint64_t g=0;g<G;++g) {
        const uint64_t q=l/W,t=g/lanes,lane=(l%W)*lanes+g%lanes;
        uint8_t* dst=ladrilho+(q*T*32+t*32+lane)*u;
        const uint8_t* src=natural+(l*G+g)*u;
        if(escala) {
            dst[0]=src[0];
        } else {
            for(uint32_t b=0;b<16u;++b) dst[b]=canonicalizar_par_e2m1(src[b]);
        }
    }
}

/**
 * Reordena pesos e escalas MXFP4 densos do leiaute natural [N][K/2] / [N][K/32] para ladrilhos coalescidos N16×K32.
 *
 * @param peso_nat bytes naturais de peso [linhas, k/2] (16 B por grupo K32)
 * @param escala_nat bytes naturais de escala E8M0 [linhas, k/32] (1 B por grupo K32)
 * @param linhas número de linhas de saída N (múltiplo de 16)
 * @param k largura de entrada K (múltiplo de 32)
 * @param peso_lad recebe os pesos em [N/16][K/32][16][16 B] (mesmo total de bytes)
 * @param escala_lad recebe as escalas em [N/16][K/32][16 B] (mesmo total de bytes)
 * @return void
 * @throws std::runtime_error se linhas não for múltiplo de 16 ou k não for múltiplo de 32
 * @llmdoc Garante coalescing de 100% (256 B contíguos de peso e 16 B contíguos de escala por bloco N16×K32) tanto no
 *   decode WMMA (densa_w4a16_wmma_lote_m16 / splitk4) quanto no prefill M8B (gemm_denso_blocos<..., true>), eliminando
 *   a amplificação de linhas de cache do acesso strided [N][K/32].
 */
inline void ladrilhar_densa_mxfp4_n16(const uint8_t* peso_nat,const uint8_t* escala_nat,uint64_t linhas,uint64_t k,
                                      std::vector<uint8_t>& peso_lad,std::vector<uint8_t>& escala_lad) {
    if(linhas==0 || (linhas%16)!=0 || k==0 || (k%32)!=0)
        throw std::runtime_error("ladrilhar_densa_mxfp4_n16 requires linhas to be a multiple of 16 and k a multiple of 32");
    const uint64_t grupos=k/32;
    const uint64_t tiles=linhas/16;
    peso_lad.resize(size_t(linhas*(k/2)));
    escala_lad.resize(size_t(linhas*grupos));
    for(uint64_t tile=0;tile<tiles;++tile) {
        const uint64_t l0=tile*16;
        for(uint64_t g=0;g<grupos;++g) {
            const uint64_t base_e=(tile*grupos+g)*16;
            uint8_t* dst_p=peso_lad.data()+base_e*16;
            uint8_t* dst_e=escala_lad.data()+base_e;
            for(uint64_t r=0;r<16;++r) {
                const uint64_t lin=l0+r;
                std::memcpy(dst_p+r*16,peso_nat+(lin*grupos+g)*16,16);
                dst_e[r]=escala_nat[lin*grupos+g];
            }
        }
    }
}

/** Buffers de trabalho reaproveitados entre tensores (crescem até o maior). */
struct AreaTransformacao {
    std::vector<uint8_t> saida, permutada, escala_u8, escala_permutada_u8;
    std::vector<float> escala, escala_permutada;
};

/**
 * Transforma o cru de um tensor nos bytes do destino e os entrega ao callback.
 *
 * @param x tensor
 * @param d destino
 * @param cru bytes crus do tensor (x.bytes)
 * @param area buffers de trabalho
 * @param subir callback(banco, deslocamento, ponteiro, bytes)
 * @return void
 * @throws std::runtime_error: escala E8M0 NaN ou > 240, peso não finito
 * @llmdoc O up do HC é quantizado na ordem do checkpoint (por linha, então a permutação não muda os bytes de cada
 *   linha) e depois permutado: linha r·2560 + d → d·4 + r, escala junto.
 */
template<class Subir>
void transformar_tensor(const TensorCru& x,const Destino& d,const uint8_t* cru,AreaTransformacao& area,Subir&& subir) {
    switch(d.t) {
        case Transformacao::BRUTO: subir(d.banco,d.desl,cru,x.bytes); return;
        case Transformacao::BF16_F32: {
            const uint64_t n=x.bytes/2;
            area.escala.resize(size_t(n));
            for(uint64_t i=0;i<n;++i) { uint16_t h;std::memcpy(&h,cru+2*i,2);const uint32_t b=uint32_t(h)<<16;std::memcpy(&area.escala[i],&b,4); }
            subir(d.banco,d.desl,area.escala.data(),n*4);
            return;
        }
        case Transformacao::INT8_CANAL: {
            const uint64_t n=x.forma[0],k=x.forma[1];
            area.saida.resize(size_t(n*k));area.escala.resize(size_t(n));
            quantizar_int8_canal(reinterpret_cast<const uint16_t*>(cru),n,k,reinterpret_cast<int8_t*>(area.saida.data()),area.escala.data());
            if(d.permutar_hc) {
                if(n!=HC_RAMOS*HC_H) throw std::runtime_error("HC permutation outside [HC_LARGURA, k]: "+x.nome);
                area.permutada.resize(size_t(n*k));area.escala_permutada.resize(size_t(n));
                for(uint64_t r=0;r<HC_RAMOS;++r) for(uint64_t dd=0;dd<HC_H;++dd) {
                    std::memcpy(area.permutada.data()+(dd*HC_RAMOS+r)*k,area.saida.data()+(r*HC_H+dd)*k,size_t(k));
                    area.escala_permutada[dd*HC_RAMOS+r]=area.escala[r*HC_H+dd];
                }
                subir(d.banco,d.desl,area.permutada.data(),n*k);subir(d.banco_escala,d.desl_escala,area.escala_permutada.data(),n*4);
            } else {
                subir(d.banco,d.desl,area.saida.data(),n*k);subir(d.banco_escala,d.desl_escala,area.escala.data(),n*4);
            }
            return;
        }
        case Transformacao::MXFP4_PESO: case Transformacao::MXFP4_ESCALA: {
            const bool es=d.t==Transformacao::MXFP4_ESCALA;
            const uint64_t linhas=x.forma[0],k=es ? x.forma[1]*32 : x.forma[1]*2;
            if(es) for(uint64_t i=0;i<x.bytes;++i) if(cru[i]==0xFF || cru[i]>E8M0_MAXIMO_KERNEL)
                throw std::runtime_error("E8M0 scale "+std::to_string(cru[i])+" (NaN or above 240) in "+x.nome);
            area.saida.resize(size_t(x.bytes));
            ladrilhar_bloco(cru,linhas,k,d.lanes,es,area.saida.data());
            subir(d.banco,d.desl,area.saida.data(),x.bytes);
            return;
        }
        case Transformacao::MXFP4_DENSA_BF16: {
            const uint64_t n=x.forma[0],k=x.forma[1];
            const uint64_t n_pad=(n+15u)/16u*16u;
            const uint64_t desl_bloco_p=16u*(k/2u),desl_bloco_e=16u*(k/32u);
            if((d.desl%desl_bloco_p)!=0 || (d.desl_escala%desl_bloco_e)!=0)
                throw std::runtime_error("dense MXFP4 offset not on a 16-row boundary: "+x.nome);
            const uint16_t* fonte_bf16=reinterpret_cast<const uint16_t*>(cru);
            std::vector<uint16_t> buf_tmp;
            if(d.permutar_hc) {
                if(n!=HC_RAMOS*HC_H) throw std::runtime_error("MXFP4 HC permutation outside [HC_LARGURA, k]: "+x.nome);
                buf_tmp.resize(size_t(n*k));
                for(uint64_t r=0;r<HC_RAMOS;++r) for(uint64_t dd=0;dd<HC_H;++dd)
                    std::memcpy(buf_tmp.data()+(dd*HC_RAMOS+r)*k,fonte_bf16+(r*HC_H+dd)*k,size_t(k*2));
                fonte_bf16=buf_tmp.data();
            } else if(n_pad!=n) {
                buf_tmp.assign(size_t(n_pad*k),0u);
                std::memcpy(buf_tmp.data(),fonte_bf16,size_t(n*k*2));
                fonte_bf16=buf_tmp.data();
            }
            quantizar_bf16_mxfp4_bloco32(fonte_bf16,n_pad,k,area.saida,area.escala_u8);
            ladrilhar_densa_mxfp4_n16(area.saida.data(),area.escala_u8.data(),n_pad,k,area.permutada,area.escala_permutada_u8);
            subir(d.banco,d.desl,area.permutada.data(),area.permutada.size());
            subir(d.banco_escala,d.desl_escala,area.escala_permutada_u8.data(),area.escala_permutada_u8.size());
            return;
        }
        case Transformacao::MXFP4_EXPERT_BF16: {
            const uint64_t n=x.forma[0],k=x.forma[1];
            quantizar_bf16_mxfp4_bloco32(reinterpret_cast<const uint16_t*>(cru),n,k,area.saida,area.escala_u8);
            area.permutada.resize(area.saida.size());
            area.escala_permutada_u8.resize(area.escala_u8.size());
            ladrilhar_bloco(area.saida.data(),n,k,d.lanes,false,area.permutada.data());
            ladrilhar_bloco(area.escala_u8.data(),n,k,d.lanes,true,area.escala_permutada_u8.data());
            subir(d.banco,d.desl,area.permutada.data(),area.permutada.size());
            subir(d.banco_escala,d.desl_escala,area.escala_permutada_u8.data(),area.escala_permutada_u8.size());
            return;
        }
    }
    throw std::runtime_error("unknown transformation: "+x.nome);
}

/**
 * Banco de um buffer de peso do emissor (runtime/emissor_w8a16_395.py), pelo nome.
 *
 * @param nome nome do buffer no emissor (prefixo da camada + sufixo)
 * @return std::string nome do banco no plano
 * @llmdoc Os nomes do plano seguem o do emissor (`Lii.gdn.in_proj.peso`, `Lii.qsa.entrada.escala`, `Lii.moe.gw`…).
 *   As exceções vêm da cadeia QSA + HC, que tem um prefixo só (`Lii.qsa`) para buffers de dois HC: `hc_down`,
 *   `hc_up` e `norma_hc` são do HC de atenção da camada e `norma_hc_seguinte` é a norma do HC do MLP (o combine +
 *   norma fundido). O `freq` (RoPE) é `global.rope_freq`, calculado do config (`frequencias_rope`).
 */
inline std::string banco_do_binding(const std::string& nome) {
    static const std::regex re(R"(^(L\d\d|mtp)\.qsa\.(hc_down\.peso|hc_down\.escala|hc_up\.peso|hc_up\.escala|norma_hc|norma_hc_seguinte|freq)$)");
    std::smatch g;
    if(!std::regex_match(nome,g,re)) return nome;
    const std::string pre=g[1],s=g[2];
    if(s=="freq") return "global.rope_freq";
    if(s=="norma_hc_seguinte") return pre+".hc_mlp.norma_hc";
    return pre+".hc_attn."+s;
}

}  // namespace megakernel::host_win
