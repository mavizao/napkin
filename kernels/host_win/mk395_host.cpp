// Host dos motores nativos do NAPKIN no gfx1151 (Radeon 8060S, Ryzen AI MAX+ 395), compilado como a biblioteca do motor
// trocável (mk395_motor_hip.hip). O modelo é escolhido na compilação: o Mistral 5 Nano tem o bloco próprio logo abaixo
// (MK395_MODELO_MISTRAL5_NANO); o resto do arquivo é dos dois Qwen.
// Responsabilidades (Qwen):
//   1. sessão HIP nativa: o sessao_runtime.cpp do native/gfx1151 entra inteiro nesta unidade (gestão de faixas,
//      mk_alocar/mk_escrever e eventos de lote; toda a computação roda nos executores dedicados hipGraph_t
//      compilados na biblioteca);
//   2. plano dos bancos de peso pelos cabeçalhos dos shards e pelo config.json (leiaute_pesos.h) e adoção dos bancos que o
//      residente já carregou, registrados na sessão como faixas externas;
//   3. serve em lote de 1 a 4 vagas (servir_lote_justaposto.h, protocolo LOTE-MUX v1) sobre os executores nativos
//      ExecutorPrefillGrandeHIP, ExecutorDraftPrefillBlocoHIP, ExecutorVerifyLoteHIP, ExecutorDraftLoteHIP,
//      ExecutorRedraftAvulsoHIP e ExecutorPublicarLoteHIP, com o ExecutorHIP fornecendo endereços, zeragem por cópia,
//      Engram e dispersão das entradas;
//   4. ponto de entrada mk395_motor_executar, com linhas MEMORIA_TROCA (memoria_processo.h) nas fronteiras de liberação e
//      destruição da sessão pelo caminho verificado.
// Opções (argv do InterfaceMotor, chave=valor, cada uma no máximo uma vez):
//   pesos=<pasta>                     config.json, cabeçalhos dos shards e tabela Engram
//   serve_lote=<1..4>                 vagas da troca
//   contexto=<tokens por vaga>        32768, 65536, 131072, 262144, 524288 ou 1048576
//   quente_linhas=<S>                 máximo de linhas do nível quente do Engram; com menos memória livre, usa o que cabe
//   prefill_pedaco_M8B=<P>            maior linha `bloco`, múltiplo de 2048 de 4096 a 32768; dimensiona a arena
//   draft_selecao=<ids.i32le>         seleção da cabeça podada dos drafts (a cauda de 4224 linhas vem do prompt)
//   gdn_mxfp4=<0|3|6>                densas em MXFP4 do modo --fast, igual ao do residente
//   kv_cache=bf16|fp8                 formato dos caches K e V da QSA
//   lote_kv_paginas=<256..262143>     páginas do pool compartilhado de KV (sem a opção: pela memória livre)
//   yarn_fator=<1..16>                extensão YaRN do contexto
//   lote_adaptativo_streak=<0..10>    passos cheios seguidos antes do verify T = 8 com uma vaga
//   dflash2_pesos=<pasta>             checkpoint do proponente DFlash2 (uma vaga)
//   imagem_linhas_max=<linhas>        tokens de imagem por requisição; vem com torre_visao=<shard da torre de visão>
//   prefill_NPU_diretorio=<pasta>     artefatos E3 (só no Windows); vem com prefill_NPU=entrada e prefill_NPU_camadas=0
//   modo=serve, prefill_grande=2048, prefill_M8B=sim, lote_prefixo_reaproveitado=vaga e mxfp4_delta_e8m0=sim têm valor
//   único: o servidor e o residente leem o argv, e qualquer outro valor é recusado aqui.
// Saída: o protocolo sai no stdout original; toda linha de registro vai ao stderr da troca.
// @package megakernel.host_win
// @llmdoc Host C++ com HIP. O residente é o único chamador e sempre entrega os bancos de peso: o motor não carrega pesos.
//   O nível quente do Engram é dimensionado por último, com a memória livre menos 2 GiB (engram_sincrono.h,
//   dimensionar_nivel_quente): abaixo do mínimo de um passo, a abertura falha. O protocolo é separado antes da leitura
//   das opções, então toda recusa sai no stderr.
#if defined(MK395_MODELO_MISTRAL5_NANO)
// Motor nativo gfx1151 do Mistral 5 Nano (`NemoChonk-Nano-95B-A7B-Preview`): 44 blocos físicos + MTP depth=3.
// Compila só os kernels do Mistral 5 Nano, com o mesmo símbolo ABI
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
    bool prefixo_por_vaga=false;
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
 * @llmdoc `pesos=` vem em toda troca, porque o servidor lê a pasta dali; o motor recebe os pesos do residente e não a usa.
 */
OpcoesMistral5 ler_opcoes_mistral5(int argc,char** argv) {
    OpcoesMistral5 o;
    bool viu_pesos=false,viu_modo=false,viu_ctx=false,viu_vagas=false,viu_kv=false,viu_prefixo=false;
    for(int i=1;i<argc;++i) {
        const std::string arg=argv[i];
        const size_t eq=arg.find('=');
        if(eq==std::string::npos) {
            throw std::runtime_error("mistral5: invalid argument without '=': "+arg);
        }
        const std::string k=arg.substr(0,eq),v=arg.substr(eq+1);
        if(k=="pesos") {
            if(viu_pesos || v.empty()) throw std::runtime_error("mistral5: pesos= repeated or empty");
            viu_pesos=true;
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
        } else if(k=="lote_prefixo_reaproveitado") {
            if(viu_prefixo) throw std::runtime_error("mistral5: lote_prefixo_reaproveitado= repeated");
            if(v!="vaga") throw std::runtime_error("mistral5: lote_prefixo_reaproveitado accepts only 'vaga': "+v);
            o.prefixo_por_vaga=true;
            viu_prefixo=true;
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
    vaga.mtp_kv_posicao=0u;
    vaga.ultimo_oculto_pronto=false;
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
    uint32_t off_emb=0u;  ///< índice inicial em `vaga.buf_visao_emb`
    uint64_t hash=0ull;   ///< hash de 64 bits da imagem (CRC-32 nos 32 bits baixos)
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

/** Lado do host de um prefixo `[0, posicao)` cujo estado recorrente está num banco de `PrefixosSalvosMistral5HIP`. */
struct PrefixoGuardadoM5 {
    uint32_t posicao=0u;  ///< `0` = banco vazio
    uint64_t fnv=0ull;
    std::vector<int32_t> historico_tokens;
    std::vector<ImagemGuardadaM5> imagens;
};

/**
 * Snapshots GPU + host dos prefixos salvos por vaga (`lote_prefixo_reaproveitado=vaga`) do Mistral 5 Nano.
 *
 * @llmdoc Dois bancos: `FINO`, a `RECUO` tokens do fim do prompt, e `GROSSO`, no último múltiplo de 2.048 antes dele. A volta da
 *   conversa continua do `FINO`; um pedido que só divide o começo do prompt continua do `GROSSO`. Cada banco guarda os
 *   `30,19 MiB` de estado recorrente mutável (`gdp_s` 24 MiB, `gdp_conv` 6,19 MiB e `oculto_ultimo` 6 KiB para o MTP), mais os
 *   ids e as assinaturas de imagens no host. As 9 camadas de KV DSA (`8` tronco + `1` MTP) permanecem in-place nos buffers da
 *   própria vaga (`[0..G-1]` no tronco e `[0..G-2]` no MTP) sem cópia adicional, pois `dsa_preparar_fp8_m16` grava
 *   estritamente por posição individual.
 */
struct PrefixosSalvosMistral5HIP {
    static constexpr uint32_t GROSSO=0u, FINO=1u, BANCOS=GuardaPrefixoBloco::BANCOS;
    static constexpr uint32_t RECUO=16u;  ///< tokens do fim do prompt fora do `FINO` (igual a `prefixo_kv.CAUDA_MINIMA`)
    float* gdp_s=nullptr;             ///< [BANCOS, 32, 24, 64, 128] FP32
    float* gdp_conv=nullptr;          ///< [BANCOS, 32, 16896, 3] FP32
    uint16_t* oculto_ultimo=nullptr;  ///< [BANCOS, 3072] BF16 estado oculto do token `G - 1`
    std::array<PrefixoGuardadoM5,BANCOS> guardados;

    PrefixosSalvosMistral5HIP() = default;
    PrefixosSalvosMistral5HIP(const PrefixosSalvosMistral5HIP&) = delete;
    PrefixosSalvosMistral5HIP& operator=(const PrefixosSalvosMistral5HIP&) = delete;
    ~PrefixosSalvosMistral5HIP() { liberar(); }

    /** Aloca na GPU os `30,19 MiB` de estado recorrente de cada banco. @throws std::runtime_error erro HIP */
    void inicializar() {
        liberar();
        const size_t bs=size_t(BANCOS)*EstadoVagaMistral5HIP::FLOATS_S_TOTAL*sizeof(float);
        const size_t bc=size_t(BANCOS)*EstadoVagaMistral5HIP::FLOATS_CONV_TOTAL*sizeof(float);
        const size_t bo=size_t(BANCOS)*dimensoes_mistral5::OCULTO*sizeof(uint16_t);
        if(hipMalloc(reinterpret_cast<void**>(&gdp_s),bs)!=hipSuccess ||
           hipMalloc(reinterpret_cast<void**>(&gdp_conv),bc)!=hipSuccess ||
           hipMalloc(reinterpret_cast<void**>(&oculto_ultimo),bo)!=hipSuccess) {
            liberar();
            throw std::runtime_error("mistral5: failed to allocate per-slot prefix snapshot buffers");
        }
    }

    /**
     * Esquece os prefixos que passam de `posicao` (sem liberar os buffers GPU pré-alocados): o KV deles vai ser regravado.
     *
     * @param posicao maior prefixo que continua valendo (`0` esquece todos)
     * @return void
     */
    void invalidar_acima(uint32_t posicao) noexcept {
        for(auto& g:guardados) if(g.posicao>posicao) g=PrefixoGuardadoM5{};
    }

    /**
     * Banco do prefixo pedido por `entrar`.
     *
     * @param posicao tokens do prefixo
     * @return uint32_t banco, ou `BANCOS` se nenhum guarda um prefixo desse tamanho
     */
    uint32_t banco_de(uint32_t posicao) const noexcept {
        uint32_t b=0u;
        while(b<BANCOS && guardados[b].posicao!=posicao) ++b;
        return b;
    }

    /** Libera os buffers GPU do snapshot sem lançar. */
    void liberar() noexcept {
        if(oculto_ultimo) { (void)hipFree(oculto_ultimo); oculto_ultimo=nullptr; }
        if(gdp_conv) { (void)hipFree(gdp_conv); gdp_conv=nullptr; }
        if(gdp_s) { (void)hipFree(gdp_s); gdp_s=nullptr; }
        invalidar_acima(0u);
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
 * @param base base reaproveitada na admissão
 * @param guarda guarda final `G`, múltiplo de 2048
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
 * @param base base reaproveitada na admissão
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
 * Registra no host o prefixo `[0, pos)` cujo estado recorrente já está no banco `banco`.
 *
 * @param vaga vaga cujo prefill passou por `pos`
 * @param prefixos prefixos da vaga
 * @param banco banco em que o bloco gravou o estado
 * @param pos tokens do prefixo (`> 0`)
 * @param imagens lista de imagens registradas na sessão
 * @return void
 */
void registrar_prefixo_vaga_mistral5(const EstadoVagaMistral5HIP& vaga,PrefixosSalvosMistral5HIP& prefixos,uint32_t banco,
                                     uint32_t pos,const std::vector<ImagemVagaM5>& imagens) {
    PrefixoGuardadoM5& g=prefixos.guardados[banco];
    g.imagens.clear();
    for(const auto& im:imagens) {
        if(im.inicio<pos) g.imagens.push_back({im.inicio,im.h_m,im.w_m,im.hash});
    }
    g.historico_tokens.assign(vaga.historico_tokens.begin(),vaga.historico_tokens.begin()+ptrdiff_t(pos));
    g.posicao=pos;
    g.fnv=fnv1a64_prefixo_m5(g.historico_tokens.data(),pos,imagens,g.imagens);
}

/**
 * Restaura a vaga para o prefixo `[0, G)` do banco pedido via D2D (`30,19 MiB`) preservando KV DSA `[0..G-1]`
 * e KV MTP `[0..G-2]`, repondo `buf_oculto_ultimo`, `historico_tokens` e contadores adaptativos.
 *
 * @param vaga vaga a restaurar
 * @param prefixos snapshots guardados anteriormente na mesma vaga
 * @param banco banco com o prefixo a restaurar
 * @return void
 * @throws std::runtime_error vaga contaminada, banco vazio ou falha HIP
 */
void restaurar_vaga_do_prefixo_mistral5(EstadoVagaMistral5HIP& vaga,const PrefixosSalvosMistral5HIP& prefixos,uint32_t banco) {
    const PrefixoGuardadoM5& guardado=prefixos.guardados[banco];
    if(vaga.contaminada) {
        throw std::runtime_error("mistral5: slot contaminated by an earlier HIP failure");
    }
    if(prefixos.gdp_s==nullptr || guardado.posicao==0u || guardado.historico_tokens.size()!=guardado.posicao) {
        throw std::runtime_error("mistral5: cannot restore from empty per-slot prefix snapshot");
    }
    const size_t bs=size_t(EstadoVagaMistral5HIP::FLOATS_S_TOTAL)*sizeof(float);
    const size_t bc=size_t(EstadoVagaMistral5HIP::FLOATS_CONV_TOTAL)*sizeof(float);
    const size_t bo=size_t(dimensoes_mistral5::OCULTO)*sizeof(uint16_t);
    if(hipMemcpyAsync(vaga.gdp_estado_s_bloco,prefixos.gdp_s+uint64_t(banco)*EstadoVagaMistral5HIP::FLOATS_S_TOTAL,bs,
                      hipMemcpyDeviceToDevice,vaga.stream_exec)!=hipSuccess ||
       hipMemcpyAsync(vaga.gdp_conv_bloco,prefixos.gdp_conv+uint64_t(banco)*EstadoVagaMistral5HIP::FLOATS_CONV_TOTAL,bc,
                      hipMemcpyDeviceToDevice,vaga.stream_exec)!=hipSuccess ||
       hipMemcpyAsync(vaga.buf_oculto_ultimo,prefixos.oculto_ultimo+uint64_t(banco)*dimensoes_mistral5::OCULTO,bo,
                      hipMemcpyDeviceToDevice,vaga.stream_exec)!=hipSuccess ||
       hipStreamSynchronize(vaga.stream_exec)!=hipSuccess) {
        vaga.contaminada=true;
        throw std::runtime_error("mistral5: D2D restore of per-slot prefix snapshot failed");
    }
    const uint32_t g=guardado.posicao;
    vaga.posicao_atual=g;
    vaga.mtp_kv_posicao=g-1u;
    vaga.ultimo_oculto_pronto=true;
    vaga.escolha_mtp={};
    vaga.historico_tokens=guardado.historico_tokens;
    vaga.lookup_falhas_seguidas=0u;
    vaga.lookup_pular_restantes=0u;
    vaga.amostragem={};
}

/** Estado de sessão de protocolo LOTE-MUX v1 associado a cada vaga `EstadoVagaMistral5HIP`. */
struct SessaoVagaMistral5 {
    EstadoVagaMistral5HIP vaga;
    PrefixosSalvosMistral5HIP prefixos;
    uint32_t total_prompt=0u;
    uint32_t recebidos=0u;
    uint32_t base_reaproveitada=0u;
    uint32_t guarda_alvo=0u;   ///< último múltiplo de 2.048 até `guarda_fina`, no banco `GROSSO`
    uint32_t guarda_fina=0u;   ///< `RECUO` tokens antes do fim do prompt, no banco `FINO` (`0` = prompt curto demais)
    uint32_t banco_reaproveitado=0u;  ///< banco da base, válido com `base_reaproveitada > 0`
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
 * @param residentes bancos de peso entregues pelo residente (um só, com `TabelaPesosMistral5ABI`)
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

        if(residentes.quantidade_bancos!=1u || residentes.bancos==nullptr) {
            throw std::runtime_error("mistral5: the engine takes one weight bank from the resident, got "+
                                     std::to_string(residentes.quantidade_bancos));
        }
        if(residentes.bancos[0].bytes!=uint64_t(sizeof(TabelaPesosMistral5ABI)) ||
           residentes.bancos[0].endereco==0ull) {
            throw std::runtime_error("mistral5: BancoResidente[0] incompatible with TabelaPesosMistral5ABI");
        }
        const PesosMistral5GPU pesos=
            importar_abi_mistral5(*reinterpret_cast<const TabelaPesosMistral5ABI*>(residentes.bancos[0].endereco));
        if(o.gdn_mxfp4_explicito) {
            const ModoCargaMistral5 esperado=(o.gdn_mxfp4!=0u) ? ModoCargaMistral5::FastMXFP4 : ModoCargaMistral5::NormalINT8;
            if(pesos.modo!=esperado) {
                throw std::runtime_error("mistral5: argv gdn_mxfp4 differs from the mode loaded in the resident");
            }
        }
        if(o.delta_e8m0_explicito && pesos.delta_e8m0!=o.delta_e8m0) {
            throw std::runtime_error("mistral5: argv mxfp4_delta_e8m0 differs from the resident");
        }

        ExecutorMistral5HIP executor(pesos);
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
            if(o.prefixo_por_vaga) s.prefixos.inicializar();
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
                         o.contexto,o.kv_cache.c_str(),int(pesos.delta_e8m0),o.vagas);
        } else {
            std::fprintf(stderr,"serve MTP pronto k=3 modelo=mistral-5-nano contexto=%u kv_cache=%s delta_e8m0=%d lote=%u\n",
                         o.contexto,o.kv_cache.c_str(),int(pesos.delta_e8m0),o.vagas);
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
                        if(!analisar_u64_estrito(s_base,base_reap) || base_reap==0ull) {
                            erro_am="reaproveitar requires a position greater than zero";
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
                    const uint32_t banco=s.prefixos.banco_de(uint32_t(base_reap));
                    if(banco==PrefixosSalvosMistral5HIP::BANCOS) {
                        responder_recusado_seq(uint32_t(slot),
                                               "reaproveitar="+std::to_string(base_reap)+" outside the saved prefix ("+
                                               std::to_string(s.prefixos.guardados[PrefixosSalvosMistral5HIP::GROSSO].posicao)+", "+
                                               std::to_string(s.prefixos.guardados[PrefixosSalvosMistral5HIP::FINO].posicao)+")");
                        continue;
                    }
                    if(fnv_reap!=s.prefixos.guardados[banco].fnv) {
                        responder_recusado_seq(uint32_t(slot),"prefix ids fnv differs from the saved prefix");
                        continue;
                    }
                    restaurar_vaga_do_prefixo_mistral5(s.vaga,s.prefixos,banco);
                    s.banco_reaproveitado=banco;
                    s.prefixos.invalidar_acima(uint32_t(base_reap));
                } else {
                    s.prefixos.invalidar_acima(0u);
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
                s.guarda_fina=(o.prefixo_por_vaga && total>=2ull*PrefixosSalvosMistral5HIP::RECUO)
                    ? uint32_t(total)-PrefixosSalvosMistral5HIP::RECUO : 0u;
                s.guarda_alvo=(s.guarda_fina/2048u)*2048u;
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
                    s.imagens.push_back({uint32_t(ini),uint32_t(gh),uint32_t(gw),0u,hash_u64});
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
                s.imagens.push_back({uint32_t(ini),uint32_t(gh),uint32_t(gw),off_emb,hash_u64});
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
                    if(!antes_gpu) s.prefixos.invalidar_acima(0u);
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
                        if(antes_base!=s.prefixos.guardados[s.banco_reaproveitado].imagens) {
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
                    const bool usar_wmma=(rem>=16u);
                    const uint32_t chunk=uint32_t(std::min<size_t>(usar_wmma ? ArenaPrefillMistral5HIP::M_MAX : 16u,rem));
                    const bool eh_ultimo=(s.recebidos+chunk==s.total_prompt);
                    bool tem_v=false;
                    if(map_rc>0) {
                        for(uint32_t k=0u;k<chunk;++k) if(vis_idx_total[off+k]>=0) { tem_v=true; break; }
                    }
                    std::array<uint32_t,PrefixosSalvosMistral5HIP::BANCOS> fronteiras{};
                    if(usar_wmma) {
                        const uint32_t ini=s.recebidos,fim=s.recebidos+chunk;
                        if(s.guarda_fina>ini && s.guarda_fina<=fim) fronteiras[PrefixosSalvosMistral5HIP::FINO]=s.guarda_fina;
                        const uint32_t grossa=ultima_fronteira_prefixo_m5(ini,fim,s.base_reaproveitada,s.guarda_alvo);
                        if(grossa!=s.guarda_fina) fronteiras[PrefixosSalvosMistral5HIP::GROSSO]=grossa;
                        GuardaPrefixoBloco guarda_bloco{{},s.prefixos.gdp_s,s.prefixos.gdp_conv,s.prefixos.oculto_ultimo};
                        for(uint32_t b=0u;b<PrefixosSalvosMistral5HIP::BANCOS;++b) {
                            if(fronteiras[b]==0u) continue;
                            s.prefixos.guardados[b]=PrefixoGuardadoM5{};
                            guarda_bloco.tokens[b]=fronteiras[b]-ini;
                        }
                        s.ultimo_token=executor.executar_prefill_bloco(
                            s.vaga,ids.data()+off,chunk,eh_ultimo,
                            tem_v ? (vis_idx_total.data()+off) : nullptr,guarda_bloco);
                    } else {
                        s.ultimo_token=executor.executar_passo_alvo(
                            s.vaga,ids.data()+off,chunk,
                            tem_v ? (vis_idx_total.data()+off) : nullptr);
                    }
                    s.recebidos+=chunk;
                    off+=chunk;
                    for(uint32_t b=0u;b<PrefixosSalvosMistral5HIP::BANCOS;++b) {
                        if(fronteiras[b]>0u) registrar_prefixo_vaga_mistral5(s.vaga,s.prefixos,b,fronteiras[b],s.imagens);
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
                    if(!antes_gpu) s.prefixos.invalidar_acima(0u);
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
                        if(antes_base!=s.prefixos.guardados[s.banco_reaproveitado].imagens) {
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
                s.ultimo_token=executor.executar_passo_alvo(s.vaga,&id32,1u,(map_rc>0) ? vis_idx.data() : nullptr);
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
                    saidas[i].n=executor.executar_verificar_mtp_m4(s.vaga,entradas[i].ancora,entradas[i].lim,saidas[i].ids);
                };
                // Quem já tem o passo na fila só lê o resultado. As outras dividem passos do tronco, até 4 por vez; a que sobra
                // sozinha segue com o MTP inteiro.
                std::vector<size_t> juntas;
                for(size_t i=0u;i<entradas.size();++i) {
                    if(sessoes[entradas[i].slot].vaga.plano_mtp.na_fila) sozinha(i);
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
#include "carregador_pesos.h"
#include "estado_vaga_qwen_hip.h"
#include "modo_serve.h"
#include "lote_justaposto.h"
#include "vigia_lote.h"
#include "radix_prefixo_hip.h"
#include "carimbo_parede_HOST.h"
#include "fronteira_prefill_E3.h"
#include "executor_prefill_grande_hip.h"
#include "draft_prefill_bloco_hip.h"
#include "banco_delta_e8m0_hip.h"
#include "multimodal_hip.h"
#include "fabricas_executores_hip.h"
#include "secao_pixels.h"
#if defined(_WIN32)
#include "../native/gfx1151/npu_e3_prefill/dono_HOST_prefill_e3.h"
#else
#include "dono_HOST_prefill_e3_stub.h"
#endif
#include "sessao_NPU_lote.h"
#include "cabeca_draft_hip.h"
#include "../native/gfx1151/draft_mtp/cabeca_podada.h"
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
#include <thread>
#if defined(_WIN32)
#include <io.h>
#include <psapi.h>
#pragma comment(lib, "psapi.lib")
#else
#include <unistd.h>
#endif

using namespace megakernel;
using namespace megakernel::host_win;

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

/** Opções do motor (chave=valor), já conferidas por ler_opcoes. */
struct Opcoes {
    std::string pesos;                ///< pasta do checkpoint: config.json, cabeçalhos dos shards e tabela Engram
    std::string draft_selecao;        ///< IDs I32 da seleção fixa da cabeça podada dos drafts
    uint32_t serve_lote=0;            ///< vagas da troca, 1 a 4
    uint32_t contexto=0;              ///< tokens por vaga
    uint64_t quente_linhas=0;         ///< máximo de linhas do nível quente do Engram
    uint32_t prefill_pedaco_M8B=0;    ///< maior linha `bloco` do prefill grande; dimensiona a arena
    int gdn_mxfp4=0;                  ///< modo MXFP4 das densas (0 = INT8), o mesmo do residente
    bool kv_fp8=false;                ///< caches K e V da QSA em FP8 E4M3 (falso: BF16)
    uint32_t lote_kv_paginas=0;       ///< páginas do pool compartilhado de KV (0 = pela memória livre)
    double yarn_fator=1.0;            ///< extensão YaRN (1.0 = desligada)
    int32_t lote_adaptativo_streak=0; ///< passos 3/3 seguidos antes do verify T = 8 com uma vaga
    std::string dflash2_pesos;        ///< pasta do checkpoint DFlash2 (vazia = sem o proponente)
    uint32_t imagem_linhas_max=0;     ///< tokens de imagem por requisição (0 = só texto)
    std::string torre_visao;          ///< shard da torre de visão (vazio = só texto)
    std::string prefill_NPU_diretorio;  ///< artefatos E3 da rota NPU (vazio = rota GPU)
};
/** @llmdoc Altura do bloco do prefill grande: a forma dos sub-blocos e da parte fora do M8B. */
constexpr uint32_t BLOCO_PREFILL_GRANDE=2048;
/** @llmdoc Blocos do dispatch (grade) do MoE e da cabeça no prefill grande. */
constexpr uint32_t BLOCOS_DISPATCH_PREFILL=80;
/** @llmdoc CAP do anel de registros da GDN nas formas sintetizadas. */
constexpr int32_t CAP_GDN=16;
/**
 * Lê um inteiro decimal sem sinal de uma opção, dentro de uma faixa.
 * @param chave nome da opção, para a mensagem
 * @param texto valor recebido
 * @param minimo menor valor aceito
 * @param maximo maior valor aceito
 * @return uint64_t valor
 * @throws std::runtime_error texto que não é decimal ou valor fora da faixa
 */
uint64_t ler_inteiro_opcao(const std::string& chave,const std::string& texto,uint64_t minimo,uint64_t maximo) {
    const bool decimal=!texto.empty() && texto.size()<=9 && texto.find_first_not_of("0123456789")==std::string::npos;
    const uint64_t valor=decimal ? std::stoull(texto) : 0u;
    if(!decimal || valor<minimo || valor>maximo)
        throw std::runtime_error(chave+" requires an integer from "+std::to_string(minimo)+" to "+std::to_string(maximo)+": "+texto);
    return valor;
}

/**
 * Lê e confere as opções `chave=valor` do argv do motor.
 *
 * @param argc número de argumentos
 * @param argv biblioteca em argv[0], seguida só de opções chave=valor
 * @return Opcoes validadas
 * @throws std::runtime_error: argumento sem '=', opção desconhecida, repetida ou fora do contrato, ou opção obrigatória
 *   ausente
 * @llmdoc Nenhuma opção obrigatória tem valor padrão. As de valor único existem porque o servidor e o residente leem o
 *   argv: aqui só o valor delas é conferido. As três da NPU vêm juntas.
 */
Opcoes ler_opcoes(int argc,char** argv) {
    static const std::map<std::string,std::string> valorUnico={
        {"modo","serve"},{"prefill_grande","2048"},{"prefill_M8B","sim"},{"lote_prefixo_reaproveitado","vaga"},
        {"mxfp4_delta_e8m0","sim"},{"prefill_NPU","entrada"},{"prefill_NPU_camadas","0"}};
    Opcoes o;
    std::set<std::string> vistas;
    for(int i=1;i<argc;++i) {
        const std::string a=argv[i];const auto p=a.find('=');
        if(p==std::string::npos) throw std::runtime_error("option without '=': "+a);
        const std::string k=a.substr(0,p),v=a.substr(p+1);
        if(!vistas.insert(k).second) throw std::runtime_error("repeated option: "+k);
        if(v.empty()) throw std::runtime_error("option without a value: "+k);
        if(const auto unico=valorUnico.find(k);unico!=valorUnico.end()) {
            if(v!=unico->second) throw std::runtime_error(k+" accepts only "+unico->second+": "+v);
        }
        else if(k=="pesos") o.pesos=v;
        else if(k=="draft_selecao") o.draft_selecao=v;
        else if(k=="serve_lote") o.serve_lote=uint32_t(ler_inteiro_opcao(k,v,1,4));
        else if(k=="contexto") o.contexto=uint32_t(ler_inteiro_opcao(k,v,32768,prefill_recorrencias::CONTEXTO_MAXIMO_BLOCOS));
        else if(k=="quente_linhas") o.quente_linhas=ler_inteiro_opcao(k,v,1,100000000);
        else if(k=="prefill_pedaco_M8B") o.prefill_pedaco_M8B=uint32_t(ler_inteiro_opcao(k,v,4096,32768));
        else if(k=="gdn_mxfp4") o.gdn_mxfp4=interpretar_gdn_mxfp4(v);
        else if(k=="kv_cache") {
            if(v!="bf16" && v!="fp8") throw std::runtime_error("kv_cache accepts only bf16 or fp8: "+v);
            o.kv_fp8=v=="fp8";
        }
        else if(k=="lote_kv_paginas") o.lote_kv_paginas=uint32_t(ler_inteiro_opcao(k,v,256,262143));
        else if(k=="yarn_fator") {
            o.yarn_fator=std::stod(v);
            if(!(o.yarn_fator>=1.0 && o.yarn_fator<=16.0)) throw std::runtime_error("yarn_fator must be between 1.0 and 16.0: "+v);
        }
        else if(k=="lote_adaptativo_streak") o.lote_adaptativo_streak=int32_t(ler_inteiro_opcao(k,v,0,10));
        else if(k=="dflash2_pesos") o.dflash2_pesos=v;
        else if(k=="imagem_linhas_max") o.imagem_linhas_max=uint32_t(ler_inteiro_opcao(k,v,1,262144));
        else if(k=="torre_visao") o.torre_visao=v;
        else if(k=="prefill_NPU_diretorio") o.prefill_NPU_diretorio=v;
        else throw std::runtime_error("unknown option: "+k);
    }
    for(const char* k:{"modo","pesos","serve_lote","contexto","quente_linhas","prefill_grande","prefill_M8B","prefill_pedaco_M8B",
                       "draft_selecao","gdn_mxfp4","mxfp4_delta_e8m0","lote_prefixo_reaproveitado","lote_adaptativo_streak"})
        if(!vistas.count(k)) throw std::runtime_error(std::string("missing required option: ")+k);
    if((o.contexto & (o.contexto-1))!=0) throw std::runtime_error("contexto must be a power of two: "+std::to_string(o.contexto));
    if(o.prefill_pedaco_M8B%BLOCO_PREFILL_GRANDE)
        throw std::runtime_error("prefill_pedaco_M8B must be a multiple of 2048: "+std::to_string(o.prefill_pedaco_M8B));
    if(o.lote_kv_paginas && uint64_t(o.lote_kv_paginas)*16ull<uint64_t(o.contexto))
        throw std::runtime_error("lote_kv_paginas must hold at least one full slot context ("+std::to_string(o.contexto)+
                                 " tokens = "+std::to_string(o.contexto/16u)+" pages)");
    if(o.torre_visao.empty()!=!o.imagem_linhas_max)
        throw std::runtime_error("imagem_linhas_max and torre_visao go together");
    const size_t opcoesNPU=vistas.count("prefill_NPU")+vistas.count("prefill_NPU_camadas")+vistas.count("prefill_NPU_diretorio");
    if(opcoesNPU%3) throw std::runtime_error("the NPU route requires prefill_NPU, prefill_NPU_camadas and prefill_NPU_diretorio together");
    if(opcoesNPU) {
#if defined(_WIN32)
        (void)prefill_grande::npu::conferir_artefato_entrada_E3(std::filesystem::path(o.prefill_NPU_diretorio));
#else
        throw std::runtime_error("prefill_NPU unavailable in this build without XRT/NPU; use the GPU_declarada route (--no-npu)");
#endif
    }
    return o;
}

/** Estado do host do serve: sessão, bancos de peso, descritores próprios e os donos dos recursos do prefill. */
struct Host {
    void* s=nullptr;
    std::vector<Banco> bancos;
    std::vector<void*> proprios;  // buffers auxiliares fora da sessão (hipMalloc, ex.: origem zerada D2D)
    std::shared_ptr<void> dono;  ///< sessão HIP inteira, com deleter destruir_sessao_verificada e leases reais
    prefill_grande::npu::DonoHOSTPrefillE3 donoE3;  ///< vivo no executar_motor e nos catches antes de liberar qualquer recurso
    bool reciboE3Emitido=false;  ///< concluir_E3_HOST roda no serve e no executar_motor; emite um único recibo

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
     * @llmdoc A espera do dono E3 aqui fica sem prazo: com a sessão NPU, os caminhos do serve passam antes por um
     *   fechamento com prazo (encerrar_E3_com_prazo no concluir_E3_HOST ou nos catches do executar_motor), que solta a
     *   sessão ao voltar ou sai com o código 70; sem ela, não há o que esperar. */
    ~Host() {
        (void)donoE3.encerrar_e_aguardar();
        for(void* p:proprios) (void)hipFree(p);
    }
};

/** Fronteira local declarada depois dos recursos do lote, com a espera do dono E3 limitada a PRAZO_FRONTEIRA_E3
 * (fronteira_prefill_E3.h).
 * @llmdoc O lote com a NPU (servir_mtp_lote) registra nela a exceção que desenrola o serve. */
using FronteiraLotePrefill=FronteiraLotePrefillT<prefill_grande::npu::DonoHOSTPrefillE3>;

/**
 * Publica no stderr a exceção que vai desenrolar o laço do serve, antes dos destrutores locais.
 * @param origem rótulo do laço que lançou
 * @param falha exceção capturada
 * @return void
 * @throws Nenhuma: falha da própria publicação é engolida, para não substituir a causa que vai ser relançada
 * @llmdoc Com a NPU, a FronteiraLotePrefill é destruída durante o desenrolar e espera o dono E3 (com prazo); sem ela, o
 *   desenrolar passa pelos destrutores do serve, dos laços, do coordenador e dos executores antes dos catches do
 *   executar_motor. Esta linha `FALHA-SERVE-HOST` leva a causa e o carimbo de parede antes disso. Não chama HIP.
 */
void relatar_falha_serve_HOST(const char* origem,std::exception_ptr falha) noexcept {
    try {
        std::fprintf(stderr,"FALHA-SERVE-HOST origem=%s %s erro=\"%s\"\n",origem,carimbo_parede_HOST().c_str(),
                     descrever_falha_HOST(falha).c_str());
        std::fflush(stderr);
    } catch(...) {}
}

/**
 * Fecha a rota E3 antes de qualquer relato de sucesso ou liberação do HOST.
 * @param h dono real conservado no executar_motor
 * @return void somente sem capacidades vivas e sem falha registrada
 * @throws std::exception causa original preservada ou impedimento já liberado
 * @llmdoc Com o impedimento de pé até PRAZO_FRONTEIRA_E3 (20 s, encerrar_E3_com_prazo), publica `FALHA-FRONTEIRA-E3
 *   origem=concluir_E3_HOST` e encerra o processo com o código 70. Mesmo depois de liberar uma retenção, o episódio
 *   impede FIM ok. O recibo `RESULTADO NPU SESSAO` traz o plano acumulado das requisições; uma sessão sem nenhum bloco
 *   na NPU (só prompts menores que 2048, ou nenhuma requisição) tem plano de zero comandos, aceito só com commandID 0
 *   e nada consumido.
 */
void concluir_E3_HOST(Host& h) {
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
        const auto fechado=encerrar_E3_com_prazo(h.donoE3,"concluir_E3_HOST",nullptr,&std::_Exit);
        if(!fechado) throw std::logic_error("the E3 owner's deadline exit returned in concluir_E3_HOST");
        resultado=*fechado;
    } catch(...) {
        const auto falha_fechamento=std::current_exception();
        std::fprintf(stderr,"RESULTADO HOST E3 fechamento=erro destruicao_nao_confirmada=sim\n");
        relatar_falha("fechamento",falha_fechamento);
        std::rethrow_exception(falha_fechamento);
    }
#if defined(_WIN32)
    if(resultado.ultimo_termino) {
        const auto desfecho=resultado.ultimo_termino->desfecho;
        const char* nome=desfecho==cadeia_NPU_E3::DesfechoFechamentoE3::DESTRUIDA ? "DESTRUIDA" :
            desfecho==cadeia_NPU_E3::DesfechoFechamentoE3::FALHA_LIBERACAO ? "FALHA_LIBERACAO" : "RETIDA_COM_USUARIO";
        std::fprintf(stderr,"RESULTADO HOST E3 fechamento=%s capacidades_retidas=%zu fatais=%zu diagnostico_incompleto=%u houve_impedimento=%u\n",
            nome,resultado.capacidades_retidas,resultado.fatais,unsigned(resultado.diagnostico_incompleto),
            unsigned(resultado.houve_impedimento));
        relatar_falha("fechamento_diagnostico",resultado.ultimo_termino->resultado.falha_diagnostico);
    }
#endif
    if(resultado.falha) {
        relatar_falha("fechamento",resultado.falha);
        std::rethrow_exception(resultado.falha);
    }
    if(resultado.impedimento || resultado.houve_impedimento || resultado.diagnostico_incompleto ||
       resultado.capacidades_retidas || resultado.fatais)
        throw std::runtime_error("E3 route was blocked: invalid prefill session");
#if defined(_WIN32)
    if(resultado.ultimo_termino && !h.reciboE3Emitido) {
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
        std::fprintf(stderr,"RESULTADO NPU SESSAO camada=0 operador=entrada_GDN M=2048 comandos_previstos=%llu comandos_consumidos=%llu commandID_final=%llu estado_ERT_codigo=%u fechamento=DESTRUIDA capacidades_retidas=%zu fatais=%zu diagnostico_incompleto=%u sincronizacoes_B=%llu\n",
            (unsigned long long)termino.resultado.comandos_previstos,
            (unsigned long long)termino.resultado.comandos_consumidos,(unsigned long long)termino.resultado.identidade_comando,
            unsigned(termino.resultado.estado_ERT),resultado.capacidades_retidas,resultado.fatais,
            unsigned(resultado.diagnostico_incompleto),(unsigned long long)termino.resultado.sincronizacoes_B);
        std::fflush(stderr);
        h.reciboE3Emitido=true;
    }
#endif
}

/**
 * Registra a memória livre da GPU numa fronteira de inicialização.
 *
 * @param fase nome da fronteira observada
 * @return void
 * @throws std::runtime_error se a sincronização ou a consulta HIP falhar
 * @llmdoc Fora do caminho quente. O comparador de desempenho (benchmarks/run_benchmarks.py) lê a linha.
 */
void registrar_memoria_GPU(const char* fase) {
    hip_ok(hipDeviceSynchronize(),"memory diagnostic synchronization");
    size_t livre=0,total=0;
    hip_ok(hipMemGetInfo(&livre,&total),"memory diagnostic query");
    std::printf("MEMORIA fase=%s livre_bytes=%llu total_bytes=%llu\n",fase,(unsigned long long)livre,(unsigned long long)total);
    std::fflush(stdout);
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

/** Código do mk_destruir_verificado da sessão do serve (0 = sessão liberada; −1 = recusou e a sessão ficou viva). */
int codigo_destruicao_sessao=0;
/** Mensagem da recusa do mk_destruir_verificado (vazia quando liberou). */
std::string erro_destruicao_sessao;
/** Verdadeiro somente quando o fechamento da fronteira E3 terminou sem capacidades retidas nem impedimento. */
bool g_e3_fechado_limpo=true;

/**
 * Destrói a sessão e guarda o código da destruição.
 *
 * @param sessao sessão de mk_criar
 * @return void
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
 *   entrar nas alocações da sessão, então o ~Sessao não a libera. Só existe na DLL do motor.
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
 * @return void
 * @throws std::runtime_error: residente sem um endereço para cada banco de peso do motor (o motor lê
 *   residentes.bancos[i] para cada um), banco de escala MoE que não veio em Delta-E8M0 válido, outro banco com tamanho
 *   diferente do plano do motor, e as de registrar_faixa_externa
 * @llmdoc Residente e motor saem da mesma receita. O tamanho de cada banco inclui a folga entre linhas das densas, então
 *   um residente carregado com outro leiaute tem tamanhos diferentes e é recusado aqui, antes de qualquer kernel. As
 *   escalas MoE E8M0 vêm comprimidas em Delta-E8M0, confirmado pelo cabeçalho de 16 B.
 */
void adotar_bancos_residentes(Host& h,Plano& plano,const std::vector<uint32_t>& do_plano,const InterfaceMotor& residentes) {
    const auto a0=std::chrono::steady_clock::now();
    if(!residentes.bancos || residentes.quantidade_bancos<h.bancos.size())
        throw std::runtime_error("resident delivered "+std::to_string(residentes.quantidade_bancos)+" banks and the engine uses "+
                                 std::to_string(h.bancos.size()));
    uint64_t total=0;
    for(size_t i=0;i<h.bancos.size();++i) {
        const auto& r=residentes.bancos[i];
        if(!r.endereco) throw std::runtime_error("resident bank "+h.bancos[i].nome+" without an address");
        if(h.bancos[i].dtype=="E8M0" && h.bancos[i].camada>=0 && h.bancos[i].camada<int(dimensoes_modelo::CAMADAS)) {
            if(r.bytes<sizeof(mxfp4_delta_e8m0::CabecalhoBancoDeltaE8M0))
                throw std::runtime_error("resident bank "+h.bancos[i].nome+" smaller than the Delta-E8M0 header");
            mxfp4_delta_e8m0::CabecalhoBancoDeltaE8M0 hdr{};
            HIPW(hipMemcpy(&hdr,reinterpret_cast<const void*>(r.endereco),sizeof(hdr),hipMemcpyDeviceToHost));
            const size_t bytes_comp_esp =
                mxfp4_delta_e8m0::calcular_bytes_banco_delta_e8m0(hdr.num_superblocos,hdr.bytes_fluxo_exc);
            if(hdr.magica!=mxfp4_delta_e8m0::MAGICA_DELTA_E8M0 ||
               hdr.bytes_brutos!=h.bancos[i].bytes ||
               hdr.num_superblocos!=host_win::BancoDeltaE8M0SessaoHIP::NUM_SB_MOE_ESPERADO ||
               bytes_comp_esp>r.bytes) {
                throw std::runtime_error("resident bank "+h.bancos[i].nome+
                                         " is not in valid Delta-E8M0 (the resident needs mxfp4_delta_e8m0=1)");
            }
            h.bancos[i].bytes_delta_e8m0=bytes_comp_esp;
            plano.bancos[do_plano[i]].bytes_delta_e8m0=bytes_comp_esp;
        } else if(r.bytes!=h.bancos[i].bytes) {
            throw std::runtime_error("the resident weights use another memory layout (bank "+h.bancos[i].nome+" has "+
                                     std::to_string(r.bytes)+" bytes and this engine needs "+std::to_string(h.bancos[i].bytes)+
                                     "): stop the resident and load the weights again with the same version");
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
 * Kernel host-side de dispersão das ~50 entradas pequenas do verify no stream nulo.
 *
 * @param pacote palavras u32 do pacote contíguo em memória fixada mapeada (visão GPU)
 * @param plano descritor imutável na GPU de {destino, offset_palavras, palavras}
 * @param n_destinos quantidade de entradas no plano
 * @return void
 * @llmdoc consolidado em 1 bloco de 256 threads na fila compute (0 chamadas SDMA, δ = 0).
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

/**
 * Buffers e Engram de uma forma sintetizada: endereços, zeragem por cópia, dispersão das entradas e preparação do Engram
 * sobre os bancos da sessão HIP.
 *
 * @llmdoc Não executa programa: a computação roda nos executores dedicados `hipGraph_t` da biblioteca, que usam este para
 *   tocar os bancos de uma vaga.
 */
class ExecutorHIP : public ExecutorServe {
public:
    /**
     * @param ls ligações do manifesto da forma
     * @param enderecos endereço de dispositivo de cada buffer
     * @param tabela tabela FP8 da PLE (nullptr sem Engram)
     * @param quente nível quente (nullptr sem Engram)
     * @param eos EOS do n-gram
     * @param zeros origem zerada no device (Host::copiar(nullptr, …), alocada antes do nível quente)
     * @param zeros_bytes bytes da origem (≥ o maior estado do programa)
     * @llmdoc Conserva somente referências a ligações e endereços da sessão; nenhum peso é copiado.
     */
    ExecutorHIP(const std::vector<Ligacao>& ls,const std::vector<uint64_t>& enderecos,
                const engram::TabelaPLE* tabela,engram::NivelQuente* quente,int64_t eos,
                const void* zeros,size_t zeros_bytes)
        :ls_(ls),end_(enderecos),tabela_(tabela),quente_(quente),eos_(eos),
         zeros_(zeros),zeros_bytes_(zeros_bytes) {
        for(const auto& l:ls) {
            if(l.nome=="global.engram.ids") ids_=end_[l.buffer];
            if(l.nome=="global.engram.slots") slots_=end_[l.buffer];
        }
    }
    ~ExecutorHIP() {
        if(pacoteDispersaoHost_ || planoDispersaoGpu_) (void)hipStreamSynchronize(nullptr);
        if(pacoteDispersaoHost_) (void)hipHostFree(pacoteDispersaoHost_);
        if(planoDispersaoGpu_) (void)hipFree(planoDispersaoGpu_);
    }
    /**
     * consolida as ~50 entradas pequenas do verify em 1 único lançamento compute (mk_dispersar_entradas_verify_host).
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
    /**
     * @copydoc ExecutorServe::endereco_dispositivo
     * @llmdoc O endereço vinculado ao buffer (end_); peso é recusado porque a origem de uma cópia de entrada nunca é peso.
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
     * @llmdoc O hipMemset do ROCm no Windows zera a ~0,45 GB/s no gfx1151 e o hipMemsetD32 a ~1,7 GB/s; a cópia
     *   device→device de uma origem zerada leva ~20 ms de parede para o estado inteiro do alvo (medido). Sem
     *   sincronização aqui: a ordem do stream nulo conclui as cópias antes dos executores nativos lerem o estado.
     */
    void zerar(uint32_t buffer) override {
        const auto& l=ls_.at(buffer);
        const uint64_t bytesFisicos=(l.categoria=="estado" && termina_com(l.nome,".raw_key_cache") &&
                                     l.bytes>dimensoes_modelo::QSA_ANEL_RAW_BYTES)
            ? dimensoes_modelo::QSA_ANEL_RAW_BYTES
            : l.bytes;
        const size_t bytes=size_t((bytesFisicos+255)/256*256);
        if(bytes>zeros_bytes_) throw std::runtime_error("zero: buffer "+l.nome+" larger than the zeroed source");
        HIPW(hipMemcpyAsync(reinterpret_cast<void*>(end_.at(buffer)),zeros_,bytes,hipMemcpyDeviceToDevice,nullptr));
    }
    /**
     * @copydoc ExecutorServe::preparar_engram_bloco_no_fluxo
     * @throws std::runtime_error: executor sem tabela, nível quente ou vínculos, falha da antecipação ou os de
     *   engram::preparar_passo_no_fluxo
     * @llmdoc Uma sequência contígua de uma requisição (B1, inícios {0, M}): o hash intra-bloco usa os tokens anteriores
     *   do próprio bloco e o contexto externo para os dois primeiros. Espera a antecipação em curso; a gravação fica na
     *   fila do stream nulo antes do verify, sem hipDeviceSynchronize nem espera.
     */
    void preparar_engram_bloco_no_fluxo(const std::vector<int64_t>& tokens,const std::array<int64_t,2>& contexto) override {
        if(!tabela_ || !quente_ || !ids_ || !slots_) throw std::runtime_error("Engram step without a table, hot tier or bindings");
        if(leitorEngram_) leitorEngram_->aguardar();
        const int32_t inicios[2]={0,int32_t(tokens.size())};
        engram::preparar_passo_no_fluxo(*tabela_,*quente_,tokens.data(),uint32_t(tokens.size()),inicios,1,contexto.data(),eos_,
                                        reinterpret_cast<int64_t*>(ids_),reinterpret_cast<int32_t*>(slots_),nullptr);
    }
    /** @copydoc ExecutorServe::abrir_engram_adiado @llmdoc No stream nulo, atrás do que já está na fila. */
    void abrir_engram_adiado(uint32_t tokens) override {
        if(!tabela_ || !quente_ || !ids_ || !slots_) throw std::runtime_error("Engram step without a table, hot tier or bindings");
        quente_->abrir_adiada(size_t(tokens)*engram::CABECAS,reinterpret_cast<int64_t*>(ids_),reinterpret_cast<int32_t*>(slots_),nullptr);
    }
    /** @copydoc ExecutorServe::entregar_engram_adiado @llmdoc Espera antes a leitura antecipada em curso. */
    void entregar_engram_adiado(const std::vector<int64_t>& tokens,const std::array<int64_t,2>& contexto) override {
        if(!tabela_ || !quente_) throw std::runtime_error("Engram step without a table, hot tier or bindings");
        if(leitorEngram_) leitorEngram_->aguardar();
        const int32_t inicios[2]={0,int32_t(tokens.size())};
        engram::entregar_passo_adiado(*tabela_,*quente_,tokens.data(),tokens.size(),inicios,1,contexto.data(),eos_,
                                      reinterpret_cast<int64_t*>(ids_),reinterpret_cast<int32_t*>(slots_));
    }
    /** @copydoc ExecutorServe::desistir_engram_adiado */
    void desistir_engram_adiado() noexcept override { if(quente_) quente_->desistir_adiada(); }
    /** @copydoc ExecutorServe::engram_adiado_vencido */
    bool engram_adiado_vencido() const noexcept override { return quente_ && quente_->adiada_vencida(); }
    /** @copydoc ExecutorServe::regravar_engram_adiado @llmdoc No stream nulo. */
    void regravar_engram_adiado() override {
        if(!quente_ || !ids_ || !slots_) throw std::runtime_error("Engram step without a table, hot tier or bindings");
        quente_->regravar_adiada(reinterpret_cast<int64_t*>(ids_),reinterpret_cast<int32_t*>(slots_),nullptr);
    }
    /** @copydoc ExecutorServe::engram_anulado_gpu */
    const uint32_t* engram_anulado_gpu() const noexcept override { return quente_ ? quente_->anulado_gpu() : nullptr; }
    /**
     * @copydoc ExecutorServe::antecipar_engram_bloco
     * @throws std::runtime_error: executor sem tabela ou nível quente, forma do n-grama ou falha da leitura anterior
     * @llmdoc Calcula os ids do prefixo como o preparo (inícios {0, tokens}) e entrega a leitura das linhas que ainda não
     *   estão no nível quente ao LeitorAntecipadoEngram, que volta sem esperar; o preparo seguinte espera o fim dela.
     */
    void antecipar_engram_bloco(const std::vector<int64_t>& tokens,const std::array<int64_t,2>& contexto) override {
        if(!tabela_ || !quente_) throw std::runtime_error("Engram prefetch without a table or hot tier");
        const int32_t inicios[2]={0,int32_t(tokens.size())};
        std::vector<int64_t> ids(tokens.size()*engram::CABECAS);
        engram::ids_ngram(tabela_->constantes(),tokens.data(),tokens.size(),inicios,1,contexto.data(),eos_,ids.data());
        ids.erase(std::remove_if(ids.begin(),ids.end(),[&](int64_t id){ return quente_->contem(id); }),ids.end());
        if(ids.empty()) return;
        if(!leitorEngram_) leitorEngram_=std::make_unique<LeitorAntecipadoEngram>(*tabela_);
        leitorEngram_->iniciar(std::move(ids));
    }

private:
    const std::vector<Ligacao>& ls_;
    const std::vector<uint64_t>& end_;
    const engram::TabelaPLE* tabela_;
    engram::NivelQuente* quente_;
    int64_t eos_;
    uint64_t ids_=0, slots_=0;
    const void* zeros_=nullptr;  ///< origem zerada do zerar (do Host, viva até o fim do processo)
    size_t zeros_bytes_=0;
    std::unique_ptr<LeitorAntecipadoEngram> leitorEngram_;  ///< leitura antecipada do Engram (nulo até o primeiro uso)
    uint32_t* pacoteDispersaoHost_=nullptr;                 ///< pacote contíguo fixado mapeado (HOST)
    uint32_t* pacoteDispersaoGpu_=nullptr;                  ///< visão GPU do pacote fixado
    size_t pacoteDispersaoBytes_=0;
    megakernel::lote::EntradaDispersaoVerifyGPU* planoDispersaoGpu_=nullptr; ///< descritor imutável na GPU
    std::vector<uint32_t> planoDispersaoBuffers_;
    std::vector<uint64_t> planoDispersaoTamanhos_;
    uint32_t planoDispersaoCount_=0;
    bool planoDispersaoMontado_=false;
};

/**
 * Grava na memória do HOST o número do lote que terminou.
 *
 * @param marca palavra em memória HOST coerente
 * @param lote número do lote
 * @return void
 * @llmdoc É o último lançamento do lote. A gravação com `release` deixa visível ao HOST, antes da marca, tudo o que os
 *   lançamentos anteriores gravaram.
 */
static __global__ void __launch_bounds__(32) marcar_fim_lote_hip(uint32_t* marca,uint32_t lote) {
    if(threadIdx.x==0u) __atomic_store_n(marca,lote,__ATOMIC_RELEASE);
}

/**
 * Lote HIP do decode MTP: memória HOST fixada do passo e a fronteira mk_lote_iniciar/mk_lote_concluir no stream nulo.
 *
 * @llmdoc As escritas e leituras do passo saem da AreaFixadaDecodeMTP, alocada por hipHostMalloc, então são assíncronas
 *   de fato. O stream é o nulo, em que todos os executores dedicados lançam. O laço pode fechar o lote antes (fechar:
 *   mk_lote_fechar e envio sem espera) e concluí-lo só na linha `mtp` seguinte (DRAFTS-ANTECIPADOS).
 *   VIGIA-DO-FIM: acordar da cerca do runtime custa mais de cem microssegundos, com a GPU parada até o HOST lançar os drafts.
 *   Num lote ainda aberto a GPU grava uma marca no fim, e o HOST dorme até perto do fim previsto (PrevisaoEspera) e vigia
 *   a marca só no trecho final.
 */
class LoteDecodeMTPHIP final : public LoteDecodeMTP {
public:
    /**
     * Reserva a memória HOST fixada do passo.
     *
     * @param h sessão
     * @throws std::runtime_error: hipHostMalloc ou temporizador recusado
     * @llmdoc Não aloca memória de dispositivo (~200 KiB HOST fixados, fora do orçamento do Engram). Mede aqui o atraso do
     *   despertar desta máquina com alguns sonos de 1 ms; depois, cada sono do decode o mede de novo.
     */
    explicit LoteDecodeMTPHIP(Host& h):h_(h) {
        for(size_t i=0;i<JanelaMedidas::TAMANHO;++i)
            previsao_.anotar_atraso(soneca_.dormir_ate(Soneca::Relogio::now()+std::chrono::milliseconds(1)));
        void* bloco=nullptr;
        HIPW(hipHostMalloc(&bloco,sizeof(AreaFixadaDecodeMTP),hipHostMallocDefault));
        area_=new(bloco) AreaFixadaDecodeMTP();
        void* marca=nullptr;
        const auto estado=hipHostMalloc(&marca,sizeof(uint32_t),hipHostMallocCoherent);
        if(estado!=hipSuccess) { (void)hipHostFree(area_);HIPW(estado); }
        marca_=new(marca) uint32_t(0u);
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
                (void)hipHostFree(marca_);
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
        aberto_=true;fechado_=false;trabalho_=0;
        inicio_=Soneca::Relogio::now();
    }
    /** @copydoc LoteDecodeMTP::definir_trabalho */
    void definir_trabalho(uint64_t assinatura) noexcept override { trabalho_=assinatura; }
    /** @copydoc LoteDecodeMTP::marcar_fim */
    void marcar_fim() override {
        lancar_marca();
        marcaNaFila_=true;
    }
    /** @copydoc LoteDecodeMTP::esquecer_marca @llmdoc A marca seguinte tem outro número: a esquecida não se confunde com ela. */
    void esquecer_marca() noexcept override { marcaNaFila_=false; }
    /**
     * @copydoc LoteDecodeMTP::concluir
     * @llmdoc Um lote fechado espera o evento dele (mk_lote_concluir). Um lote aberto com previsão vigia a marca
     *   (vigiar_fim); sem previsão, ou com a marca fora do trecho previsto, espera a cerca do stream nulo. Só o lote aberto
     *   anota a duração, que alimenta a previsão seguinte. O lote cujo trabalho já estava na fila (marcar_fim) tem previsão
     *   própria, porque a duração dele conta da abertura, depois de a GPU já ter começado.
     */
    void concluir() override {
        if(!aberto_) throw std::runtime_error("MTP decode batch completion without an open batch");
        aberto_=false;
        const bool marcado=!fechado_ && std::exchange(marcaNaFila_,false);
        if(marcado) trabalho_=TRABALHO_ADIANTADO;
        const auto trecho=fechado_ ? std::nullopt : previsao_.prever(trabalho_);
        bool visto=false;
        try {
            if(trecho && !marcado) lancar_marca();
            visto=trecho && vigiar_fim(*trecho);
        }
        catch(...) {
            (void)mk_lote_concluir(h_.s,0);  // o lote fecha também em erro; vale a primeira falha
            throw;
        }
        if(visto) {
            mk(mk_lote_encerrar(h_.s,0),h_.s,"mk_lote_encerrar(decode MTP)");
            return;
        }
        mk(mk_lote_concluir(h_.s,0),h_.s,"mk_lote_concluir(decode MTP)");
        if(!fechado_) previsao_.anotar_duracao(trabalho_,decorrido_us());
    }
    /**
     * @copydoc LoteDecodeMTP::fechar
     * @llmdoc mk_lote_fechar no stream nulo (fim e leituras da auditoria enfileiradas) e envio sem espera do stream
     *   nulo (prefill_denso::enviar_fluxo_sem_espera, o hipStreamQuery que tira o lote do runtime): a GPU começa os
     *   lançamentos enquanto o HOST segue.
     */
    void fechar() override {
        if(!aberto_) throw std::runtime_error("MTP decode batch close without an open batch");
        mk(mk_lote_fechar(h_.s,0),h_.s,"mk_lote_fechar(decode MTP)");
        fechado_=true;
        megakernel::prefill_denso::enviar_fluxo_sem_espera(nullptr);
    }
    /** @copydoc LoteDecodeMTP::aberto */
    bool aberto() const override { return aberto_; }
    /** @copydoc LoteDecodeMTP::area */
    AreaFixadaDecodeMTP& area() override { return *area_; }

private:
    /** @return double microssegundos desde a abertura do lote */
    double decorrido_us() const { return std::chrono::duration<double,std::micro>(Soneca::Relogio::now()-inicio_).count(); }
    /**
     * Enfileira uma marca nova no stream nulo e o envia à GPU.
     * @return void
     * @throws std::runtime_error lançamento recusado
     */
    void lancar_marca() {
        hipLaunchKernelGGL(marcar_fim_lote_hip,dim3(1),dim3(32),0,nullptr,marca_,++lote_);
        HIPW(hipGetLastError());
#if defined(_WIN32)
        megakernel::prefill_denso::enviar_fluxo_sem_espera(nullptr);  // no Linux o lançamento já toca a fila da placa
#endif
    }
    /**
     * Dorme até o começo do trecho previsto e vigia a última marca até o fim dele.
     * @param trecho trecho previsto, contado da abertura do lote
     * @return bool true se a marca apareceu; false se o lote passou do trecho, e o chamador espera a cerca
     * @throws std::runtime_error sono recusado
     * @llmdoc Se a marca já está lá ao acordar, a duração verdadeira é desconhecida: anota o começo do trecho, e a previsão
     *   seguinte acorda mais cedo.
     */
    bool vigiar_fim(const PrevisaoEspera::Trecho& trecho) {
        const auto visto=[&] { return __atomic_load_n(marca_,__ATOMIC_ACQUIRE)==lote_; };
        if(decorrido_us()<trecho.inicio_us) {
            const auto inicio=std::chrono::duration<double,std::micro>(trecho.inicio_us);
            previsao_.anotar_atraso(soneca_.dormir_ate(inicio_+std::chrono::duration_cast<Soneca::Relogio::duration>(inicio)));
            if(visto()) {
                previsao_.anotar_duracao(trabalho_,trecho.inicio_us);
                return true;
            }
        }
        while(!visto()) {
            if(decorrido_us()>trecho.fim_us) return false;
            __builtin_ia32_pause();
        }
        previsao_.anotar_duracao(trabalho_,decorrido_us());
        return true;
    }

    Host& h_;
    AreaFixadaDecodeMTP* area_=nullptr;  ///< memória HOST fixada (hipHostMalloc), viva até o destrutor
    std::vector<void*> areasAuxiliares_;  ///< áreas privadas das vagas
    bool aberto_=false,fechado_=false;
    uint32_t* marca_=nullptr;             ///< memória HOST coerente: número do último lote que a GPU terminou
    uint32_t lote_=0;                     ///< número da última marca lançada
    bool marcaNaFila_=false;              ///< marcar_fim lançou a marca do próximo lote
    static constexpr uint64_t TRABALHO_ADIANTADO=~uint64_t(0);  ///< assinatura do lote que espera a marca de marcar_fim
    uint64_t trabalho_=0;                 ///< assinatura do lote aberto (definir_trabalho)
    Soneca::Relogio::time_point inicio_;  ///< abertura do lote
    Soneca soneca_;
    PrevisaoEspera previsao_;
};

/**
 * Endereços de uma cópia compacta da cabeça podada dos drafts unidos.
 * @llmdoc Os destinos são os bancos global.draft.cabeca_podada.{peso,escala,mapa} de uma vaga do lote
 *   (preparar_cauda_podada_lote); a origem é a lm_head INT8 completa e as escalas F32 dela.
 */
struct DestinoCabecaPodada {
    uint64_t pesoCompleto=0,escalaCompleta=0,pesoDestino=0,escalaDestino=0,mapaDestino=0;
};

/**
 * Copia para a cauda as linhas da lm_head que o mapa já gravado no dispositivo pede, no stream nulo e sem espera.
 * @param d endereços da cópia compacta (pesos de origem e de destino alinhados a 16 B)
 * @param numLinhas linhas da cauda
 * @return void
 * @throws std::runtime_error HIP recusou o lançamento
 * @llmdoc Contrato de ordem: todo leitor dos bancos global.draft.cabeca_podada.* lança no stream nulo ou espera o
 *   stream nulo antes de lançar noutro stream. Os leitores são ExecutorDraftLoteHIP (executor_draft_m16_hip.h),
 *   ExecutorAdaptativoB1HIP (executor_verify_adaptativo_hip.h) e ExecutorDFlash2HIP (executor_dflash2_hip.h), que
 *   lançam seus grafos com hipGraphLaunch no stream nulo; o stream non-blocking deles só serve para a captura.
 */
inline void compactar_cauda_cabeca_podada(const DestinoCabecaPodada& d,uint32_t numLinhas) {
    hipLaunchKernelGGL(::megakernel::draft_podado::preparar_pesos_faixa,dim3(80),dim3(256),0,nullptr,
        reinterpret_cast<const uint4*>(d.pesoCompleto),reinterpret_cast<const float*>(d.escalaCompleta),
        reinterpret_cast<const int32_t*>(d.mapaDestino),numLinhas,
        reinterpret_cast<uint4*>(d.pesoDestino),reinterpret_cast<float*>(d.escalaDestino));
    HIPW(hipGetLastError());
}

/**
 * Monta a cauda guiada pelo texto da cabeça podada de uma vaga do lote.
 * @param d endereços da cópia compacta (pesos de origem e de destino alinhados a 16 B)
 * @param base seleção fixa da cabeça podada, IDs crescentes e sem repetição
 * @param cauda linhas da cauda (CAUDA_TEXTO)
 * @param vocabLogico limite exclusivo dos tokens aceitos no prompt
 * @return std::function<void(const std::vector<int32_t>&)> cauda da requisição, a partir dos tokens do prompt
 * @throws std::runtime_error vocabulário lógico fora do intervalo, pesos desalinhados a 16 B, memória fixada ou
 *   evento recusados pelo HIP
 * @llmdoc A cauda devolvida lança std::runtime_error para token fora de [0, vocabLogico) antes de qualquer trabalho
 *   na GPU. Escolhe os IDs do prompt fora da seleção por ocorrências decrescentes, ID crescente no empate, até `cauda`;
 *   grava-os crescentes e completa com cópias do último (ou do último da seleção, sem nenhum). A ordem por (contagem
 *   decrescente, ID crescente) é total porque os IDs são distintos. Contagem por tabela direta O(P), mapa numa área
 *   fixada e hipMemcpyAsync só da cauda no stream nulo, seguida de compactar_cauda_cabeca_podada, sem
 *   espera. A área fixada só é regravada depois do evento da cópia anterior.
 */
inline std::function<void(const std::vector<int32_t>&)> montar_cauda_texto_podada(const DestinoCabecaPodada& d,
    const std::vector<int32_t>& base,uint64_t cauda,int64_t vocabLogico) {
    if(vocabLogico<=0 || vocabLogico>int64_t(dimensoes_modelo::VOCABULARIO))
        throw std::runtime_error("guided tail of the draft head: logical vocabulary out of range");
    if(d.pesoCompleto%16!=0 || d.pesoDestino%16!=0)
        throw std::runtime_error("16 B alignment required for the uint4 copy of the pruned head");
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
    return [st,base,cauda,vocabLogico,d](const std::vector<int32_t>& prompt) {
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
        HIPW(hipMemcpyAsync(reinterpret_cast<void*>(d.mapaDestino),st->mapaCaudaFixado,
                            size_t(cauda)*sizeof(int32_t),hipMemcpyHostToDevice,nullptr));
        HIPW(hipEventRecord(st->eventoCauda,nullptr));
        st->eventoPendente=true;
        compactar_cauda_cabeca_podada(d,uint32_t(cauda));
        std::fprintf(stderr,"draft head_text prompt=%zu outside_selection=%zu tail=%llu used=%llu truncated=%llu%s\n",
            prompt.size(),st->fora.size(),(unsigned long long)cauda,(unsigned long long)usados,
            (unsigned long long)(st->fora.size()-usados),marca_sequencia_stderr());
    };
}

/**
 * Reservas do prefill grande, adquiridas antes do dimensionamento do Engram.
 * @llmdoc Buffers pertencem à sessão, sem liberação própria nem alocação por pedido.
 */
struct ReservaPrefillGrandeHIP {
    uint64_t arena=0, bytes=0;
    uint64_t extrasE3=0;  ///< reserva E3 adquirida antes de dimensionar Engram
    int64_t* tokensFixados=nullptr;  ///< área HOST fixada de onde sai o H2D dos tokens de cada bloco, viva até o fim do processo
    std::vector<uint64_t> residuosDraftEstacionado;  ///< bancos dos draft-prefill estacionados
    uint64_t bytesResiduoDraft=0;                    ///< capacidade de cada banco estacionado
    /**
     * Reserva a arena, a área fixada dos tokens e, com a NPU, os extras E3.
     * @param h sessão proprietária das alocações
     * @param o opções lidas (pedaço M8B, contexto e NPU)
     * @throws std::runtime_error dimensionamento ou alocação recusados
     * @llmdoc Consultar os atributos do kernel antes da arena força a carga do módulo da GPU, que assim já está na conta
     *   da memória livre medida depois.
     */
    ReservaPrefillGrandeHIP(Host& h,const Opcoes& o) {
        hipFuncAttributes modulo{};
        HIPW(hipFuncGetAttributes(&modulo,reinterpret_cast<const void*>(prefill_grande::expandir_embedding)));
        bytes=bytes_arena_prefill_com_M8B(BLOCO_PREFILL_GRANDE,o.prefill_pedaco_M8B,o.contexto,BLOCOS_DISPATCH_PREFILL);
        arena=mk_alocar(h.s,bytes);
        if(!arena) throw std::runtime_error(std::string("arena prefill grande: ")+mk_erro(h.s));
#if defined(_WIN32)
        if(!o.prefill_NPU_diretorio.empty()) {
            extrasE3=mk_alocar(h.s,prefill_grande::npu::BYTES_RESERVA_E3);
            if(!extrasE3) throw std::runtime_error(std::string("prefill E3 reservation: ")+mk_erro(h.s));
            std::printf("serve reserve_E3_before_engram=%zu BO_XRT_E3=%zu max=%u\n",prefill_grande::npu::BYTES_RESERVA_E3,
                prefill_grande::npu::conferir_artefato_entrada_E3(std::filesystem::path(o.prefill_NPU_diretorio)),
                BLOCO_PREFILL_GRANDE);
        }
#endif
        HIPW(hipHostMalloc(reinterpret_cast<void**>(&tokensFixados),size_t(o.prefill_pedaco_M8B)*sizeof(int64_t),
                           hipHostMallocDefault));
        std::printf("serve reserve_prefill_grande_before_engram=%llu max=%u block=%u\n",(unsigned long long)bytes,
            o.prefill_pedaco_M8B,BLOCO_PREFILL_GRANDE);
        std::fflush(stdout);
    }
    /**
     * Reserva o banco do draft-prefill estacionado antes do Engram.
     * @param h sessão proprietária da alocação
     * @param contexto tokens por vaga; o maior prompt admissível é contexto − 1
     * @param capacidade maior linha da rota grande, o pedaço M8B
     * @return void
     * @throws std::runtime_error alocação recusada
     * @llmdoc Um banco F32[capacidade,10240], comum às vagas: o draft-prefill da penúltima linha de um prompt fica
     *   estacionado nele até a resposta da última (LacoServeMTP). Com um contexto que cabe numa linha não há o que
     *   estacionar. Fora da margem de 2 GiB do nível quente, como as demais reservas da rota grande.
     */
    void reservar_residuo_draft(Host& h,uint32_t contexto,uint32_t capacidade) {
        if(contexto-1u<=capacidade) return;
        bytesResiduoDraft=prefill_grande::alinhar_bytes(uint64_t(capacidade)*dimensoes_modelo::HC_LARGURA*sizeof(float));
        const auto endereco=mk_alocar(h.s,bytesResiduoDraft);
        if(!endereco) throw std::runtime_error(std::string("parked draft-prefill bank: ")+mk_erro(h.s));
        residuosDraftEstacionado.push_back(endereco);
        std::printf("serve reserve_draft_parked_before_engram=%llu\n",(unsigned long long)bytesResiduoDraft);
        std::fflush(stdout);
    }
    ReservaPrefillGrandeHIP(const ReservaPrefillGrandeHIP&)=delete;
    ReservaPrefillGrandeHIP& operator=(const ReservaPrefillGrandeHIP&)=delete;
};

#if defined(_WIN32)
/**
 * Endereço do banco INT8 da entrada GDN da camada 0, que a montagem da sessão E3 prepara uma vez.
 * @param plano bancos de pesos reais da sessão, já carregados na GPU
 * @return const int8_t* banco L00.gdn.in_proj.peso, o mesmo camada.entrada.peso de ligar_prefill_grande
 * @throws std::runtime_error banco fora do contrato INT8 [GDN_LINHAS_ENTRADA][OCULTO] alinhado a 256
 * @llmdoc O ControladorBUnicoE3 confere o mesmo endereço em todo bloco e lança ErroIntegracao se divergir.
 */
const int8_t* peso_B_montagem_E3(const Plano& plano) {
    const std::string nome=prefixo_prefill_grande(0)+".gdn.in_proj.peso";
    const auto& peso=plano.bancos.at(plano.exigir(banco_do_binding(nome)));
    if(peso.classe!="peso" || peso.dtype!="I8" ||
       peso.forma!=forma_texto({dimensoes_modelo::GDN_LINHAS_ENTRADA,dimensoes_modelo::OCULTO}) ||
       !peso.endereco || peso.endereco%256)
        throw std::runtime_error("B in the E3 assembly: bank "+nome+" outside the INT8 contract (dtype="+peso.dtype+
                                 "; MXFP4 refused on the NPU)");
    return reinterpret_cast<const int8_t*>(peso.endereco);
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
 * @llmdoc A posse HOST precede montar: falha parcial não perde coordenador/contexto. BOs XRT são adquiridos antes do dimensionamento Engram, fora da margem
 *   de 2 GiB.
 */
std::shared_ptr<prefill_grande::npu::CoordenadorPrefillE3> criar_plug_prefill_E3(Host& h,const Opcoes& o,
    const Plano& plano,const ReservaPrefillGrandeHIP& reserva) {
#if !defined(_WIN32)
    (void)h;(void)o;(void)plano;(void)reserva;
    return nullptr;  // sem XRT, ler_opcoes já recusou a rota NPU
#else
    namespace npu=prefill_grande::npu;
    if(o.prefill_NPU_diretorio.empty()) return nullptr;
    if(!h.dono || !reserva.extrasE3) throw std::runtime_error("prefill_NPU without a strong session owner or E3 reservation");
    std::vector<cadeia_NPU_E3::DonoAlocacaoE3> alocacoes{
        {h.dono,reinterpret_cast<const void*>(reserva.arena),size_t(reserva.bytes)},
        {h.dono,reinterpret_cast<const void*>(reserva.extrasE3),npu::BYTES_RESERVA_E3}};
    std::set<uint64_t> vistos;
    for(const auto& banco:plano.bancos)
        if(banco.endereco && banco.bytes && vistos.insert(banco.endereco).second)
            alocacoes.push_back({h.dono,reinterpret_cast<const void*>(banco.endereco),size_t(banco.bytes)});
    auto plug=std::make_shared<npu::CoordenadorPrefillE3>(std::filesystem::path(o.prefill_NPU_diretorio),
        peso_B_montagem_E3(plano),std::move(alocacoes),reinterpret_cast<void*>(reserva.extrasE3));
    h.donoE3.assumir(plug,h.dono);
    plug->montar();
    return plug;
#endif
}

/**
 * KVPREFIXO: banco do prefixo guardado no dispositivo, uma cópia de cada estado do alvo que não é cache da QSA.
 * @llmdoc Os estados do alvo são os mesmos bancos no target M1, no verify M4, nas formas de prefill e no executor
 *   grande (vinculados por nome: servir_mtp_lote e ligacao_prefill_grande.h), então copiar os do target M1 basta. Ficam de
 *   fora os quatro caches da QSA (k, v, raw e compressed), indexados pela posição. As cópias device→device vão
 *   enfileiradas no fluxo nulo (hipMemcpyAsync), que as executa na ordem, entre uma sincronização do dispositivo antes
 *   (há fluxos sem bloqueio, de captura e da cabeça draft) e uma espera só depois da última: o guardar acontece uma vez
 *   por requisição, entre linhas do prompt, e o restaurar antes do primeiro lançamento da requisição retomada. Na
 *   volta das duas o dispositivo está parado, contrato de quem as chama (a árvore Radix do lote copia logo em seguida
 *   sem nova sincronização). Os bancos são reservados
 *   antes do Engram, como os demais da rota grande (o nível quente usa a memória medida depois de todos).
 */
class GuardaPrefixoHIP final : public GuardaPrefixoServe {
public:
    /** Banco de espera comum às vagas: os estados da guarda perto do fim enquanto o banco da vaga tem os da fronteira. */
    struct BancoEspera {
        uint64_t endereco=0,bytes=0;
        const GuardaPrefixoHIP* dona=nullptr;  ///< vaga cujos estados estão nele; nulo = nenhuma
    };
private:
    /** Um estado, a sua cópia no banco da vaga e o deslocamento dela no banco de espera. */
    struct Copia { uint64_t vivo=0,banco=0,bytes=0; std::string nome; uint32_t camada=0; uint64_t espera=0; bool PLE=false; };
    std::vector<Copia> copias_;
    BancoEspera& espera_;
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
     * @param espera banco de espera das vagas, vivo enquanto este existir; a primeira vaga o reserva
     * @throws std::runtime_error estado sem endereço ou sem camada no nome, nenhum estado a guardar, vagas com estados de
     *   tamanhos diferentes ou alocação recusada
     */
    GuardaPrefixoHIP(Host& h,const std::vector<Ligacao>& ls,const std::vector<uint64_t>& enderecos,BancoEspera& espera)
        : espera_(espera) {
        size_t caches=0;
        for(const auto& l:ls) {
            if(l.categoria!="estado") continue;
            if(cache_QSA(l.nome)) { ++caches; continue; }
            const uint64_t vivo=enderecos.at(l.buffer);
            if(!vivo || !l.bytes) throw std::runtime_error("saved prefix state without an address: "+l.nome);
            const uint64_t bytes=prefill_grande::alinhar_bytes(l.bytes);
            const uint64_t banco=mk_alocar(h.s,bytes);
            if(!banco) throw std::runtime_error("saved prefix bank "+l.nome+": "+mk_erro(h.s));
            unsigned camada=0;
            if(std::sscanf(l.nome.c_str(),"L%2u.",&camada)!=1 || camada>=dimensoes_modelo::CAMADAS)
                throw std::runtime_error("saved prefix state without a layer: "+l.nome);
            copias_.push_back({vivo,banco,l.bytes,l.nome,camada,bytesBanco_,l.nome.find(".ple.")!=std::string::npos});
            bytesBanco_+=bytes;
        }
        if(copias_.empty() || !caches) throw std::runtime_error("saved prefix without recurrence states or without QSA caches in the target");
        if(!espera_.endereco) {
            espera_.endereco=mk_alocar(h.s,bytesBanco_);
            if(!espera_.endereco) throw std::runtime_error(std::string("saved prefix waiting bank: ")+mk_erro(h.s));
            espera_.bytes=bytesBanco_;
        }
        if(espera_.bytes!=bytesBanco_) throw std::runtime_error("saved prefix waiting bank with another size");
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
     * @copydoc GuardaPrefixoServe::guardar_camada
     * @throws std::runtime_error falha HIP no enfileiramento de uma cópia
     */
    void guardar_camada(uint32_t camada,bool PLE,bool emEspera) override {
        for(const auto& c:copias_)
            if(c.camada==camada && c.PLE==PLE)
                HIPW(hipMemcpyAsync(reinterpret_cast<void*>(emEspera ? espera_.endereco+c.espera : c.banco),
                                    reinterpret_cast<const void*>(c.vivo),size_t(c.bytes),hipMemcpyDeviceToDevice,nullptr));
        if(emEspera) espera_.dona=this;
        else guardado_=true;
    }
    /**
     * @copydoc GuardaPrefixoServe::promover_espera
     * @throws std::runtime_error espera com estados de outra vaga, falha HIP na sincronização ou no enfileiramento
     */
    void promover_espera() override {
        if(espera_.dona!=this) throw std::runtime_error("saved prefix waiting bank belongs to another slot");
        for(const auto& c:copias_)
            HIPW(hipMemcpyAsync(reinterpret_cast<void*>(c.banco),reinterpret_cast<const void*>(espera_.endereco+c.espera),
                                size_t(c.bytes),hipMemcpyDeviceToDevice,nullptr));
        HIPW(hipDeviceSynchronize());
        espera_.dona=nullptr;
        guardado_=true;
    }
    /**
     * Endereço da cópia de um estado no banco, de onde a árvore Radix tira os estados do nó.
     * @param nome nome do estado no manifesto
     * @return uint64_t endereço no dispositivo
     * @throws std::runtime_error estado fora do banco
     */
    uint64_t endereco_banco(const std::string& nome) const {
        for(const auto& c:copias_) if(c.nome==nome) return c.banco;
        throw std::runtime_error("state outside the saved prefix bank: "+nome);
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

}  // namespace

/**
 * Corpo do motor trocável: sessão, adoção dos bancos do residente e serve em lote.
 *
 * @param argc número de argumentos
 * @param argv ver as opções no cabeçalho do arquivo
 * @param residentes bancos de peso entregues pelo residente_pesos
 * @return int código do serve (0 = passou); 2 = erro de uso ou de HIP
 * @llmdoc O Host sobrevive ao desenrolar do serve. A espera pelo dono E3 impedido, nos catches e em todo fechamento
 *   explícito, vai até PRAZO_FRONTEIRA_E3 (20 s); com o impedimento de pé, sai `FALHA-FRONTEIRA-E3 origem=<ponto>` e o
 *   processo (o residente inteiro) termina por std::_Exit com o código 70, sem rodar destrutor nenhum. Saída do SO nunca
 *   é fence: ela só torna a falha explícita para a recuperação. O protocolo é separado antes da leitura das opções:
 *   toda recusa sai no stderr da troca, antes do HIP.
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
        marcar_memoria_troca("motor_inicio");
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
        h.dono=std::shared_ptr<void>(h.s,[](void* sessao) { destruir_sessao_verificada(sessao); });

        // Plano (cabeçalhos dos shards e config): a tabela n-gram da PLE e a torre visual ficam fora da GPU.
        const auto p0=std::chrono::steady_clock::now();
        const json::Valor cfg=ler_config((std::filesystem::path(o.pesos)/"config.json").string());
        Plano plano=montar_plano(o.pesos,cfg,o.contexto,1,4,o.gdn_mxfp4);
        std::printf("plan bancos=%zu tensors_gpu=%zu tensors_outside=%llu ple_outside_gpu=%.2fGB time=%.0fms\n",plano.bancos.size(),
                    plano.tensores.size(),(unsigned long long)plano.fora_tensores,plano.fora_bytes/1e9,
                    std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-p0).count());
        std::vector<uint32_t> do_plano;  // h.bancos[i] = plano.bancos[do_plano[i]]
        for(uint32_t i=0;i<plano.bancos.size();++i) {
            const auto& b=plano.bancos[i];
            if(b.classe!="peso") continue;  // o estado do serve é o do manifesto (bancos próprios do programa)
            h.bancos.push_back(b);do_plano.push_back(i);
        }
        // Os bancos de peso já estão alocados, zerados e carregados pelo residente (mesmo plano e mesmo carregador, do
        // mesmo commit); a sessão só os registra como faixas externas.
        adotar_bancos_residentes(h,plano,do_plano,residentes);
        marcar_memoria_troca("motor_apos_adocao");
        const int rc=servir_mtp_lote(h,o,plano,cfg,protocolo);
        marcar_memoria_troca("motor_apos_servir");
        concluir_E3_HOST(h);
        marcar_memoria_troca("motor_apos_E3");
        h.s=nullptr;h.dono.reset();
        std::printf("MEMORIA_TROCA sessao_destruida codigo=%d erro=\"%s\"\n",codigo_destruicao_sessao,
                    erro_destruicao_sessao.c_str());
        marcar_memoria_troca("motor_apos_sessao");
        std::printf("FIM ok falhas=0\n");
        return rc;
    } catch(const std::exception& e) {
        std::printf("RESULTADO host failed with exception: %s\n",e.what());
        std::fflush(stdout);
        const auto fechado=encerrar_E3_com_prazo(h.donoE3,"catch_main",std::current_exception(),&std::_Exit);
        g_e3_fechado_limpo=static_cast<bool>(fechado) && !fechado->impedimento && !fechado->houve_impedimento &&
            fechado->capacidades_retidas==0 && fechado->fatais==0;
        return 2;
    } catch(...) {
        std::printf("RESULTADO host failed excecao_nao_padrao=sim\n");
        std::fflush(stdout);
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
