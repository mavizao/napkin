// Parte do host da torre de visão que não depende de HIP (testável na CPU): o plano do shard próprio da torre e as
// tabelas por patch que a torre consome (embedding de posição interpolado, posições do RoPE 2D, cossenos e senos).
// Responsabilidades:
//   1. ler o cabeçalho do shard da torre (`torre_visao.safetensors`, gravado por modelo/conversor_torre_visao.py),
//      exigir os 333 tensores `model.visual.*` em BF16 com as formas do vision_config e dar a cada um o deslocamento
//      num banco único BF16 cru (alinhado a 256 B), na ordem canônica de `nomes_tensores_torre`;
//   2. validar a grade de cada imagem (image_grid_thw) e montar, na ordem dos blocos de junção 2×2 do processador,
//      os quatro índices e pesos bilineares (align_corners=True) do embedding de posição, as posições (linha, coluna)
//      do RoPE e as tabelas de cosseno e seno por posição;
//   3. dar o preenchimento por imagem dos buffers da atenção.
// @package megakernel.host_win
// @llmdoc Independente do plano dos pesos de texto (leiaute_pesos.h): o montar_plano continua descartando
//   `model.visual.*` dos 131 shards do checkpoint, e a torre vem só do shard próprio. As contas da interpolação repetem
//   as da referência em F32 (transformers/vision_utils.py: _interpolation_axis_taps_weights,
//   get_vision_interpolation_indices_and_weights e get_vision_position_ids); as do RoPE seguem
//   Qwen4ExpVisionRotaryEmbedding (modeling_qwen4_exp.py) com a divergência declarada em montar_tabelas_torre. Só
//   imagens: t tem de ser 1 (vídeo fora do escopo). Contas de patches em 64 bits, com o teto do processador oficial
//   (PATCHES_MAXIMOS_IMAGEM por imagem).
#pragma once
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>
#include "leiaute_pesos.h"
#include "../native/gfx1151/visao/dimensoes_torre_visao.h"

namespace megakernel::host_win {

/** @llmdoc Peças de um bloco da torre, na ordem canônica do banco (índice da peça = posição nesta lista). */
enum class PecaBlocoTorre : uint32_t {
    NORMA1_PESO, NORMA1_VIES, QKV_PESO, QKV_VIES, PROJ_PESO, PROJ_VIES,
    NORMA2_PESO, NORMA2_VIES, FC1_PESO, FC1_VIES, FC2_PESO, FC2_VIES
};
/** @llmdoc Índices dos tensores globais da torre na ordem canônica (os blocos vêm depois, 12 por bloco, e o merger no fim). */
enum class TensorGlobalTorre : uint32_t { PATCH_PESO, PATCH_VIES, POSICAO };
/** @llmdoc Peças do merger, depois dos blocos. */
enum class PecaMergerTorre : uint32_t { NORMA_PESO, NORMA_VIES, FC1_PESO, FC1_VIES, FC2_PESO, FC2_VIES };

/** Nome e forma de um tensor da torre. */
struct TensorEsperadoTorre {
    std::string nome;
    std::vector<uint64_t> forma;
};

/**
 * Lista canônica dos 333 tensores da torre: patch embed, posição, 27 blocos (12 peças cada) e merger.
 *
 * @return std::vector<TensorEsperadoTorre> nome no checkpoint e forma BF16
 * @llmdoc Ordem e formas do vision_config (dimensoes_torre_visao.h). O índice de cada tensor no banco sai desta
 *   ordem: 3 globais, 3 + 12·b + peça para o bloco b, 3 + 12·27 + peça para o merger.
 */
inline std::vector<TensorEsperadoTorre> nomes_tensores_torre() {
    const uint64_t H=torre_visao::OCULTO_TORRE,I=torre_visao::INTERMEDIARIO,J=torre_visao::LARGURA_JUNTADA,S=torre_visao::SAIDA;
    std::vector<TensorEsperadoTorre> r;
    r.push_back({"model.visual.patch_embed.proj.weight",{H,uint64_t(torre_visao::CANAIS),uint64_t(torre_visao::QUADROS_PATCH),
                                                         uint64_t(torre_visao::LADO_PATCH),uint64_t(torre_visao::LADO_PATCH)}});
    r.push_back({"model.visual.patch_embed.proj.bias",{H}});
    r.push_back({"model.visual.pos_embed.weight",{uint64_t(torre_visao::POSICOES),H}});
    for(int b=0;b<torre_visao::PROFUNDIDADE;++b) {
        const std::string p="model.visual.blocks."+std::to_string(b)+".";
        r.push_back({p+"norm1.weight",{H}});
        r.push_back({p+"norm1.bias",{H}});
        r.push_back({p+"attn.qkv.weight",{uint64_t(torre_visao::LINHAS_QKV),H}});
        r.push_back({p+"attn.qkv.bias",{uint64_t(torre_visao::LINHAS_QKV)}});
        r.push_back({p+"attn.proj.weight",{H,H}});
        r.push_back({p+"attn.proj.bias",{H}});
        r.push_back({p+"norm2.weight",{H}});
        r.push_back({p+"norm2.bias",{H}});
        r.push_back({p+"mlp.linear_fc1.weight",{I,H}});
        r.push_back({p+"mlp.linear_fc1.bias",{I}});
        r.push_back({p+"mlp.linear_fc2.weight",{H,I}});
        r.push_back({p+"mlp.linear_fc2.bias",{H}});
    }
    r.push_back({"model.visual.merger.norm.weight",{H}});
    r.push_back({"model.visual.merger.norm.bias",{H}});
    r.push_back({"model.visual.merger.linear_fc1.weight",{J,J}});
    r.push_back({"model.visual.merger.linear_fc1.bias",{J}});
    r.push_back({"model.visual.merger.linear_fc2.weight",{S,J}});
    r.push_back({"model.visual.merger.linear_fc2.bias",{S}});
    return r;
}

/**
 * Índice canônico de uma peça de bloco.
 *
 * @param bloco bloco de 0 a 26
 * @param peca peça
 * @return uint32_t índice em nomes_tensores_torre
 */
inline uint32_t indice_tensor_bloco(int bloco,PecaBlocoTorre peca) {
    return 3u+12u*uint32_t(bloco)+uint32_t(peca);
}

/**
 * Índice canônico de uma peça do merger.
 *
 * @param peca peça
 * @return uint32_t índice em nomes_tensores_torre
 */
inline uint32_t indice_tensor_merger(PecaMergerTorre peca) {
    return 3u+12u*uint32_t(torre_visao::PROFUNDIDADE)+uint32_t(peca);
}

/** Plano do banco da torre: tensores do shard na ordem canônica e deslocamento de cada um no banco único. */
struct PlanoTorreVisao {
    std::filesystem::path shard;
    std::vector<TensorCru> tensores;        ///< na ordem de nomes_tensores_torre
    std::vector<uint64_t> deslocamentos;    ///< bytes dentro do banco, alinhados a 256
    uint64_t bytes_banco=0;                 ///< tamanho do banco (fim do último tensor, alinhado a 256)
    uint64_t bytes_tensores=0;              ///< soma dos bytes dos tensores
};

/**
 * Monta o plano do banco da torre a partir do cabeçalho do shard próprio.
 *
 * @param shard caminho do torre_visao.safetensors
 * @return PlanoTorreVisao
 * @throws std::runtime_error: shard ausente ou malformado, tensor faltando, sobrando, com dtype diferente de BF16,
 *   com forma diferente do vision_config ou com bytes no shard diferentes de prod(forma)·2 (o que inclui fim antes do
 *   início nos data_offsets, que dá um tamanho sem sinal fora da forma)
 * @llmdoc Reaproveita ler_cabecalho e exigir_forma do plano de texto. O patch embed [1152, 3, 2, 16, 16] vai cru:
 *   em memória é a matriz [1152][1536] na ordem (canal, quadro, linha, coluna) do pixel_values.
 */
inline PlanoTorreVisao montar_plano_torre_visao(const std::filesystem::path& shard) {
    const auto lidos=ler_cabecalho(shard);
    std::map<std::string,TensorCru> por_nome;
    for(const auto& x:lidos) por_nome[x.nome]=x;
    const auto esperados=nomes_tensores_torre();
    if(lidos.size()!=esperados.size())
        throw std::runtime_error("shard da torre com "+std::to_string(lidos.size())+" tensores, esperava "+
                                 std::to_string(esperados.size())+": "+shard.string());
    PlanoTorreVisao p;
    p.shard=shard;
    for(const auto& e:esperados) {
        const auto it=por_nome.find(e.nome);
        if(it==por_nome.end()) throw std::runtime_error("tensor da torre ausente do shard: "+e.nome);
        exigir_forma(it->second,"BF16",e.forma);
        uint64_t elementos=1;
        for(const uint64_t d:e.forma) elementos*=d;
        if(it->second.bytes!=elementos*2)
            throw std::runtime_error("tensor da torre com "+std::to_string(it->second.bytes)+" bytes no shard, a forma BF16 "+
                                     forma_texto(e.forma)+" pede "+std::to_string(elementos*2)+": "+e.nome);
        p.deslocamentos.push_back(p.bytes_banco);
        p.tensores.push_back(it->second);
        p.bytes_tensores+=it->second.bytes;
        p.bytes_banco=(p.bytes_banco+it->second.bytes+255)/256*256;
    }
    return p;
}

/** Grade de uma imagem (uma linha de image_grid_thw) e onde ela fica nos buffers da chamada. */
struct ImagemTorre {
    uint32_t t=0,h=0,w=0;       ///< grade em patches
    uint32_t patch_inicio=0;    ///< primeiro patch da imagem no pixel_values
    uint32_t patches=0;         ///< h·w
    uint32_t preenchido_inicio=0;  ///< primeiro token da imagem nos buffers de Q, K e Vᵀ
    uint32_t preenchidos=0;     ///< patches arredondados para cima a TOKENS_ALINHAMENTO
};

/** Tabelas por patch e por posição de uma chamada da torre. */
struct TabelasTorre {
    std::vector<ImagemTorre> imagens;
    uint32_t patches=0;             ///< soma dos patches
    uint32_t preenchidos=0;         ///< soma dos preenchidos (passo dos buffers da atenção)
    uint32_t posicoes_rope=0;       ///< maior lado da grade (linhas das tabelas de cosseno e seno)
    std::vector<int32_t> indices;   ///< [patches][4] linhas do pos_embed
    std::vector<float> pesos;       ///< [patches][4] pesos bilineares
    std::vector<int32_t> posicoes;  ///< [patches][2] (linha, coluna) do RoPE
    std::vector<float> cossenos,senos;  ///< [posicoes_rope][18]
};

/**
 * Taps e pesos bilineares de um eixo com align_corners=True, em F32 como a referência.
 *
 * @param indice posição no eixo da imagem (linha ou coluna do patch)
 * @param tamanho tamanho do eixo da imagem em patches
 * @param taps recebe os dois índices na grade aprendida de 48
 * @param pesos recebe os dois pesos
 * @return void
 * @llmdoc src = (indice·47) / max(tamanho − 1, 1) em F32; taps piso e piso + 1 limitados a [0, 47]; peso
 *   max(1 − |src − piso − deslocamento|, 0). É _interpolation_axis_taps_weights com mode bilinear e padding border.
 */
inline void taps_eixo_torre(uint32_t indice,uint32_t tamanho,int32_t (&taps)[2],float (&pesos)[2]) {
    const float lado_menos_um=float(torre_visao::LADO_POSICAO-1);
    const float origem=(float(indice)*lado_menos_um)/float(std::max<uint32_t>(tamanho,2)-1);
    const float piso=std::floor(origem);
    for(int d=0;d<2;++d) {
        const int32_t bruto=int32_t(piso)+d;
        taps[d]=std::clamp<int32_t>(bruto,0,torre_visao::LADO_POSICAO-1);
        const float distancia=std::fabs((origem-piso)-float(d));
        pesos[d]=std::max(1.0f-distancia,0.0f);
    }
}

/**
 * Monta as tabelas de uma chamada da torre a partir de image_grid_thw.
 *
 * @param grade image_grid_thw em linhas (t, h, w), uma por imagem
 * @param patches_entrada linhas do pixel_values entregue
 * @return TabelasTorre
 * @throws std::runtime_error: grade vazia, t diferente de 1, h ou w nulo ou ímpar, h·w acima do teto do processador
 *   oficial (PATCHES_MAXIMOS_IMAGEM), soma de h·w diferente das linhas do pixel_values, ou preenchimento total acima
 *   de 32 bits
 * @llmdoc Ordem dos patches de cada imagem: blocos de junção 2×2 em ordem de linha, e dentro do bloco
 *   (linha, coluna) em ordem de linha (get_vision_position_ids e o reordenamento do processador). h·w e as somas
 *   são feitos em 64 bits antes de qualquer conferência, para nenhum produto dar a volta. Cossenos e senos:
 *   expoente 2j/36 e inv_freq = 1 / 10000^expoente em F32, ângulo = posição·inv_freq em F32. Divergência declarada:
 *   a potência, o cosseno e o seno são calculados em double e arredondados para F32, enquanto a referência faz
 *   `base ** (arange/36)` e `freqs.cos()`/`.sin()` em float32; os valores podem diferir no último bit.
 */
inline TabelasTorre montar_tabelas_torre(const std::vector<std::array<uint32_t,3>>& grade,uint32_t patches_entrada) {
    if(grade.empty()) throw std::runtime_error("torre de visão chamada sem imagem");
    TabelasTorre r;
    uint64_t soma_patches=0,soma_preenchidos=0;
    for(const auto& g:grade) {
        ImagemTorre im;
        im.t=g[0];im.h=g[1];im.w=g[2];
        if(im.t!=1) throw std::runtime_error("torre de visão só aceita imagem (t = 1), recebeu t = "+std::to_string(im.t));
        if(!im.h || !im.w || im.h%torre_visao::JUNCAO || im.w%torre_visao::JUNCAO)
            throw std::runtime_error("grade da imagem com lado nulo ou ímpar: "+std::to_string(im.h)+"x"+std::to_string(im.w));
        const uint64_t patches=uint64_t(im.h)*uint64_t(im.w);
        if(patches>uint64_t(torre_visao::PATCHES_MAXIMOS_IMAGEM))
            throw std::runtime_error("imagem com "+std::to_string(patches)+" patches ("+std::to_string(im.h)+"x"+
                                     std::to_string(im.w)+"), acima do teto do processador de "+
                                     std::to_string(torre_visao::PATCHES_MAXIMOS_IMAGEM));
        const uint64_t preenchidos=(patches+torre_visao::TOKENS_ALINHAMENTO-1)/torre_visao::TOKENS_ALINHAMENTO*
                                   torre_visao::TOKENS_ALINHAMENTO;
        if(soma_preenchidos+preenchidos>UINT32_MAX)
            throw std::runtime_error("chamada da torre com imagens demais: o preenchimento passa de 32 bits");
        im.patch_inicio=uint32_t(soma_patches);
        im.patches=uint32_t(patches);
        im.preenchido_inicio=uint32_t(soma_preenchidos);
        im.preenchidos=uint32_t(preenchidos);
        soma_patches+=patches;
        soma_preenchidos+=preenchidos;
        r.posicoes_rope=std::max({r.posicoes_rope,im.h,im.w});
        r.imagens.push_back(im);
    }
    if(soma_patches!=uint64_t(patches_entrada))
        throw std::runtime_error("pixel_values com "+std::to_string(patches_entrada)+" patches, a grade soma "+
                                 std::to_string(soma_patches));
    r.patches=uint32_t(soma_patches);
    r.preenchidos=uint32_t(soma_preenchidos);
    r.indices.resize(size_t(r.patches)*torre_visao::TAPS_POSICAO);
    r.pesos.resize(size_t(r.patches)*torre_visao::TAPS_POSICAO);
    r.posicoes.resize(size_t(r.patches)*2);
    for(const auto& im:r.imagens) {
        const uint32_t blocos_w=im.w/torre_visao::JUNCAO;
        for(uint32_t local=0;local<im.patches;++local) {
            const uint32_t coluna_dentro=local%torre_visao::JUNCAO,linha_dentro=(local/torre_visao::JUNCAO)%torre_visao::JUNCAO;
            const uint32_t bloco_coluna=(local/torre_visao::PATCHES_POR_TOKEN)%blocos_w,bloco_linha=local/(torre_visao::PATCHES_POR_TOKEN*blocos_w);
            const uint32_t linha=bloco_linha*torre_visao::JUNCAO+linha_dentro,coluna=bloco_coluna*torre_visao::JUNCAO+coluna_dentro;
            const size_t patch=size_t(im.patch_inicio)+local;
            int32_t taps_h[2],taps_w[2];float pesos_h[2],pesos_w[2];
            taps_eixo_torre(linha,im.h,taps_h,pesos_h);
            taps_eixo_torre(coluna,im.w,taps_w,pesos_w);
            for(int a=0;a<2;++a) for(int b=0;b<2;++b) {
                r.indices[patch*4+size_t(2*a+b)]=taps_h[a]*torre_visao::LADO_POSICAO+taps_w[b];
                r.pesos[patch*4+size_t(2*a+b)]=pesos_h[a]*pesos_w[b];
            }
            r.posicoes[patch*2]=int32_t(linha);
            r.posicoes[patch*2+1]=int32_t(coluna);
        }
    }
    r.cossenos.resize(size_t(r.posicoes_rope)*torre_visao::FREQUENCIAS_EIXO);
    r.senos.resize(r.cossenos.size());
    for(int j=0;j<torre_visao::FREQUENCIAS_EIXO;++j) {
        const float expoente=float(2*j)/float(torre_visao::METADE_ROTACAO);
        const float potencia=float(std::pow(torre_visao::THETA_ROPE,double(expoente)));
        const float inversa=1.0f/potencia;
        for(uint32_t pos=0;pos<r.posicoes_rope;++pos) {
            const float angulo=float(pos)*inversa;
            r.cossenos[size_t(pos)*torre_visao::FREQUENCIAS_EIXO+j]=float(std::cos(double(angulo)));
            r.senos[size_t(pos)*torre_visao::FREQUENCIAS_EIXO+j]=float(std::sin(double(angulo)));
        }
    }
    return r;
}

}  // namespace megakernel::host_win
