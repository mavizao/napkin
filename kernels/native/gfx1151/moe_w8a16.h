// PORTE-395 MOE-W8 (gfx1151): forma MoE W8A16 (INT8 por canal + escala F32 por linha, ativação BF16, acumulação FP32)
// dos CORPOS 43 (GATE_UP) e 45 (DOWN), para os experts do MTP, que a F1 grava pela regra int8_canal/v2
// (quantizar_int8_por_canal da F5). O resto do MoE é o da forma W4A16 (moe_w4a16.h), sem mudança: ROTEADOR (40),
// tabela de slots, COMBINAR (46), partição fixa e arestas.
//
// Responsabilidades:
// - forma W8A16 de 43/45: o mesmo opcode e a mesma contagem de acessos da W4A16, com a escala F32 no a3 (na W4A16 ela
//   é FP8 = E8M0; no u5 do gfx942 são 6 acessos e F32 no a1);
// - contrato de cada forma (só descritor), chamado por validar_moe_composto antes do da W4A16;
// - GATE_UP VALU (M ≤ 8) e DOWN VALU (M ≤ 8): os endereços dos vínculos em SGPR e a arena LDS-UNICA entregues às
//   primitivas f3moe::corpo_gate_up_w8 e f3moe::corpo_down_w8<MC> (f3_moe/moe_w8a16_device.h), com a partição da
//   tarefa (p = inicio, P = quantidade, TAMANHO linhas por wave).
//
// Leiautes: peso INT8 [513][N][K] natural (linha-maior, o que o quantizar_int8_por_canal devolve) num binding
// TipoDado::FP8 (largura 1 byte; o ABI não tem I8), escala F32 [513][N]; o expert 512 é o shared_expert. h BF16
// [M·11][640] em ordem natural.
//
// @package megakernel.native.gfx1151
// @llmdoc Incluído por moe_composto_device.h logo depois de moe_w4a16.h (usa mw_ptr, mw_dtype e mw_alinhado dela).
//   O despacho (moe_despacho_corpos.inc) testa moe_w8a16_forma antes de moe_w4a16_forma. As primitivas ::f3moe W8 e
//   ::f3_gdn entram no topo do persistente.hip; a prova integ/prova_integ_moe_w8.hip chama as mesmas primitivas em
//   kernels próprios. Contrato em docs/PORTE-GFX1151-STUBS.md §9.moe-w8.
#pragma once

constexpr uint32_t MW8_M_MAX=::f3moe::W8_M_MAX;                         // só o caminho VALU (n_tok ≤ 8)
constexpr uint64_t MW8_BANCO_W=uint64_t(::f3moe::N_EXPERTS+1)*::f3moe::INTER*::f3moe::OCULTO;  // bytes INT8
constexpr uint64_t MW8_ESC_GATE_UP=uint64_t(::f3moe::N_EXPERTS+1)*::f3moe::INTER;              // F32 por linha
constexpr uint64_t MW8_ESC_DOWN=uint64_t(::f3moe::N_EXPERTS+1)*::f3moe::OCULTO;
constexpr uint32_t MW8_TPW_MAX_GATE_UP=::f3moe::INTER/::f3moe::ONDAS;    // linhas por wave num item (160)
constexpr uint32_t MW8_TPW_MAX_DOWN=::f3moe::OCULTO/::f3moe::ONDAS;      // 640
static_assert(::f3moe::W8_LDS_GATE_UP<=MK_LDS_COMPART_BYTES &&
              ::f3moe::W8_LDS_GATE_UP_FOLHA<=LDS_FOLHA_BYTES,
              "gate+up W8: up to 3 BF16 rows of x in the arena and the 4th in FOLHA");
static_assert(::f3moe::W8_LDS_DOWN<=MK_LDS_COMPART_BYTES,"W8 down: 8 BF16 rows of h in the arena");

/**
 * Forma W8A16 da tarefa MoE (só GATE_UP e DOWN; ROTEADOR e COMBINAR são os da W4A16).
 *
 * @param c configuração do runtime
 * @param t tarefa (CORPO 40..59)
 * @return bool a tarefa é do MoE W8A16 do gfx1151
 * @llmdoc 43 GEMM com 7 acessos, tabela I32 no a1 e escala F32 no a3; 45 GEMM com 5 acessos, tabela I32 no a0 e
 *   escala F32 no a3. A W4A16 tem FP8 no a3; o u5 do gfx942 tem 6 acessos.
 */
__device__ inline bool moe_w8a16_forma(const ConfigRuntime& c,const TarefaGPU& t) {
    const uint32_t o=t.opcode,n=t.acessos_quantidade,i32=uint32_t(TipoDado::I32),f32=uint32_t(TipoDado::F32);
    if(o!=uint32_t(Opcode::GEMM))return false;
    switch(parametro(c,t,Parametro::CORPO)) {
    case 43: return n==7 && mw_dtype(c,t,1)==i32 && mw_dtype(c,t,3)==f32;
    case 45: return n==5 && mw_dtype(c,t,0)==i32 && mw_dtype(c,t,3)==f32;
    default: return false;
    }
}

/**
 * Banco INT8 por canal (peso e escala de uma matriz) com os spans inteiros e readonly.
 *
 * @param c configuração do runtime
 * @param w acesso do peso (FP8 = byte, 513·N·K)
 * @param s acesso da escala (F32, 513·N)
 * @param ns elementos da escala
 * @return bool bindings conferem
 * @llmdoc Peso alinhado a 16 B (cargas b128); escala alinhada a 4 B pelo dtype.
 */
__device__ inline bool mw8_banco(const ConfigRuntime& c,const AcessoGPU& w,const AcessoGPU& s,uint64_t ns) {
    return u5_span(c,w,1,TipoDado::FP8,0,MW8_BANCO_W,MW8_BANCO_W,1) && mw_alinhado(c,w) &&
           u5_span(c,s,1,TipoDado::F32,0,ns,ns,1);
}

/**
 * Contrato das tarefas MoE W8A16 (só descritor).
 *
 * @param c configuração do runtime
 * @param t tarefa aceita por moe_w8a16_forma
 * @return bool forma, partição e bindings conferem
 * @llmdoc Parâmetro M = 1..8; blockDim 128; p = inicio < quantidade = P; TAMANHO = linhas por wave num item
 *   (1..160 no gate+up, 1..640 no down).
 *   43 GATE_UP: a0 x BF16 [M·2560], a1 tabela I32, a2/a3 gate INT8/escala F32, a4/a5 up INT8/escala F32,
 *     a6 h BF16 [M·11·640] (gravação);
 *   45 DOWN: a0 tabela I32, a1 h BF16 [M·11·640], a2/a3 down INT8/escala F32, a4 y_slot F32 [M·11·2560] (gravação).
 */
__device__ inline bool contrato_moe_w8a16(const ConfigRuntime& c,const TarefaGPU& t) {
    const auto* a=c.acessos+t.acessos_inicio;
    const uint64_t m=parametro(c,t,Parametro::M),H=::f3moe::OCULTO,I=::f3moe::INTER;
    const uint64_t linhas=m*::f3moe::LINHAS_TOKEN,tpw=parametro(c,t,Parametro::TAMANHO);
    if(m<1 || m>MW8_M_MAX || blockDim.x!=128u || t.quantidade<1 || t.inicio>=t.quantidade || tpw<1)return false;
    switch(parametro(c,t,Parametro::CORPO)) {
    case 43:
        return tpw<=MW8_TPW_MAX_GATE_UP &&
               u5_span(c,a[0],1,TipoDado::BF16,0,m*H,0,0) && mw_alinhado(c,a[0]) &&
               u5_span(c,a[1],1,TipoDado::I32,0,MW_TAB_I32,MW_TAB_I32,0) && mw_alinhado(c,a[1]) &&
               mw8_banco(c,a[2],a[3],MW8_ESC_GATE_UP) && mw8_banco(c,a[4],a[5],MW8_ESC_GATE_UP) &&
               u5_span(c,a[6],2,TipoDado::BF16,0,linhas*I,0,0) && mw_alinhado(c,a[6]);
    case 45:
        return tpw<=MW8_TPW_MAX_DOWN &&
               u5_span(c,a[0],1,TipoDado::I32,0,MW_TAB_I32,MW_TAB_I32,0) && mw_alinhado(c,a[0]) &&
               u5_span(c,a[1],1,TipoDado::BF16,0,linhas*I,0,0) && mw_alinhado(c,a[1]) &&
               mw8_banco(c,a[2],a[3],MW8_ESC_DOWN) &&
               u5_span(c,a[4],2,TipoDado::F32,0,linhas*H,0,0);
    default: return false;
    }
}

#if defined(__HIP_DEVICE_COMPILE__)
/**
 * Gate+up VALU W8A16 (slots com n_tok ≤ 8) da tarefa: f3moe::corpo_gate_up_w8 com a partição da tarefa.
 *
 * @param c configuração do runtime
 * @param t tarefa GATE_UP (contrato_moe_w8a16)
 * @return void
 * @llmdoc Itens (slot, pedaço de 4·TAMANHO linhas) com passo P = quantidade a partir de p = inicio; x na arena
 *   LDS-UNICA. Ponteiros dos vínculos nascidos aqui (FLAT-GLOBAL), em SGPR pelo mw_ptr.
 */
__device__ __noinline__ void mw8_gate_up_valu(const ConfigRuntime& c,const TarefaGPU& t) {
    ::f3moe::corpo_gate_up_w8(mw_ptr<const uint16_t>(c,t,0),mw_ptr<const ::f3moe::TabelaSlots>(c,t,1),
        mw_ptr<const int8_t>(c,t,2),mw_ptr<const float>(c,t,3),mw_ptr<const int8_t>(c,t,4),mw_ptr<const float>(c,t,5),
        mw_ptr<uint16_t>(c,t,6),t.inicio,t.quantidade,uint32_t(parametro(c,t,Parametro::TAMANHO)),
        reinterpret_cast<uint16_t*>(mk_lds_compart),reinterpret_cast<uint16_t*>(lds_folha()));
}

/**
 * Down VALU W8A16 (slots com n_tok ≤ MC) da tarefa: f3moe::corpo_down_w8<MC> com a partição da tarefa.
 *
 * @tparam MC maior n_tok do caminho (1, 4 ou 8)
 * @param c configuração do runtime
 * @param t tarefa DOWN (contrato_moe_w8a16)
 * @return void
 * @llmdoc h dos tokens do slot na arena LDS-UNICA. Ponteiros dos vínculos nascidos aqui (FLAT-GLOBAL), em SGPR pelo
 *   mw_ptr.
 */
template<int MC>
__device__ __noinline__ void mw8_down_valu(const ConfigRuntime& c,const TarefaGPU& t) {
    ::f3moe::corpo_down_w8<MC>(mw_ptr<const ::f3moe::TabelaSlots>(c,t,0),mw_ptr<const uint16_t>(c,t,1),
        mw_ptr<const int8_t>(c,t,2),mw_ptr<const float>(c,t,3),mw_ptr<float>(c,t,4),t.inicio,t.quantidade,
        uint32_t(parametro(c,t,Parametro::TAMANHO)),reinterpret_cast<uint16_t*>(mk_lds_compart));
}

/**
 * Despacho das tarefas MoE W8A16 pelo CORPO.
 *
 * @param c configuração do runtime
 * @param t tarefa aceita por moe_w8a16_forma (contrato já conferido por validar_tarefa)
 * @return void
 * @llmdoc Chamado por moe_despacho_corpos.inc antes da W4A16. Down com MC = 1 (M = 1), 4 (M ≤ 4) ou 8, como a W4A16;
 *   o gate+up escolhe o J da passada pelo n_tok do slot.
 */
__device__ __forceinline__ void executar_moe_w8a16(const ConfigRuntime& c,const TarefaGPU& t) {
    if(parametro(c,t,Parametro::CORPO)==43) { mw8_gate_up_valu(c,t);return; }
    const uint32_t m=uint32_t(parametro(c,t,Parametro::M));
    if(m==1) mw8_down_valu<1>(c,t);
    else if(m<=4) mw8_down_valu<4>(c,t);
    else mw8_down_valu<8>(c,t);
}
#endif
