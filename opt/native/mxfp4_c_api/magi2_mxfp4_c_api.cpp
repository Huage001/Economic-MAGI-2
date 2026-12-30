// Pure-C++ / Zero-PyTorch CANN 9.2.1 ACL + ACLNN C-ABI Bridge for Ascend 950DT MXFP4+H32 MoE.
// Links ONLY CANN 9.2.1 (libascendcl.so, libopapi.so, libnnopbase.so). Zero libtorch/libpython.

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <algorithm>

#include "acl/acl.h"
#include "acl/acl_rt.h"
#include "aclnn/aclnn_base.h"
#include "aclnn/acl_meta.h"
#include "aclnnop/aclnn_cast.h"
#include "aclnnop/aclnn_mul.h"
#include "aclnnop/aclnn_argsort.h"
#include "aclnnop/aclnn_floor_divide.h"
#include "aclnnop/aclnn_bincount.h"
#include "aclnnop/aclnn_cumsum.h"
#include "aclnnop/aclnn_index_select.h"
#include "aclnnop/aclnn_rotate_quant.h"
#include "aclnnop/aclnn_grouped_matmul_v5.h"
#include "aclnnop/aclnn_clipped_swiglu.h"
#include "aclnnop/aclnn_grouped_matmul_finalize_routing_v3.h"

namespace {

static inline aclTensor* make_nd(const int64_t* dims, uint64_t ndim, aclDataType dt, void* ptr) {
    int64_t strides[4] = {1, 1, 1, 1};
    for (int i = static_cast<int>(ndim) - 2; i >= 0; --i) {
        strides[i] = strides[i + 1] * dims[i + 1];
    }
    return aclCreateTensor(dims, ndim, dt, strides, 0, ACL_FORMAT_ND, dims, ndim, ptr);
}

struct WsBuf {
    void* ptr = nullptr;
    uint64_t cap = 0;

    int32_t ensure(uint64_t need) {
        if (need <= cap) return 0;
        if (ptr) {
            aclrtFree(ptr);
            ptr = nullptr;
            cap = 0;
        }
        uint64_t alloc_sz = std::max<uint64_t>(need, 64ULL * 1024ULL * 1024ULL);
        alloc_sz = ((alloc_sz + (16ULL << 20) - 1ULL) / (16ULL << 20)) * (16ULL << 20);
        aclError rc = aclrtMalloc(&ptr, alloc_sz, ACL_MEM_MALLOC_HUGE_FIRST);
        if (rc != ACL_SUCCESS) {
            fprintf(stderr, "[mxfp4_c_api] aclrtMalloc(%llu) failed rc=%d\n",
                    static_cast<unsigned long long>(alloc_sz), static_cast<int>(rc));
            return static_cast<int32_t>(rc);
        }
        cap = alloc_sz;
        return 0;
    }

    void free_buf() {
        if (ptr) {
            aclrtFree(ptr);
            ptr = nullptr;
            cap = 0;
        }
    }
};

struct ExecCtx {
    WsBuf ws_main;
    WsBuf ws_aux;
    aclrtStream aux_stream = nullptr;
    aclrtEvent ev_start = nullptr;
    aclrtEvent ev_route_done = nullptr;
    int32_t dual_stream = 1;

    int32_t init_streams() {
        if (aux_stream != nullptr) return 0;
        if (aclrtCreateStream(&aux_stream) != ACL_SUCCESS) {
            aux_stream = nullptr;
            dual_stream = 0;
            return 0;
        }
        if (aclrtCreateEvent(&ev_start) != ACL_SUCCESS || aclrtCreateEvent(&ev_route_done) != ACL_SUCCESS) {
            if (ev_start) aclrtDestroyEvent(ev_start);
            if (ev_route_done) aclrtDestroyEvent(ev_route_done);
            aclrtDestroyStream(aux_stream);
            ev_start = ev_route_done = nullptr;
            aux_stream = nullptr;
            dual_stream = 0;
        }
        return 0;
    }

    void destroy() {
        if (ev_start) aclrtDestroyEvent(ev_start);
        if (ev_route_done) aclrtDestroyEvent(ev_route_done);
        if (aux_stream) aclrtDestroyStream(aux_stream);
        ev_start = ev_route_done = nullptr;
        aux_stream = nullptr;
        ws_main.free_buf();
        ws_aux.free_buf();
    }
};

struct Guard {
    aclTensor* t = nullptr;
    explicit Guard(aclTensor* p) : t(p) {}
    ~Guard() { if (t) aclDestroyTensor(t); }
    Guard(const Guard&) = delete;
    Guard& operator=(const Guard&) = delete;
    operator aclTensor*() const { return t; }
};

struct ListGuard {
    aclTensorList* l = nullptr;
    explicit ListGuard(aclTensorList* p) : l(p) {}
    ~ListGuard() { if (l) aclDestroyTensorList(l); }
    ListGuard(const ListGuard&) = delete;
    ListGuard& operator=(const ListGuard&) = delete;
    operator aclTensorList*() const { return l; }
};

#define RUN_ACLNN(wsbuf, stream, get_ws_call, exec_call) \
    do { \
        uint64_t _ws_sz = 0; \
        aclOpExecutor* _exec = nullptr; \
        aclnnStatus _st = (get_ws_call); \
        if (_st != 0) { \
            fprintf(stderr, "[mxfp4_c_api] %s failed st=%d msg=%s\n", #get_ws_call, (int)_st, \
                    aclGetRecentErrMsg() ? aclGetRecentErrMsg() : "(none)"); \
            return (int32_t)_st; \
        } \
        if (_ws_sz > 0) { \
            int32_t _rc = (wsbuf).ensure(_ws_sz); \
            if (_rc != 0) { \
                aclDestroyAclOpExecutor(_exec); \
                return _rc; \
            } \
        } \
        _st = (exec_call); \
        if (_st != 0) { \
            fprintf(stderr, "[mxfp4_c_api] %s failed st=%d msg=%s\n", #exec_call, (int)_st, \
                    aclGetRecentErrMsg() ? aclGetRecentErrMsg() : "(none)"); \
            return (int32_t)_st; \
        } \
    } while (0)

} // namespace

struct Mxfp4ScratchPtrs {
    void* ids_f32;
    void* perm_i64;
    void* tok_i64;
    void* probs_f32;
    void* probs_sorted;
    void* ids_i64;
    void* cnt_i64;
    void* gl0_i64;
    void* x_scaled;
    void* qx_pre;
    void* sx_pre;
    void* qx1;
    void* sx1;
    void* y1;
    void* hid;
    void* qx2;
    void* sx2;
    void* out_f32;
};

extern "C" {

__attribute__((visibility("default")))
void* magi2_mx_c_ws_create(void) {
    auto* ctx = new ExecCtx();
    const char* env_ds = std::getenv("MAGI2_MXFP4_DUAL_STREAM");
    ctx->dual_stream = (env_ds && std::strcmp(env_ds, "0") == 0) ? 0 : 1;
    return ctx;
}

__attribute__((visibility("default")))
void magi2_mx_c_ws_destroy(void* ws) {
    if (ws) {
        auto* ctx = static_cast<ExecCtx*>(ws);
        ctx->destroy();
        delete ctx;
    }
}

__attribute__((visibility("default")))
void magi2_mx_c_ws_release(void* ws) {
    if (ws) {
        auto* ctx = static_cast<ExecCtx*>(ws);
        ctx->ws_main.free_buf();
        ctx->ws_aux.free_buf();
    }
}

__attribute__((visibility("default")))
int32_t magi2_mx_c_exec_chunk(
    void* stream_v,
    void* ws_v,
    const Mxfp4ScratchPtrs* sc,
    void* x_bf16,
    void* probs_ptr,
    void* ids_ptr,
    void* h32_bf16,
    void* gu_qw,
    void* gu_sw,
    void* gu_inv,
    void* dn_qw,
    void* dn_sw,
    void* out_bf16,
    int64_t tc,
    int64_t k_top,
    int64_t num_experts,
    int32_t probs_is_f32,
    int32_t ids_is_i64
) {
    if (tc <= 0) return 0;
    aclrtStream stream = static_cast<aclrtStream>(stream_v);
    ExecCtx& ctx = *static_cast<ExecCtx*>(ws_v);
    if (ctx.dual_stream && ctx.aux_stream == nullptr) {
        ctx.init_streams();
    }
    const bool use_aux = (ctx.dual_stream && ctx.aux_stream != nullptr);
    aclrtStream route_stream = use_aux ? ctx.aux_stream : stream;
    WsBuf& ws_route = use_aux ? ctx.ws_aux : ctx.ws_main;
    WsBuf& ws = ctx.ws_main;

    if (use_aux) {
        aclrtRecordEvent(ctx.ev_start, stream);
        aclrtStreamWaitEvent(route_stream, ctx.ev_start);
    }

    const int64_t mc = tc * k_top;
    const int64_t d_in = 512;
    const int64_t d_mid = 2048;
    const int64_t d_gu = 4096;

    // ---- Stream A (main): Optional Scale + Hadamard-32 Rotate + MXFP4 Dynamic Quant (independent of routing!) ----
    const int64_t dim_x[2] = {tc, d_in};
    const int64_t dim_inv[2] = {1, d_in};
    const int64_t dim_h32[2] = {32, 32};
    const int64_t dim_sx_pre[3] = {tc, d_in / 64, 2};
    Guard t_h32(make_nd(dim_h32, 2, ACL_BF16, h32_bf16));
    char rmode[] = "rint";
    {
        void* x_rq_in = x_bf16;
        if (gu_inv != nullptr) {
            Guard t_x(make_nd(dim_x, 2, ACL_BF16, x_bf16));
            Guard t_inv(make_nd(dim_inv, 2, ACL_BF16, gu_inv));
            Guard t_xs(make_nd(dim_x, 2, ACL_BF16, sc->x_scaled));
            RUN_ACLNN(ws, stream,
                aclnnMulGetWorkspaceSize(t_x, t_inv, t_xs, &_ws_sz, &_exec),
                aclnnMul(ws.ptr, _ws_sz, _exec, stream));
            x_rq_in = sc->x_scaled;
        }
        Guard t_xin(make_nd(dim_x, 2, ACL_BF16, x_rq_in));
        Guard t_qx_pre(make_nd(dim_x, 2, ACL_FLOAT4_E2M1, sc->qx_pre));
        Guard t_sx_pre(make_nd(dim_sx_pre, 3, ACL_FLOAT8_E8M0, sc->sx_pre));
        RUN_ACLNN(ws, stream,
            aclnnRotateQuantGetWorkspaceSize(t_xin, t_h32, nullptr, -1, rmode, 0, 0.0, false,
                                             t_qx_pre, t_sx_pre, &_ws_sz, &_exec),
            aclnnRotateQuant(ws.ptr, _ws_sz, _exec, stream));
    }

    // ---- Stream B (aux, overlapped with RotateQuant!): Routing argsort + tok + probs_sorted + gl0 ----
    const int64_t dim_mc[1] = {mc};
    const int64_t dim_e[1] = {num_experts};
    Guard t_ids_in(make_nd(dim_mc, 1, ids_is_i64 ? ACL_INT64 : ACL_INT32, ids_ptr));
    Guard t_ids_f32(make_nd(dim_mc, 1, ACL_FLOAT, sc->ids_f32));
    Guard t_perm(make_nd(dim_mc, 1, ACL_INT64, sc->perm_i64));
    Guard t_tok(make_nd(dim_mc, 1, ACL_INT64, sc->tok_i64));
    Guard t_probs_s(make_nd(dim_mc, 1, ACL_FLOAT, sc->probs_sorted));
    Guard t_cnt(make_nd(dim_e, 1, ACL_INT64, sc->cnt_i64));
    Guard t_gl0(make_nd(dim_e, 1, ACL_INT64, sc->gl0_i64));

    RUN_ACLNN(ws_route, route_stream,
        aclnnCastGetWorkspaceSize(t_ids_in, ACL_FLOAT, t_ids_f32, &_ws_sz, &_exec),
        aclnnCast(ws_route.ptr, _ws_sz, _exec, route_stream));
    RUN_ACLNN(ws_route, route_stream,
        aclnnArgsortGetWorkspaceSize(t_ids_f32, 0, false, t_perm, &_ws_sz, &_exec),
        aclnnArgsort(ws_route.ptr, _ws_sz, _exec, route_stream));
    {
        aclScalar* s_ktop = aclCreateScalar(&k_top, ACL_INT64);
        RUN_ACLNN(ws_route, route_stream,
            aclnnFloorDividesGetWorkspaceSize(t_perm, s_ktop, t_tok, &_ws_sz, &_exec),
            aclnnFloorDivides(ws_route.ptr, _ws_sz, _exec, route_stream));
        aclDestroyScalar(s_ktop);
    }
    void* probs_f32_use = probs_ptr;
    if (!probs_is_f32) {
        Guard t_probs_bf(make_nd(dim_mc, 1, ACL_BF16, probs_ptr));
        Guard t_probs_f32(make_nd(dim_mc, 1, ACL_FLOAT, sc->probs_f32));
        RUN_ACLNN(ws_route, route_stream,
            aclnnCastGetWorkspaceSize(t_probs_bf, ACL_FLOAT, t_probs_f32, &_ws_sz, &_exec),
            aclnnCast(ws_route.ptr, _ws_sz, _exec, route_stream));
        probs_f32_use = sc->probs_f32;
    }
    {
        Guard t_probs_f32(make_nd(dim_mc, 1, ACL_FLOAT, probs_f32_use));
        RUN_ACLNN(ws_route, route_stream,
            aclnnIndexSelectGetWorkspaceSize(t_probs_f32, 0, t_perm, t_probs_s, &_ws_sz, &_exec),
            aclnnIndexSelect(ws_route.ptr, _ws_sz, _exec, route_stream));
    }
    void* ids_i64_use = ids_ptr;
    if (!ids_is_i64) {
        Guard t_ids_i64(make_nd(dim_mc, 1, ACL_INT64, sc->ids_i64));
        RUN_ACLNN(ws_route, route_stream,
            aclnnCastGetWorkspaceSize(t_ids_in, ACL_INT64, t_ids_i64, &_ws_sz, &_exec),
            aclnnCast(ws_route.ptr, _ws_sz, _exec, route_stream));
        ids_i64_use = sc->ids_i64;
    }
    {
        Guard t_ids_i64(make_nd(dim_mc, 1, ACL_INT64, ids_i64_use));
        RUN_ACLNN(ws_route, route_stream,
            aclnnBincountGetWorkspaceSize(t_ids_i64, nullptr, num_experts, t_cnt, &_ws_sz, &_exec),
            aclnnBincount(ws_route.ptr, _ws_sz, _exec, route_stream));
    }
    RUN_ACLNN(ws_route, route_stream,
        aclnnCumsumGetWorkspaceSize(t_cnt, 0, ACL_INT64, t_gl0, &_ws_sz, &_exec),
        aclnnCumsum(ws_route.ptr, _ws_sz, _exec, route_stream));

    if (use_aux) {
        aclrtRecordEvent(ctx.ev_route_done, route_stream);
        aclrtStreamWaitEvent(stream, ctx.ev_route_done);
    }

    // ---- 1b. Direct 64-bit vectorized dispatch gather ----
    {
        const int64_t dq_in[2] = {tc, 32};
        const int64_t dq_out[2] = {mc, 32};
        const int64_t ds_in[2] = {tc, 2};
        const int64_t ds_out[2] = {mc, 2};
        Guard t_qp(make_nd(dq_in, 2, ACL_INT64, sc->qx_pre));
        Guard t_q1(make_nd(dq_out, 2, ACL_INT64, sc->qx1));
        Guard t_sp(make_nd(ds_in, 2, ACL_INT64, sc->sx_pre));
        Guard t_s1(make_nd(ds_out, 2, ACL_INT64, sc->sx1));
        RUN_ACLNN(ws, stream,
            aclnnIndexSelectGetWorkspaceSize(t_qp, 0, t_tok, t_q1, &_ws_sz, &_exec),
            aclnnIndexSelect(ws.ptr, _ws_sz, _exec, stream));
        RUN_ACLNN(ws, stream,
            aclnnIndexSelectGetWorkspaceSize(t_sp, 0, t_tok, t_s1, &_ws_sz, &_exec),
            aclnnIndexSelect(ws.ptr, _ws_sz, _exec, stream));
    }

    // ---- 2. Native 4-bit Cube GMM1 ----
    const int64_t dim_qx1[2] = {mc, d_in};
    const int64_t dim_sx1[3] = {mc, d_in / 64, 2};
    const int64_t dim_gu_qw[3] = {num_experts, d_in, d_gu};
    const int64_t dim_gu_sw[4] = {num_experts, d_in / 64, d_gu, 2};
    const int64_t dim_y1[2] = {mc, d_gu};
    Guard t_y1(make_nd(dim_y1, 2, ACL_BF16, sc->y1));
    {
        aclTensor* x_arr[1] = { make_nd(dim_qx1, 2, ACL_FLOAT4_E2M1, sc->qx1) };
        aclTensor* w_arr[1] = { make_nd(dim_gu_qw, 3, ACL_FLOAT4_E2M1, gu_qw) };
        aclTensor* sw_arr[1] = { make_nd(dim_gu_sw, 4, ACL_FLOAT8_E8M0, gu_sw) };
        aclTensor* sx_arr[1] = { make_nd(dim_sx1, 3, ACL_FLOAT8_E8M0, sc->sx1) };
        aclTensor* out_arr[1] = { make_nd(dim_y1, 2, ACL_BF16, sc->y1) };
        ListGuard lx(aclCreateTensorList(x_arr, 1));
        ListGuard lw(aclCreateTensorList(w_arr, 1));
        ListGuard lsw(aclCreateTensorList(sw_arr, 1));
        ListGuard lsx(aclCreateTensorList(sx_arr, 1));
        ListGuard lout(aclCreateTensorList(out_arr, 1));
        RUN_ACLNN(ws, stream,
            aclnnGroupedMatmulV5GetWorkspaceSize(
                lx, lw, nullptr, lsw, nullptr, nullptr, nullptr, lsx,
                t_gl0, nullptr, nullptr, nullptr,
                3, 0, 0, 0, nullptr, lout, nullptr, nullptr, &_ws_sz, &_exec),
            aclnnGroupedMatmulV5(ws.ptr, _ws_sz, _exec, stream));
    }

    // ---- 3. ClippedSwiGLU ----
    const int64_t dim_hid[2] = {mc, d_mid};
    Guard t_hid(make_nd(dim_hid, 2, ACL_BF16, sc->hid));
    RUN_ACLNN(ws, stream,
        aclnnClippedSwigluGetWorkspaceSize(t_y1, nullptr, -1, 1.702, 7.0, 1.0, false, t_hid, &_ws_sz, &_exec),
        aclnnClippedSwiglu(ws.ptr, _ws_sz, _exec, stream));

    // ---- 4. Rotate + MXFP4 Quant on hid ----
    const int64_t dim_sx2[3] = {mc, d_mid / 64, 2};
    Guard t_qx2(make_nd(dim_hid, 2, ACL_FLOAT4_E2M1, sc->qx2));
    Guard t_sx2(make_nd(dim_sx2, 3, ACL_FLOAT8_E8M0, sc->sx2));
    RUN_ACLNN(ws, stream,
        aclnnRotateQuantGetWorkspaceSize(t_hid, t_h32, nullptr, -1, rmode, 0, 0.0, false,
                                         t_qx2, t_sx2, &_ws_sz, &_exec),
        aclnnRotateQuant(ws.ptr, _ws_sz, _exec, stream));

    // ---- 5. Fused GMM2 + Weighted Combine ----
    const int64_t dim_dn_qw[3] = {num_experts, d_mid, d_in};
    const int64_t dim_dn_sw[4] = {num_experts, d_mid / 64, d_in, 2};
    Guard t_dn_qw(make_nd(dim_dn_qw, 3, ACL_FLOAT4_E2M1, dn_qw));
    Guard t_dn_sw(make_nd(dim_dn_sw, 4, ACL_FLOAT8_E8M0, dn_sw));
    Guard t_out_f32(make_nd(dim_x, 2, ACL_FLOAT, sc->out_f32));
    RUN_ACLNN(ws, stream,
        aclnnGroupedMatmulFinalizeRoutingV3GetWorkspaceSize(
            t_qx2, t_dn_qw, t_dn_sw, nullptr, nullptr, nullptr, nullptr,
            t_sx2, t_gl0, nullptr, t_probs_s, t_tok,
            0, 0.0f, 0, false, false, 0, nullptr, t_out_f32, &_ws_sz, &_exec),
        aclnnGroupedMatmulFinalizeRoutingV3(ws.ptr, _ws_sz, _exec, stream));

    // ---- 6. Cast FP32 -> BF16 ----
    Guard t_out_bf16(make_nd(dim_x, 2, ACL_BF16, out_bf16));
    RUN_ACLNN(ws, stream,
        aclnnCastGetWorkspaceSize(t_out_f32, ACL_BF16, t_out_bf16, &_ws_sz, &_exec),
        aclnnCast(ws.ptr, _ws_sz, _exec, stream));

    return 0;
}

} // extern "C"
