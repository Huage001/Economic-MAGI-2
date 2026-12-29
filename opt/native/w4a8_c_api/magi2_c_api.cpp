#include <string>
// Pure-C++ / Zero-PyTorch CANN ACL + Ascend C C-ABI Bridge for MAGI-2 Rust Engine.
// Links ONLY libw4a8_aiv.a + libw4a8_fused_aiv.a + CANN libascendcl/libopapi/libnnopbase.
#include <cstdint>
#include <cstdio>
#include <algorithm>
#include "acl/acl.h"
#include "acl/acl_rt.h"
#include "aclnn/aclnn_base.h"
#include "aclnn/acl_meta.h"
#include "aclnnop/aclnn_grouped_matmul_weight_nz.h"
#include "aclnnop/aclnn_quant_matmul_v4.h"
#include "aclnnop/aclnn_dynamic_quant.h"
#include "aclrtlaunch_w4a8_unpack_transpose.h"
#include "aclrtlaunch_w4a8_fused_convrot_quant.h"

static inline aclTensor* make_nd_tensor(
    const int64_t* dims, uint64_t ndim, aclDataType dtype, void* data
) {
    int64_t strides[4] = {1, 1, 1, 1};
    for (int i = (int)ndim - 2; i >= 0; --i) {
        strides[i] = strides[i + 1] * dims[i + 1];
    }
    return aclCreateTensor(dims, ndim, dtype, strides, 0, ACL_FORMAT_ND, dims, ndim, data);
}

static inline aclTensor* make_nz_3d_int8_tensor(
    int64_t E, int64_t K, int64_t N, void* data
) {
    const int64_t view_dims[3] = {E, K, N};
    const int64_t strides[3] = {K * N, N, 1};
    const int64_t storage_dims[5] = {E, N / 32, K / 16, 16, 32};
    return aclCreateTensor(view_dims, 3, ACL_INT8, strides, 0, ACL_FORMAT_FRACTAL_NZ, storage_dims, 5, data);
}

static inline aclTensor* make_nz_2d_int8_tensor(
    int64_t K, int64_t N, void* data
) {
    const int64_t view_dims[2] = {K, N};
    const int64_t strides[2] = {N, 1};
    const int64_t storage_dims[4] = {N / 32, K / 16, 16, 32};
    return aclCreateTensor(view_dims, 2, ACL_INT8, strides, 0, ACL_FORMAT_FRACTAL_NZ, storage_dims, 4, data);
}

extern "C" {

__attribute__((visibility("default")))
int32_t magi2_c_get_aiv_cores(void) {
    const char* soc = aclrtGetSocName();
    if (soc) {
        std::string ss(soc);
        if (ss.find("910B1") != std::string::npos || ss.find("910B2") != std::string::npos) return 48;
    }
    return 40;
}

__attribute__((visibility("default")))
int32_t magi2_c_unpack_nz(
    void* stream, uint32_t grid,
    void* q, void* s_rel, void* codebook, void* fp8_lut, void* out,
    uint32_t E, uint32_t N, uint32_t K, uint32_t mode
) {
    if (grid == 0) grid = (uint32_t)magi2_c_get_aiv_cores();
    const uint64_t total_tiles = (uint64_t)E * (uint64_t)(N / 64u) * (uint64_t)(K / 512u);
    if (total_tiles < (uint64_t)grid) grid = (uint32_t)total_tiles;
    if (grid == 0) return 0;
    uint32_t rc = ACLRT_LAUNCH_KERNEL(w4a8_unpack_transpose)(
        grid, (aclrtStream)stream, q, s_rel, codebook, fp8_lut, out, E, N, K, mode
    );
    return (int32_t)rc;
}

__attribute__((visibility("default")))
int32_t magi2_c_fused_swiglu_convrot_quant(
    void* stream, uint32_t grid,
    void* x, void* q_out, void* s_out,
    uint32_t M, uint32_t D, uint32_t mode
) {
    if (M == 0) return 0;
    if (grid == 0) grid = (uint32_t)magi2_c_get_aiv_cores();
    const uint32_t rows_per_tile = std::min<uint32_t>(32u, 16384u / D);
    const uint32_t total_tiles = (M + rows_per_tile - 1u) / rows_per_tile;
    if (total_tiles < grid) grid = total_tiles;
    if (grid == 0) return 0;
    uint32_t rc = ACLRT_LAUNCH_KERNEL(w4a8_fused_convrot_quant)(
        grid, (aclrtStream)stream, x, q_out, s_out, M, D, mode
    );
    return (int32_t)rc;
}

__attribute__((visibility("default")))
int32_t magi2_c_aclnn_dynamic_quant(
    void* stream, void* workspace, uint64_t workspace_cap, uint64_t* req_workspace,
    void* x_bf16, void* q_int8, void* s_f32,
    int64_t M, int64_t K
) {
    if (M == 0) return 0;
    const int64_t x_dims[2] = {M, K};
    const int64_t s_dims[1] = {M};
    aclTensor* tx = make_nd_tensor(x_dims, 2, ACL_BF16, x_bf16);
    aclTensor* tq = make_nd_tensor(x_dims, 2, ACL_INT8, q_int8);
    aclTensor* ts = make_nd_tensor(s_dims, 1, ACL_FLOAT, s_f32);

    uint64_t ws_size = 0;
    aclOpExecutor* exec = nullptr;
    aclnnStatus st = aclnnDynamicQuantGetWorkspaceSize(tx, nullptr, tq, ts, &ws_size, &exec);
    if (req_workspace) *req_workspace = ws_size;
    int32_t ret = (int32_t)st;
    if (st == 0) {
        if (ws_size > workspace_cap) {
            ret = -2; // caller should enlarge workspace
        } else {
            st = aclnnDynamicQuant(ws_size > 0 ? workspace : nullptr, ws_size, exec, (aclrtStream)stream);
            ret = (int32_t)st;
        }
    }
    aclDestroyTensor(tx);
    aclDestroyTensor(tq);
    aclDestroyTensor(ts);
    return ret;
}

__attribute__((visibility("default")))
int32_t magi2_c_aclnn_gmm_weight_nz(
    void* stream, void* workspace, uint64_t workspace_cap, uint64_t* req_workspace,
    void* x_int8, void* w_nz_int8, void* w_scale_f32, void* x_scale_f32, void* group_ends_i64, void* out_bf16,
    int64_t M, int64_t E, int64_t K, int64_t N, int64_t group_list_type
) {
    if (M == 0) return 0;
    const int64_t x_dims[2] = {M, K};
    const int64_t ws_dims[2] = {E, N};
    const int64_t xs_dims[1] = {M};
    const int64_t gl_dims[1] = {E};
    const int64_t out_dims[2] = {M, N};

    aclTensor* tx = make_nd_tensor(x_dims, 2, ACL_INT8, x_int8);
    aclTensor* tw = make_nz_3d_int8_tensor(E, K, N, w_nz_int8);
    aclTensor* tws = make_nd_tensor(ws_dims, 2, ACL_BF16, w_scale_f32);
    aclTensor* txs = make_nd_tensor(xs_dims, 1, ACL_FLOAT, x_scale_f32);
    aclTensor* tgl = make_nd_tensor(gl_dims, 1, ACL_INT64, group_ends_i64);
    aclTensor* tout = make_nd_tensor(out_dims, 2, ACL_BF16, out_bf16);

    const aclTensor* x_arr[1] = {tx};
    const aclTensor* w_arr[1] = {tw};
    const aclTensor* ws_arr[1] = {tws};
    const aclTensor* xs_arr[1] = {txs};
    const aclTensor* out_arr[1] = {tout};

    aclTensorList* lx = aclCreateTensorList(x_arr, 1);
    aclTensorList* lw = aclCreateTensorList(w_arr, 1);
    aclTensorList* lws = aclCreateTensorList(ws_arr, 1);
    aclTensorList* lxs = aclCreateTensorList(xs_arr, 1);
    aclTensorList* lout = aclCreateTensorList(out_arr, 1);

    uint64_t ws_size = 0;
    aclOpExecutor* exec = nullptr;
    aclnnStatus st = aclnnGroupedMatmulWeightNzGetWorkspaceSize(
        lx, lw,
        nullptr, // biasOptional
        lws,     // scaleOptional
        nullptr, // offsetOptional
        nullptr, // antiquantScaleOptional
        nullptr, // antiquantOffsetOptional
        lxs,     // perTokenScaleOptional
        tgl,     // groupListOptional
        nullptr, // activationInputOptional
        nullptr, // activationQuantScaleOptional
        nullptr, // activationQuantOffsetOptional
        3,       // splitItem = 3 (single input, single output)
        0,       // groupType = 0 (group along M axis)
        group_list_type, // 0 = cumsum ends, 1 = counts
        0,       // actType = 0 (none)
        nullptr, // tuningConfigOptional
        0,       // quantGroupSize = 0
        lout,    // out
        nullptr, // activationFeatureOutOptional
        nullptr, // dynQuantScaleOutOptional
        &ws_size, &exec
    );
    if (req_workspace) *req_workspace = ws_size;
    int32_t ret = (int32_t)st;
    if (st == 0) {
        if (ws_size > workspace_cap) {
            ret = -2;
        } else {
            st = aclnnGroupedMatmulWeightNz(ws_size > 0 ? workspace : nullptr, ws_size, exec, (aclrtStream)stream);
            ret = (int32_t)st;
        }
    }

    // aclDestroyTensorList destroys the list AND its contained tensors
    aclDestroyTensorList(lx);
    aclDestroyTensorList(lw);
    aclDestroyTensorList(lws);
    aclDestroyTensorList(lxs);
    aclDestroyTensorList(lout);
    aclDestroyTensor(tgl);
    return ret;
}

__attribute__((visibility("default")))
int32_t magi2_c_aclnn_quant_matmul_nz(
    void* stream, void* workspace, uint64_t workspace_cap, uint64_t* req_workspace,
    void* x_int8, void* w_nz_int8, void* w_scale_f32, void* x_scale_f32, void* out_bf16,
    int64_t M, int64_t K, int64_t N
) {
    if (M == 0) return 0;
    const int64_t x_dims[2] = {M, K};
    const int64_t ws_dims[1] = {N};
    const int64_t xs_dims[1] = {M};
    const int64_t out_dims[2] = {M, N};

    aclTensor* tx = make_nd_tensor(x_dims, 2, ACL_INT8, x_int8);
    aclTensor* tw = make_nz_2d_int8_tensor(K, N, w_nz_int8);
    aclTensor* tws = make_nd_tensor(ws_dims, 1, ACL_BF16, w_scale_f32);
    aclTensor* txs = make_nd_tensor(xs_dims, 1, ACL_FLOAT, x_scale_f32);
    aclTensor* tout = make_nd_tensor(out_dims, 2, ACL_BF16, out_bf16);

    uint64_t ws_size = 0;
    aclOpExecutor* exec = nullptr;
    aclnnStatus st = aclnnQuantMatmulV4GetWorkspaceSize(
        tx, tw, tws, nullptr, txs, nullptr, false, false, tout, &ws_size, &exec
    );
    if (req_workspace) *req_workspace = ws_size;
    int32_t ret = (int32_t)st;
    if (st == 0) {
        if (ws_size > workspace_cap) {
            ret = -2;
        } else {
            st = aclnnQuantMatmulV4(ws_size > 0 ? workspace : nullptr, ws_size, exec, (aclrtStream)stream);
            ret = (int32_t)st;
        }
    }
    aclDestroyTensor(tx);
    aclDestroyTensor(tw);
    aclDestroyTensor(tws);
    aclDestroyTensor(txs);
    aclDestroyTensor(tout);
    return ret;
}

} // extern "C"
