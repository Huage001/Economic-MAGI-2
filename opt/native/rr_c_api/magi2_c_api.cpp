// Pure-C++ / Zero-PyTorch CANN ACL + Ascend C C-ABI Bridge for RedRoman W4A16 Rust Engine.
// Links ONLY librr_w4a16_aiv.a + CANN libascendcl/libopapi/libnnopbase.
#include <cstdint>
#include <string>
#include "acl/acl.h"
#include "acl/acl_rt.h"
#include "aclnn/aclnn_base.h"
#include "aclnn/acl_meta.h"
#include "aclnnop/aclnn_grouped_matmul_weight_nz.h"
#include "aclnnop/aclnn_clipped_swiglu.h"
#include "aclrtlaunch_rr_w4a16_unpack_nz.h"

static inline aclTensor* make_nd_tensor(
    const int64_t* dims, uint64_t ndim, aclDataType dtype, void* data
) {
    int64_t strides[4] = {1, 1, 1, 1};
    for (int i = (int)ndim - 2; i >= 0; --i) {
        strides[i] = strides[i + 1] * dims[i + 1];
    }
    return aclCreateTensor(dims, ndim, dtype, strides, 0, ACL_FORMAT_ND, dims, ndim, data);
}

static inline aclTensor* make_nz_3d_fp16_tensor(
    int64_t E, int64_t K, int64_t N, void* data
) {
    const int64_t view_dims[3] = {E, K, N};
    const int64_t strides[3] = {K * N, N, 1};
    const int64_t storage_dims[5] = {E, N / 16, K / 16, 16, 16};
    return aclCreateTensor(view_dims, 3, ACL_FLOAT16, strides, 0, ACL_FORMAT_FRACTAL_NZ, storage_dims, 5, data);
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
int32_t magi2_c_rr_unpack_fp16_nz(
    void* stream, uint32_t grid,
    void* q, void* scale_f16, void* out_nz_f16,
    uint32_t E, uint32_t N, uint32_t K
) {
    if (grid == 0) grid = (uint32_t)magi2_c_get_aiv_cores();
    const uint64_t total_tiles = (uint64_t)E * (uint64_t)(N / 16u) * (uint64_t)(K / 512u);
    if (total_tiles < (uint64_t)grid) grid = (uint32_t)total_tiles;
    if (grid == 0) return 0;
    uint32_t rc = ACLRT_LAUNCH_KERNEL(rr_w4a16_unpack_nz)(
        grid, (aclrtStream)stream, q, scale_f16, out_nz_f16, E, N, K
    );
    return (int32_t)rc;
}

__attribute__((visibility("default")))
int32_t magi2_c_aclnn_gmm_fp16_nz(
    void* stream, void* workspace, uint64_t workspace_cap, uint64_t* req_workspace,
    void* x_f16, void* w_nz_f16, void* group_list_i64, void* out_f16,
    int64_t M, int64_t E, int64_t K, int64_t N, int64_t group_list_type
) {
    if (M == 0) return 0;
    const int64_t x_dims[2] = {M, K};
    const int64_t gl_dims[1] = {E};
    const int64_t out_dims[2] = {M, N};

    aclTensor* tx = make_nd_tensor(x_dims, 2, ACL_FLOAT16, x_f16);
    aclTensor* tw = make_nz_3d_fp16_tensor(E, K, N, w_nz_f16);
    aclTensor* tgl = make_nd_tensor(gl_dims, 1, ACL_INT64, group_list_i64);
    aclTensor* tout = make_nd_tensor(out_dims, 2, ACL_FLOAT16, out_f16);

    const aclTensor* x_arr[1] = {tx};
    const aclTensor* w_arr[1] = {tw};
    const aclTensor* out_arr[1] = {tout};

    aclTensorList* lx = aclCreateTensorList(x_arr, 1);
    aclTensorList* lw = aclCreateTensorList(w_arr, 1);
    aclTensorList* lout = aclCreateTensorList(out_arr, 1);

    uint64_t ws_size = 0;
    aclOpExecutor* exec = nullptr;
    aclnnStatus st = aclnnGroupedMatmulWeightNzGetWorkspaceSize(
        lx, lw,
        nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
        tgl, nullptr, nullptr, nullptr,
        3, 0, group_list_type, 0, nullptr, 0,
        lout, nullptr, nullptr,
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
    aclDestroyTensorList(lx);
    aclDestroyTensorList(lw);
    aclDestroyTensorList(lout);
    aclDestroyTensor(tgl);
    return ret;
}

__attribute__((visibility("default")))
int32_t magi2_c_aclnn_clipped_swiglu_f16(
    void* stream, void* workspace, uint64_t workspace_cap, uint64_t* req_workspace,
    void* gu_f16, void* out_f16, int64_t M, int64_t D
) {
    if (M == 0) return 0;
    const int64_t in_dims[2] = {M, 2 * D};
    const int64_t out_dims[2] = {M, D};
    aclTensor* tx = make_nd_tensor(in_dims, 2, ACL_FLOAT16, gu_f16);
    aclTensor* tout = make_nd_tensor(out_dims, 2, ACL_FLOAT16, out_f16);

    uint64_t ws_size = 0;
    aclOpExecutor* exec = nullptr;
    aclnnStatus st = aclnnClippedSwigluGetWorkspaceSize(
        tx, nullptr, -1, 1.702, 7.0, 1.0, false, tout, &ws_size, &exec
    );
    if (req_workspace) *req_workspace = ws_size;
    int32_t ret = (int32_t)st;
    if (st == 0) {
        if (ws_size > workspace_cap) {
            ret = -2;
        } else {
            st = aclnnClippedSwiglu(ws_size > 0 ? workspace : nullptr, ws_size, exec, (aclrtStream)stream);
            ret = (int32_t)st;
        }
    }
    aclDestroyTensor(tx);
    aclDestroyTensor(tout);
    return ret;
}

} // extern "C"
