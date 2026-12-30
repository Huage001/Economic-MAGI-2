#include <ATen/ATen.h>
#include <torch/library.h>
#include <tiling/platform/platform_ascendc.h>
#include "torch_npu/csrc/core/npu/NPUStream.h"
#include "torch_npu/csrc/framework/OpCommand.h"
#include "aclrtlaunch_vedafast_bf16_sparse.h"
#include "aclrtlaunch_vedafast_bf16_sparse_k256.h"
#include "aclrtlaunch_vedafast_bf16_sparse_lse.h"
#include "aclrtlaunch_vedafast_bf16_sparse_k256_lse.h"
#include "aclrtlaunch_vedafast_bf16_unified.h"
#include "aclrtlaunch_vedafast_bf16_unified_lse.h"
#include "aclrtlaunch_vedafast_int8_fp8_sparse.h"
#include "aclrtlaunch_vedafast_int8_fp8_sparse_lse.h"
#include "aclrtlaunch_vedafast_int8_fp8_unified.h"
#include "aclrtlaunch_vedafast_int8_fp8_unified_lse.h"
#include "aclrtlaunch_vedafast_proxy_bf16_lse_ps.h"
#include "aclrtlaunch_vedafast_window_proxy_bf16_lse_ps.h"

using T = at::Tensor;

static inline uint32_t get_aic_cores() {
    return platform_ascendc::PlatformAscendCManager::GetInstance()->GetCoreNumAic();
}

T bf16_sparse(const T &q, const T &k, const T &v, const T &ids, const T &cnt, const T &valid) {
    uint32_t nh = q.size(1), gqa = (uint32_t)(q.size(1) / k.size(1)), nq = q.size(2) / 128, nk = k.size(2) / 128;
    uint32_t stride = ids.size(2), qstride = q.stride(1);
    auto out = at::empty(q.sizes(), q.options());
    uint32_t grid = get_aic_cores();
    auto stream = c10_npu::getCurrentNPUStream().stream(false);
    void *qp = q.data_ptr(), *kp = k.data_ptr(), *vp = v.data_ptr();
    void *ip = ids.data_ptr(), *cp = cnt.data_ptr(), *lp = valid.data_ptr(), *op = out.data_ptr();
    auto call = [=]() -> int {
        auto rc = ACLRT_LAUNCH_KERNEL(vedafast_bf16_sparse)(grid, stream, qp, kp, vp, ip, cp, lp, op, nh, nq, nk, stride, qstride, gqa);
        TORCH_CHECK(rc == 0, "vedafast_bf16_sparse failed: ", rc);
        return 0;
    };
    at_npu::native::OpCommand::RunOpApi("vedafast_bf16_sparse", call);
    return out;
}

T bf16_sparse_k256(const T &q, const T &k, const T &v, const T &ids, const T &cnt, const T &valid) {
    uint32_t nh = q.size(1), gqa = (uint32_t)(q.size(1) / k.size(1)), nq = q.size(2) / 128, nk = k.size(2) / 128;
    uint32_t stride = ids.size(2), qstride = q.stride(1);
    auto out = at::empty(q.sizes(), q.options());
    uint32_t grid = get_aic_cores();
    auto stream = c10_npu::getCurrentNPUStream().stream(false);
    void *qp = q.data_ptr(), *kp = k.data_ptr(), *vp = v.data_ptr();
    void *ip = ids.data_ptr(), *cp = cnt.data_ptr(), *lp = valid.data_ptr(), *op = out.data_ptr();
    auto call = [=]() -> int {
        auto rc = ACLRT_LAUNCH_KERNEL(vedafast_bf16_sparse_k256)(grid, stream, qp, kp, vp, ip, cp, lp, op, nh, nq, nk, stride, qstride, gqa);
        TORCH_CHECK(rc == 0, "vedafast_bf16_sparse_k256 failed: ", rc);
        return 0;
    };
    at_npu::native::OpCommand::RunOpApi("vedafast_bf16_sparse_k256", call);
    return out;
}

std::tuple<T, T> bf16_sparse_lse(const T &q, const T &k, const T &v, const T &ids, const T &cnt, const T &valid) {
    uint32_t nh = q.size(1), gqa = (uint32_t)(q.size(1) / k.size(1)), nq = q.size(2) / 128, nk = k.size(2) / 128;
    uint32_t stride = ids.size(2), qstride = q.stride(1);
    auto out = at::empty(q.sizes(), q.options());
    auto lse = at::empty({1, (int64_t)nh, q.size(2)}, q.options().dtype(at::kFloat));
    uint32_t grid = get_aic_cores();
    auto stream = c10_npu::getCurrentNPUStream().stream(false);
    void *qp = q.data_ptr(), *kp = k.data_ptr(), *vp = v.data_ptr();
    void *ip = ids.data_ptr(), *cp = cnt.data_ptr(), *lp = valid.data_ptr(), *op = out.data_ptr(), *ep = lse.data_ptr();
    auto call = [=]() -> int {
        auto rc = ACLRT_LAUNCH_KERNEL(vedafast_bf16_sparse_lse)(grid, stream, qp, kp, vp, ip, cp, lp, op, ep, nh, nq, nk, stride, qstride, gqa);
        TORCH_CHECK(rc == 0, "vedafast_bf16_sparse_lse failed: ", rc);
        return 0;
    };
    at_npu::native::OpCommand::RunOpApi("vedafast_bf16_sparse_lse", call);
    return {out, lse};
}

std::tuple<T, T> bf16_sparse_k256_lse(const T &q, const T &k, const T &v, const T &ids, const T &cnt, const T &valid) {
    uint32_t nh = q.size(1), gqa = (uint32_t)(q.size(1) / k.size(1)), nq = q.size(2) / 128, nk = k.size(2) / 128;
    uint32_t stride = ids.size(2), qstride = q.stride(1);
    auto out = at::empty(q.sizes(), q.options());
    auto lse = at::empty({1, (int64_t)nh, q.size(2)}, q.options().dtype(at::kFloat));
    uint32_t grid = get_aic_cores();
    auto stream = c10_npu::getCurrentNPUStream().stream(false);
    void *qp = q.data_ptr(), *kp = k.data_ptr(), *vp = v.data_ptr();
    void *ip = ids.data_ptr(), *cp = cnt.data_ptr(), *lp = valid.data_ptr(), *op = out.data_ptr(), *ep = lse.data_ptr();
    auto call = [=]() -> int {
        auto rc = ACLRT_LAUNCH_KERNEL(vedafast_bf16_sparse_k256_lse)(grid, stream, qp, kp, vp, ip, cp, lp, op, ep, nh, nq, nk, stride, qstride, gqa);
        TORCH_CHECK(rc == 0, "vedafast_bf16_sparse_k256_lse failed: ", rc);
        return 0;
    };
    at_npu::native::OpCommand::RunOpApi("vedafast_bf16_sparse_k256_lse", call);
    return {out, lse};
}

T bf16_unified(const T &q, const T &k, const T &v, const T &ids, const T &cnt, const T &valid, const T &all_vc) {
    uint32_t nh = q.size(1), gqa = (uint32_t)(q.size(1) / k.size(1)), nv = ids.size(1), nk = k.size(2) / 128;
    uint32_t stride = ids.size(2), qstride = q.stride(1);
    auto out = at::empty(q.sizes(), q.options());
    uint32_t grid = get_aic_cores();
    auto stream = c10_npu::getCurrentNPUStream().stream(false);
    void *qp = q.data_ptr(), *kp = k.data_ptr(), *vp = v.data_ptr();
    void *ip = ids.data_ptr(), *cp = cnt.data_ptr(), *lp = valid.data_ptr(), *avp = all_vc.data_ptr(), *op = out.data_ptr();
    auto call = [=]() -> int {
        auto rc = ACLRT_LAUNCH_KERNEL(vedafast_bf16_unified)(grid, stream, qp, kp, vp, ip, cp, lp, avp, op, nh, nv, nk, stride, qstride, gqa);
        TORCH_CHECK(rc == 0, "vedafast_bf16_unified failed: ", rc);
        return 0;
    };
    at_npu::native::OpCommand::RunOpApi("vedafast_bf16_unified", call);
    return out;
}

std::tuple<T, T> bf16_unified_lse(const T &q, const T &k, const T &v, const T &ids, const T &cnt, const T &valid, const T &all_vc) {
    uint32_t nh = q.size(1), gqa = (uint32_t)(q.size(1) / k.size(1)), nv = ids.size(1), nk = k.size(2) / 128;
    uint32_t stride = ids.size(2), qstride = q.stride(1);
    auto out = at::empty(q.sizes(), q.options());
    auto lse = at::empty({1, (int64_t)nh, q.size(2)}, q.options().dtype(at::kFloat));
    uint32_t grid = get_aic_cores();
    auto stream = c10_npu::getCurrentNPUStream().stream(false);
    void *qp = q.data_ptr(), *kp = k.data_ptr(), *vp = v.data_ptr();
    void *ip = ids.data_ptr(), *cp = cnt.data_ptr(), *lp = valid.data_ptr(), *avp = all_vc.data_ptr();
    void *op = out.data_ptr(), *ep = lse.data_ptr();
    auto call = [=]() -> int {
        auto rc = ACLRT_LAUNCH_KERNEL(vedafast_bf16_unified_lse)(grid, stream, qp, kp, vp, ip, cp, lp, avp, op, ep, nh, nv, nk, stride, qstride, gqa);
        TORCH_CHECK(rc == 0, "vedafast_bf16_unified_lse failed: ", rc);
        return 0;
    };
    at_npu::native::OpCommand::RunOpApi("vedafast_bf16_unified_lse", call);
    return {out, lse};
}

T int8_fp8_sparse(const T &q, const T &k, const T &v, const T &qs, const T &ks, const T &vs,
                  const T &ids, const T &cnt, const T &valid) {
    uint32_t nh = q.size(1), gqa = (uint32_t)(q.size(1) / k.size(1)), nq = q.size(2) / 128, nk = k.size(2) / 128;
    uint32_t stride = ids.size(2), qstride = q.stride(1);
    auto out = at::empty(q.sizes(), q.options().dtype(at::kBFloat16));
    uint32_t grid = get_aic_cores();
    auto stream = c10_npu::getCurrentNPUStream().stream(false);
    void *qp = q.data_ptr(), *kp = k.data_ptr(), *vp = v.data_ptr();
    void *qsp = qs.data_ptr(), *ksp = ks.data_ptr(), *vsp = vs.data_ptr();
    void *ip = ids.data_ptr(), *cp = cnt.data_ptr(), *lp = valid.data_ptr(), *op = out.data_ptr();
    auto call = [=]() -> int {
        auto rc = ACLRT_LAUNCH_KERNEL(vedafast_int8_fp8_sparse)(
            grid, stream, qp, kp, vp, qsp, ksp, vsp, ip, cp, lp, op, nh, nq, nk, stride, qstride, gqa);
        TORCH_CHECK(rc == 0, "vedafast_int8_fp8_sparse failed: ", rc);
        return 0;
    };
    at_npu::native::OpCommand::RunOpApi("vedafast_int8_fp8_sparse", call);
    return out;
}

std::tuple<T, T> int8_fp8_sparse_lse(const T &q, const T &k, const T &v, const T &qs, const T &ks, const T &vs,
                                     const T &ids, const T &cnt, const T &valid) {
    uint32_t nh = q.size(1), gqa = (uint32_t)(q.size(1) / k.size(1)), nq = q.size(2) / 128, nk = k.size(2) / 128;
    uint32_t stride = ids.size(2), qstride = q.stride(1);
    auto out = at::empty(q.sizes(), q.options().dtype(at::kBFloat16));
    auto lse = at::empty({1, (int64_t)nh, q.size(2)}, q.options().dtype(at::kFloat));
    uint32_t grid = get_aic_cores();
    auto stream = c10_npu::getCurrentNPUStream().stream(false);
    void *qp = q.data_ptr(), *kp = k.data_ptr(), *vp = v.data_ptr();
    void *qsp = qs.data_ptr(), *ksp = ks.data_ptr(), *vsp = vs.data_ptr();
    void *ip = ids.data_ptr(), *cp = cnt.data_ptr(), *lp = valid.data_ptr(), *op = out.data_ptr(), *ep = lse.data_ptr();
    auto call = [=]() -> int {
        auto rc = ACLRT_LAUNCH_KERNEL(vedafast_int8_fp8_sparse_lse)(
            grid, stream, qp, kp, vp, qsp, ksp, vsp, ip, cp, lp, op, ep, nh, nq, nk, stride, qstride, gqa);
        TORCH_CHECK(rc == 0, "vedafast_int8_fp8_sparse_lse failed: ", rc);
        return 0;
    };
    at_npu::native::OpCommand::RunOpApi("vedafast_int8_fp8_sparse_lse", call);
    return {out, lse};
}

T int8_fp8_unified(const T &q, const T &k, const T &v, const T &qs, const T &ks, const T &vs,
                   const T &ids, const T &cnt, const T &valid, const T &all_vc) {
    uint32_t nh = q.size(1), gqa = (uint32_t)(q.size(1) / k.size(1)), nv = ids.size(1), nk = k.size(2) / 128;
    uint32_t stride = ids.size(2), qstride = q.stride(1);
    auto out = at::empty(q.sizes(), q.options().dtype(at::kBFloat16));
    uint32_t grid = get_aic_cores();
    auto stream = c10_npu::getCurrentNPUStream().stream(false);
    void *qp = q.data_ptr(), *kp = k.data_ptr(), *vp = v.data_ptr();
    void *qsp = qs.data_ptr(), *ksp = ks.data_ptr(), *vsp = vs.data_ptr();
    void *ip = ids.data_ptr(), *cp = cnt.data_ptr(), *lp = valid.data_ptr(), *avp = all_vc.data_ptr(), *op = out.data_ptr();
    auto call = [=]() -> int {
        auto rc = ACLRT_LAUNCH_KERNEL(vedafast_int8_fp8_unified)(
            grid, stream, qp, kp, vp, qsp, ksp, vsp, ip, cp, lp, avp, op, nh, nv, nk, stride, qstride, gqa);
        TORCH_CHECK(rc == 0, "vedafast_int8_fp8_unified failed: ", rc);
        return 0;
    };
    at_npu::native::OpCommand::RunOpApi("vedafast_int8_fp8_unified", call);
    return out;
}

std::tuple<T, T> int8_fp8_unified_lse(const T &q, const T &k, const T &v, const T &qs, const T &ks, const T &vs,
                                      const T &ids, const T &cnt, const T &valid, const T &all_vc) {
    uint32_t nh = q.size(1), gqa = (uint32_t)(q.size(1) / k.size(1)), nv = ids.size(1), nk = k.size(2) / 128;
    uint32_t stride = ids.size(2), qstride = q.stride(1);
    auto out = at::empty(q.sizes(), q.options().dtype(at::kBFloat16));
    auto lse = at::empty({1, (int64_t)nh, q.size(2)}, q.options().dtype(at::kFloat));
    uint32_t grid = get_aic_cores();
    auto stream = c10_npu::getCurrentNPUStream().stream(false);
    void *qp = q.data_ptr(), *kp = k.data_ptr(), *vp = v.data_ptr();
    void *qsp = qs.data_ptr(), *ksp = ks.data_ptr(), *vsp = vs.data_ptr();
    void *ip = ids.data_ptr(), *cp = cnt.data_ptr(), *lp = valid.data_ptr(), *avp = all_vc.data_ptr();
    void *op = out.data_ptr(), *ep = lse.data_ptr();
    auto call = [=]() -> int {
        auto rc = ACLRT_LAUNCH_KERNEL(vedafast_int8_fp8_unified_lse)(
            grid, stream, qp, kp, vp, qsp, ksp, vsp, ip, cp, lp, avp, op, ep, nh, nv, nk, stride, qstride, gqa);
        TORCH_CHECK(rc == 0, "vedafast_int8_fp8_unified_lse failed: ", rc);
        return 0;
    };
    at_npu::native::OpCommand::RunOpApi("vedafast_int8_fp8_unified_lse", call);
    return {out, lse};
}

void proxy_bf16_lse_ps(const T &q, const T &ak, const T &av, const T &bias, const T &dense_idx,
                       T out, const T &lse, int64_t n_vid, int64_t kv_seqlen) {
    uint32_t nh = out.size(1);
    uint32_t nq = (uint32_t)n_vid;
    uint32_t q_seq_stride = q.size(2);
    uint32_t o_seq_stride = out.size(2);
    uint32_t kv_aligned = ak.size(1);
    uint32_t bias_stride = bias.size(2);
    uint32_t grid = get_aic_cores();
    auto stream = c10_npu::getCurrentNPUStream().stream(false);
    void *qp = q.data_ptr(), *kp = ak.data_ptr(), *vp = av.data_ptr();
    void *bp = bias.data_ptr(), *dp = dense_idx.data_ptr(), *op = out.data_ptr(), *ep = lse.data_ptr();
    uint32_t kv_len = (uint32_t)kv_seqlen;
    uint32_t gqa = (uint32_t)(nh / ak.size(0));
    auto call = [=]() -> int {
        auto rc = ACLRT_LAUNCH_KERNEL(vedafast_proxy_bf16_lse_ps)(
            grid, stream, qp, kp, vp, bp, dp, op, ep,
            nh, nq, q_seq_stride, o_seq_stride, kv_len, kv_aligned, bias_stride, gqa);
        TORCH_CHECK(rc == 0, "vedafast_proxy_bf16_lse_ps failed: ", rc);
        return 0;
    };
    at_npu::native::OpCommand::RunOpApi("vedafast_proxy_bf16_lse_ps", call);
}


void window_proxy_bf16_lse_ps(const T &q, const T &ak, const T &av, const T &bias,
                              const T &chunk_ids, const T &chunk_cnt,
                              T out, const T &lse, int64_t n_vid, int64_t kv_seqlen) {
    uint32_t nh = out.size(1);
    uint32_t nq = (uint32_t)n_vid;
    uint32_t q_seq_stride = q.size(2);
    uint32_t o_seq_stride = out.size(2);
    uint32_t kv_aligned = ak.size(1);
    uint32_t bias_stride = bias.size(2);
    uint32_t max_chunks = chunk_ids.size(1);
    uint32_t grid = get_aic_cores();
    auto stream = c10_npu::getCurrentNPUStream().stream(false);
    void *qp = q.data_ptr(), *kp = ak.data_ptr(), *vp = av.data_ptr();
    void *bp = bias.data_ptr(), *cidp = chunk_ids.data_ptr(), *ccntp = chunk_cnt.data_ptr();
    void *op = out.data_ptr(), *ep = lse.data_ptr();
    uint32_t kv_len = (uint32_t)kv_seqlen;
    auto call = [=]() -> int {
        auto rc = ACLRT_LAUNCH_KERNEL(vedafast_window_proxy_bf16_lse_ps)(
            grid, stream, qp, kp, vp, bp, cidp, ccntp, op, ep,
            nh, nq, q_seq_stride, o_seq_stride, kv_len, kv_aligned, bias_stride, max_chunks);
        TORCH_CHECK(rc == 0, "vedafast_window_proxy_bf16_lse_ps failed: ", rc);
        return 0;
    };
    at_npu::native::OpCommand::RunOpApi("vedafast_window_proxy_bf16_lse_ps", call);
}

TORCH_LIBRARY(vedafast_magi2, m) {
    m.def("bf16_sparse(Tensor q, Tensor k, Tensor v, Tensor ids, Tensor cnt, Tensor valid) -> Tensor");
    m.def("bf16_sparse_k256(Tensor q, Tensor k, Tensor v, Tensor ids, Tensor cnt, Tensor valid) -> Tensor");
    m.def("bf16_sparse_lse(Tensor q, Tensor k, Tensor v, Tensor ids, Tensor cnt, Tensor valid) -> (Tensor, Tensor)");
    m.def("bf16_sparse_k256_lse(Tensor q, Tensor k, Tensor v, Tensor ids, Tensor cnt, Tensor valid) -> (Tensor, Tensor)");
    m.def("bf16_unified(Tensor q, Tensor k, Tensor v, Tensor ids, Tensor cnt, Tensor valid, Tensor all_vc) -> Tensor");
    m.def("bf16_unified_lse(Tensor q, Tensor k, Tensor v, Tensor ids, Tensor cnt, Tensor valid, Tensor all_vc) -> (Tensor, Tensor)");
    m.def("int8_fp8_sparse(Tensor q, Tensor k, Tensor v, Tensor qs, Tensor ks, Tensor vs, Tensor ids, Tensor cnt, Tensor valid) -> Tensor");
    m.def("int8_fp8_sparse_lse(Tensor q, Tensor k, Tensor v, Tensor qs, Tensor ks, Tensor vs, Tensor ids, Tensor cnt, Tensor valid) -> (Tensor, Tensor)");
    m.def("int8_fp8_unified(Tensor q, Tensor k, Tensor v, Tensor qs, Tensor ks, Tensor vs, Tensor ids, Tensor cnt, Tensor valid, Tensor all_vc) -> Tensor");
    m.def("int8_fp8_unified_lse(Tensor q, Tensor k, Tensor v, Tensor qs, Tensor ks, Tensor vs, Tensor ids, Tensor cnt, Tensor valid, Tensor all_vc) -> (Tensor, Tensor)");
    m.def("proxy_bf16_lse_ps(Tensor q, Tensor ak, Tensor av, Tensor bias, Tensor dense_idx, Tensor(a!) out, Tensor lse, int n_vid, int kv_seqlen) -> ()");
    m.def("window_proxy_bf16_lse_ps(Tensor q, Tensor ak, Tensor av, Tensor bias, Tensor chunk_ids, Tensor chunk_cnt, Tensor(a!) out, Tensor lse, int n_vid, int kv_seqlen) -> ()");
}

TORCH_LIBRARY_IMPL(vedafast_magi2, PrivateUse1, m) {
    m.impl("bf16_sparse", TORCH_FN(bf16_sparse));
    m.impl("bf16_sparse_k256", TORCH_FN(bf16_sparse_k256));
    m.impl("bf16_sparse_lse", TORCH_FN(bf16_sparse_lse));
    m.impl("bf16_sparse_k256_lse", TORCH_FN(bf16_sparse_k256_lse));
    m.impl("bf16_unified", TORCH_FN(bf16_unified));
    m.impl("bf16_unified_lse", TORCH_FN(bf16_unified_lse));
    m.impl("int8_fp8_sparse", TORCH_FN(int8_fp8_sparse));
    m.impl("int8_fp8_sparse_lse", TORCH_FN(int8_fp8_sparse_lse));
    m.impl("int8_fp8_unified", TORCH_FN(int8_fp8_unified));
    m.impl("int8_fp8_unified_lse", TORCH_FN(int8_fp8_unified_lse));
    m.impl("proxy_bf16_lse_ps", TORCH_FN(proxy_bf16_lse_ps));
    m.impl("window_proxy_bf16_lse_ps", TORCH_FN(window_proxy_bf16_lse_ps));
}
