// Same-stream asynchronous device guards. No host tensor readback.
#include <torch/extension.h>
#include <torch/library.h>
#include <torch_npu/csrc/core/npu/NPUStream.h>
#include <torch_npu/csrc/core/npu/NPUGuard.h>

extern "C" void oscar_status_guard_launch(
    void*, void*, void*, void*, void*, int64_t, int64_t, int64_t, int64_t);
extern "C" void oscar_status_guard_final_launch(
    void*, void*, void*, void*, void*, void*, int64_t, int64_t, int64_t, int64_t, int64_t);

namespace {
void CheckStatus(const at::Tensor& tensor, const c10::Device& device) {
    TORCH_CHECK(tensor.device().type() == c10::DeviceType::PrivateUse1 && tensor.device() == device,
                "status tensors must share NPU");
    TORCH_CHECK(tensor.scalar_type() == at::kInt && tensor.is_contiguous(),
                "status tensors must be contiguous int32");
}

void Guard(at::Tensor a, const at::Tensor& b, const at::Tensor& c, const at::Tensor& d) {
    const auto device = a.device();
    CheckStatus(a, device);
    CheckStatus(b, device);
    CheckStatus(c, device);
    CheckStatus(d, device);
    const c10_npu::OptionalNPUGuard guard(device);
    oscar_status_guard_launch(c10_npu::getCurrentNPUStream().stream(),
        a.data_ptr(), b.data_ptr(), c.data_ptr(), d.data_ptr(),
        a.numel(), b.numel(), c.numel(), d.numel());
}

void GuardFinal(at::Tensor a, const at::Tensor& b, const at::Tensor& c,
                const at::Tensor& d, at::Tensor e) {
    const auto device = a.device();
    CheckStatus(a, device);
    CheckStatus(b, device);
    CheckStatus(c, device);
    CheckStatus(d, device);
    CheckStatus(e, device);
    const c10_npu::OptionalNPUGuard guard(device);
    oscar_status_guard_final_launch(c10_npu::getCurrentNPUStream().stream(),
        a.data_ptr(), b.data_ptr(), c.data_ptr(), d.data_ptr(), e.data_ptr(),
        a.numel(), b.numel(), c.numel(), d.numel(), e.numel());
}
}
TORCH_LIBRARY_FRAGMENT(oscar_ascend_ops,m) {
    m.def("status_guard(Tensor(a!) attention_status, Tensor rotate_status, Tensor merge_status, Tensor store_status) -> ()");
    m.def("status_guard_final(Tensor(a!) attention_status, Tensor rotate_status, Tensor merge_status, "
          "Tensor store_status, Tensor(b!) final_status) -> ()");
}
TORCH_LIBRARY_IMPL(oscar_ascend_ops,PrivateUse1,m) {
    m.impl("status_guard", &Guard);
    m.impl("status_guard_final", &GuardFinal);
}
