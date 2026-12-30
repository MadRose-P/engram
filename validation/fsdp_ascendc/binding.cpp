// Copyright 2026 Huawei Technologies Co., Ltd.
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

#include <ATen/ATen.h>
#include <c10/core/DeviceGuard.h>
#include <torch/library.h>
#include <torch_npu/csrc/core/npu/NPUStream.h>

extern "C" int launch_sinkhorn(int, int, void*, void*, void*, void*, void*, void*, void*, void*, int, float);

namespace {
using at::Tensor;
constexpr int width = 256;
enum Phase { Prepare, Balance, Writeback, Reduce };

void check(const Tensor& x, const Tensor& grad, at::ScalarType dtype, at::IntArrayRef shape) {
    TORCH_CHECK(x.device() == grad.device() && x.scalar_type() == dtype && x.is_contiguous() &&
                x.sizes().equals(shape), "Invalid SinkhornMomentum tensor, expected ", shape, " ", dtype);
}

void run(Phase phase, const Tensor& grad, Tensor momentum, int64_t cores,
         Tensor rows = {}, Tensor cols = {}, Tensor weight = {}, double step = 0) {
    TORCH_CHECK(grad.dim() == 2 && grad.size(0) > 0 && grad.size(0) < INT32_MAX - 65536 &&
                cores > 0 && cores <= 128, "Invalid SinkhornMomentum launch dimensions");
    auto n = grad.size(0);
    check(grad, grad, at::kBFloat16, {n, width});
    check(momentum, grad, at::kFloat, grad.sizes());
    if (phase != Prepare) {
        check(rows, grad, at::kFloat, {n});
        check(cols, grad, at::kFloat, {width});
    }
    if (phase == Writeback) {
        check(weight, grad, at::kFloat8_e4m3fn, grad.sizes());
    }
    c10::DeviceGuard guard(grad.device());
    auto stream = c10_npu::getCurrentNPUStream(grad.get_device()).stream();
    auto opts = grad.options().dtype(at::kFloat);
    auto norms = phase == Balance ? at::empty({n}, opts) : Tensor();
    auto partial = phase == Balance ? at::empty({cores, width}, opts) : Tensor();
    auto ptr = [](const Tensor& x) { return x.defined() ? x.data_ptr() : nullptr; };
    auto launch = [&](Phase p) {
        int code = launch_sinkhorn(p, cores, stream, ptr(grad), ptr(momentum), ptr(rows), ptr(cols),
                                   ptr(norms), ptr(partial), ptr(weight), n, step);
        TORCH_CHECK(!code, "SinkhornMomentum phase ", int(p), " failed: ", code);
    };
    if (phase == Prepare) {
        check(rows, grad, at::kFloat, {n});
        norms = rows;
    }
    launch(phase);
    if (phase == Balance) {
        launch(Reduce);
    }
}
}  // namespace

TORCH_LIBRARY_FRAGMENT(fsdp_turbo, m) {
    m.def("_sinkhorn_prepare(Tensor g, Tensor(a!) m, Tensor(b!) norms, int cores) -> ()");
    m.def("_sinkhorn_balance(Tensor g, Tensor m, Tensor(a!) r, Tensor(b!) c, int cores) -> ()");
    m.def("_sinkhorn_writeback(Tensor g, Tensor m, Tensor r, Tensor c, Tensor(a!) w, float step, int cores) -> ()");
}

TORCH_LIBRARY_IMPL(fsdp_turbo, PrivateUse1, m) {
    m.impl("_sinkhorn_prepare", [](Tensor g, Tensor m, Tensor norms, int64_t cores) {
        run(Prepare, g, m, cores, norms);
    });
    m.impl("_sinkhorn_balance", [](Tensor g, Tensor m, Tensor r, Tensor c, int64_t cores) {
        run(Balance, g, m, cores, r, c);
    });
    m.impl("_sinkhorn_writeback", [](Tensor g, Tensor m, Tensor r, Tensor c, Tensor w, double step, int64_t cores) {
        run(Writeback, g, m, cores, r, c, w, step);
    });
}
