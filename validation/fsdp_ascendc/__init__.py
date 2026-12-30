# Copyright 2026 Huawei Technologies Co., Ltd.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import torch

from fsdp_turbo.ops.registry import register_op
from fsdp_turbo.ops.sinkhorn_momentum._balance import _balance


@register_op("sinkhorn_momentum", "ascendc", devices=("npu",))
def sinkhorn_momentum_ascendc(weight, momentum, grad, step, global_rows, group):
    """Run local SIMD kernels on the current stream, reducing statistics over VP."""
    from .build import load_extension

    load_extension()
    kernels = torch.ops.fsdp_turbo
    cores = torch.accelerator.get_device_properties(grad.device).cube_core_num * 2
    lengths = momentum.new_empty(len(grad))
    if len(grad):
        kernels._sinkhorn_prepare(grad, momentum, lengths, cores)

    def update_rows(rows, cols):
        sums = cols.clone()
        kernels._sinkhorn_balance(grad, momentum, rows, sums, cores)
        return sums

    rows, cols, keep = _balance(lengths, global_rows, group, update_rows)
    if len(grad):
        kernels._sinkhorn_writeback(grad, momentum, rows, cols, weight, -step, cores)
    return keep
