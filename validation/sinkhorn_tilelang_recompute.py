"""Recompute Nesterov directions in the Ascend row normalization kernel.

Derived from DeepSeek TileKernels at 370fc7fcc09a6f7ea04679ee65c9a9f3b50f4a18.

MIT License

Copyright (c) 2026 DeepSeek

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
"""

import tilelang
from tilelang.ascend import language as T
from tilelang.ascend.language import simd as S


@tilelang.jit
def get_recompute_step_kernel(
    head_dim: int,
    eps: float,
    beta: float,
    num_vec_cores: int,
    transfer_rows: int = 1,
):
    vec_size = 64
    num_accs = 4 if head_dim % 256 == 0 else 2
    assert head_dim % (vec_size * num_accs) == 0
    num_rows = T.dynamic('num_rows')
    num_chunks = head_dim // vec_size
    num_stages = 4
    batch_size = 256
    if transfer_rows not in (1, 2, 4, 8, 16, 32):
        raise ValueError("transfer_rows must be one of 1, 2, 4, 8, 16, 32")

    @T.prim_func
    def recompute_step_kernel(
        gradient: T.Tensor[(num_rows, head_dim), T.bfloat16],
        momentum: T.Tensor[(num_rows, head_dim), T.float32],
        row_scale: T.Tensor[(num_rows,), T.float32],
        col_scale: T.Tensor[(head_dim,), T.float32],
        row_norm: T.Tensor[(num_rows,), T.float32],
        col_sumsq_partial: T.Tensor[(num_vec_cores, head_dim), T.float32],
    ):
        with T.Kernel(num_vec_cores) as core_id:
            col_scale_ub = T.alloc_shared((head_dim,), T.float32)
            col_sumsq_ub = T.alloc_shared((head_dim,), T.float32)
            grad_ub = T.alloc_shared((transfer_rows, head_dim), T.bfloat16)
            momentum_ub = T.alloc_shared((transfer_rows, head_dim), T.float32)
            matrix_ub = T.alloc_shared((head_dim,), T.float32)
            row_stats_batch_ub = T.alloc_shared((2, batch_size), T.float32)
            T.annotate_buffer_versions(
                {
                    grad_ub: num_stages,
                    momentum_ub: num_stages,
                    matrix_ub: num_stages,
                    row_stats_batch_ub: num_stages,
                }
            )

            T.copy(col_scale, col_scale_ub)
            with T.SimdVF():
                T.clear(col_sumsq_ub)

            num_batches = T.ceildiv(num_rows, batch_size)
            for batch_id in T.Persistent([num_batches], num_vec_cores, core_id, group_size=1, num_stages=num_stages):
                row_start = batch_id * batch_size
                batch_rows = T.min(batch_size, num_rows - row_start)
                T.copy(row_scale[row_start : row_start + batch_rows], row_stats_batch_ub[0, :batch_rows])
                for chunk_id in T.serial(T.ceildiv(batch_rows, transfer_rows)):
                    first = chunk_id * transfer_rows
                    count = T.min(transfer_rows, batch_rows - first)
                    row = row_start + first
                    T.copy(gradient[row : row + count, :], grad_ub[:count, :])
                    T.copy(momentum[row : row + count, :], momentum_ub[:count, :])

                    for inner in T.serial(count):
                        output_slot = first + inner
                        with T.SimdVF():
                            zero = S.vdup(0.0, T.float32)
                            one = S.vdup(1.0, T.float32)
                            accum = S.alloc_local((num_accs,), T.float32)
                            for acc_id in T.unroll(num_accs, explicit=True):
                                accum[acc_id] = zero

                            scale = S.vld(row_stats_batch_ub[0, output_slot], dist='BRC_B32')
                            direction = S.alloc_var(T.float32)
                            for chunk_group in T.serial(num_chunks // num_accs):
                                for acc_id in T.unroll(num_accs, explicit=True):
                                    chunk = chunk_group * num_accs + acc_id
                                    offset = chunk * vec_size
                                    grad = S.vcvt(S.vld(grad_ub[inner, offset], dist='UNPK_B16'), T.float32, part=0)
                                    direction = S.vmuls(grad, 1.0 - beta)
                                    S.vaxpy(direction, S.vld(momentum_ub[inner, offset]), beta)
                                    base = S.vmul(S.vmul(scale, direction), S.vld(col_scale_ub[offset]))
                                    S.vmula(accum[acc_id], base, base)
                                    S.vsts(matrix_ub[offset], base)

                            if num_accs == 4:
                                for acc_id in T.unroll(2, explicit=True):
                                    accum[acc_id] = S.vadd(accum[acc_id], accum[acc_id + 2])
                            accum[0] = S.vadd(accum[0], accum[1])

                            norm = S.vsqrt(S.vcadd(accum[0]))
                            inv_norm = S.vdiv(one, S.vadds(norm, eps))
                            normalized_scale = S.vmul(scale, inv_norm)
                            inv_norm_vec = S.vdupv(inv_norm)
                            S.vsts(row_stats_batch_ub[1, output_slot], norm, dist='ONEPT_B32')
                            S.vsts(row_stats_batch_ub[0, output_slot], normalized_scale, dist='ONEPT_B32')

                            S.mem_bar('VST_VLD')
                            col_acc = S.alloc_var(T.float32)
                            normalized_base = S.alloc_var(T.float32)
                            for chunk in T.serial(num_chunks):
                                offset = chunk * vec_size
                                col_acc = S.vld(col_sumsq_ub[offset])
                                normalized_base = S.vmul(S.vld(matrix_ub[offset]), inv_norm_vec)
                                S.vmula(col_acc, normalized_base, normalized_base)
                                S.vsts(col_sumsq_ub[offset], col_acc)

                T.copy(row_stats_batch_ub[1, :batch_rows], row_norm[row_start : row_start + batch_rows])
                T.copy(row_stats_batch_ub[0, :batch_rows], row_scale[row_start : row_start + batch_rows])

            T.ascend_pipe_barrier('PIPE_ALL')
            T.copy(col_sumsq_ub, col_sumsq_partial[core_id, :])

    return recompute_step_kernel


@tilelang.jit
def get_writeback_kernel(head_dim: int, eps: float, beta: float, num_vec_cores: int,
                         master: bool = False):
    """Apply the final row normalization to FP8 weights or a streamed FP32 master."""
    assert head_dim == 256
    tile_rows = 16
    lanes = 64
    num_rows = T.dynamic("num_rows")
    alpha = head_dim ** 0.5
    weight_dtype = T.float32 if master else T.float8_e4m3fn

    @T.prim_func
    def writeback(
        gradient: T.Tensor[(num_rows, head_dim), T.bfloat16],
        momentum: T.Tensor[(num_rows, head_dim), T.float32],
        weight: T.Tensor[(num_rows, head_dim), weight_dtype],
        row_scale: T.Tensor[(num_rows,), T.float32],
        col_scale: T.Tensor[(head_dim,), T.float32],
        negative_step: T.float32,
    ):
        with T.Kernel(num_vec_cores) as core_id:
            grad_ub = T.alloc_shared((tile_rows, head_dim), T.bfloat16)
            momentum_ub = T.alloc_shared((tile_rows, head_dim), T.float32)
            weight_ub = T.alloc_shared((tile_rows, head_dim), weight_dtype)
            result_ub = T.alloc_shared((tile_rows, head_dim), weight_dtype)
            rows_ub = T.alloc_shared((tile_rows,), T.float32)
            cols_ub = T.alloc_shared((head_dim,), T.float32)
            T.annotate_buffer_versions({
                grad_ub: 2, momentum_ub: 2, weight_ub: 2, result_ub: 2, rows_ub: 2,
            })
            T.copy(col_scale, cols_ub)
            for tile in T.Persistent([T.ceildiv(num_rows, tile_rows)], num_vec_cores,
                                     core_id, group_size=1, num_stages=2):
                start = tile * tile_rows
                count = T.min(tile_rows, num_rows - start)
                T.copy(gradient[start:start + count, :], grad_ub[:count, :])
                T.copy(momentum[start:start + count, :], momentum_ub[:count, :])
                T.copy(weight[start:start + count, :], weight_ub[:count, :])
                T.copy(row_scale[start:start + count], rows_ub[:count])
                with T.SimdVF():
                    zero = S.vdup(0.0, T.float32)
                    numerator = S.vdup(alpha, T.float32)
                    for row in T.serial(count):
                        scale = S.vld(rows_ub[row], dist='BRC_B32')
                        base = S.alloc_var(T.float32)
                        updated = S.alloc_var(T.float32)
                        values = S.alloc_local((4,), T.float32)
                        squares = S.alloc_local((4,), T.float32)
                        for i in T.unroll(4, explicit=True):
                            offset = i * lanes
                            grad = S.vcvt(S.vld(grad_ub[row, offset], dist='UNPK_B16'), T.float32, part=0)
                            base = S.vmuls(grad, 1.0 - beta)
                            S.vaxpy(base, S.vld(momentum_ub[row, offset]), beta)
                            values[i] = S.vmul(S.vmul(scale, base), S.vld(cols_ub[offset]))
                            squares[i] = zero
                            S.vmula(squares[i], values[i], values[i])
                        # Same tree and operation order as the official 256-wide finalizer.
                        sums = S.vadd(S.vadd(squares[0], squares[2]), S.vadd(squares[1], squares[3]))
                        norm = S.vsqrt(S.vcadd(sums))
                        factor = S.vdupv(S.vdiv(numerator, S.vadds(norm, eps)))
                        for i in T.unroll(4, explicit=True):
                            offset = i * lanes
                            direction = S.vmul(values[i], factor)
                            if master:
                                updated = S.vld(weight_ub[row, offset])
                            else:
                                updated = S.vcvt(S.vld(weight_ub[row, offset], dist='UNPK4_B8'), T.float32)
                            S.vaxpy(updated, direction, negative_step)
                            clamped = S.vmins(S.vmaxs(updated, -448.0), 448.0)
                            if master:
                                S.vsts(result_ub[row, offset], clamped)
                            else:
                                S.vsts(result_ub[row, offset], S.vcvt(clamped, T.float8_e4m3fn), dist='PK4_B32')
                T.copy(result_ub[:count, :], weight[start:start + count, :])

    return writeback


@tilelang.jit
def get_momentum_norm_kernel(head_dim: int, beta: float, num_vec_cores: int):
    """Update FP32 momentum in place and emit just one threshold statistic per row."""
    assert head_dim == 256
    tile_rows = 16
    num_rows = T.dynamic("num_rows")

    @T.prim_func
    def momentum_norm(
        gradient: T.Tensor[(num_rows, head_dim), T.bfloat16],
        momentum: T.Tensor[(num_rows, head_dim), T.float32],
        norms: T.Tensor[(num_rows,), T.float32],
    ):
        with T.Kernel(num_vec_cores) as core_id:
            grad_ub = T.alloc_shared((tile_rows, head_dim), T.bfloat16)
            momentum_ub = T.alloc_shared((tile_rows, head_dim), T.float32)
            norms_ub = T.alloc_shared((tile_rows,), T.float32)
            T.annotate_buffer_versions({grad_ub: 2, momentum_ub: 2, norms_ub: 2})
            for tile in T.Persistent([T.ceildiv(num_rows, tile_rows)], num_vec_cores,
                                     core_id, group_size=1, num_stages=2):
                start = tile * tile_rows
                count = T.min(tile_rows, num_rows - start)
                T.copy(gradient[start:start + count, :], grad_ub[:count, :])
                T.copy(momentum[start:start + count, :], momentum_ub[:count, :])
                with T.SimdVF():
                    beta_vec = S.vdup(beta, T.float32)
                    zero = S.vdup(0.0, T.float32)
                    for row in T.serial(count):
                        base = S.alloc_var(T.float32)
                        state = S.alloc_var(T.float32)
                        squares = S.alloc_local((4,), T.float32)
                        for i in T.unroll(4, explicit=True):
                            offset = i * 64
                            g = S.vcvt(S.vld(grad_ub[row, offset], dist='UNPK_B16'), T.float32, part=0)
                            base = S.vmuls(g, 1.0 - beta)
                            state = S.vld(momentum_ub[row, offset])
                            S.vmadd(state, beta_vec, base)
                            S.vsts(momentum_ub[row, offset], state)
                            S.vaxpy(base, state, beta)
                            squares[i] = zero
                            S.vmula(squares[i], base, base)
                        sums = S.vadd(S.vadd(squares[0], squares[2]), S.vadd(squares[1], squares[3]))
                        S.vsts(norms_ub[row], S.vsqrt(S.vcadd(sums)), dist='ONEPT_B32')
                T.copy(momentum_ub[:count, :], momentum[start:start + count, :])
                T.copy(norms_ub[:count], norms[start:start + count])

    return momentum_norm


@tilelang.jit
def get_direction_update_kernel(head_dim: int, num_vec_cores: int):
    """Adapter after the unchanged DeepSeek finalize: FP32 direction -> in-place FP8 W."""
    assert head_dim == 256
    num_rows = T.dynamic("num_rows")
    tile_rows = 16

    @T.prim_func
    def apply_direction(
        direction: T.Tensor[(num_rows, head_dim), T.float32],
        weight: T.Tensor[(num_rows, head_dim), T.float8_e4m3fn],
        negative_step: T.float32,
    ):
        with T.Kernel(num_vec_cores) as core_id:
            direction_ub = T.alloc_shared((tile_rows, head_dim), T.float32)
            weight_ub = T.alloc_shared((tile_rows, head_dim), T.float8_e4m3fn)
            result_ub = T.alloc_shared((tile_rows, head_dim), T.float8_e4m3fn)
            T.annotate_buffer_versions({direction_ub: 2, weight_ub: 2, result_ub: 2})
            for tile in T.Persistent([T.ceildiv(num_rows, tile_rows)], num_vec_cores,
                                     core_id, group_size=1, num_stages=2):
                start = tile * tile_rows
                count = T.min(tile_rows, num_rows - start)
                T.copy(direction[start:start + count, :], direction_ub[:count, :])
                T.copy(weight[start:start + count, :], weight_ub[:count, :])
                with T.SimdVF():
                    for row in T.serial(count):
                        updated = S.alloc_var(T.float32)
                        for i in T.unroll(4, explicit=True):
                            offset = i * 64
                            updated = S.vcvt(S.vld(weight_ub[row, offset], dist='UNPK4_B8'), T.float32)
                            S.vaxpy(updated, S.vld(direction_ub[row, offset]), negative_step)
                            clamped = S.vmins(S.vmaxs(updated, -448.0), 448.0)
                            S.vsts(result_ub[row, offset], S.vcvt(clamped, T.float8_e4m3fn), dist='PK4_B32')
                T.copy(result_ub[:count, :], weight[start:start + count, :])

    return apply_direction


@tilelang.jit
def get_direction_norm_kernel(head_dim: int, num_vec_cores: int):
    """Use the same FP32 reduction tree as the fused prepare, including at the threshold."""
    assert head_dim == 256
    num_rows = T.dynamic("num_rows")
    tile_rows = 16

    @T.prim_func
    def direction_norm(
        direction: T.Tensor[(num_rows, head_dim), T.float32],
        norms: T.Tensor[(num_rows,), T.float32],
    ):
        with T.Kernel(num_vec_cores) as core_id:
            data = T.alloc_shared((tile_rows, head_dim), T.float32)
            lengths = T.alloc_shared((tile_rows,), T.float32)
            T.annotate_buffer_versions({data: 2, lengths: 2})
            for tile in T.Persistent([T.ceildiv(num_rows, tile_rows)], num_vec_cores,
                                     core_id, group_size=1, num_stages=2):
                start = tile * tile_rows
                count = T.min(tile_rows, num_rows - start)
                T.copy(direction[start:start + count, :], data[:count, :])
                with T.SimdVF():
                    zero = S.vdup(0.0, T.float32)
                    for row in T.serial(count):
                        squares = S.alloc_local((4,), T.float32)
                        for i in T.unroll(4, explicit=True):
                            a = S.vld(data[row, i * 64])
                            squares[i] = zero
                            S.vmula(squares[i], a, a)
                        sums = S.vadd(S.vadd(squares[0], squares[2]), S.vadd(squares[1], squares[3]))
                        S.vsts(lengths[row], S.vsqrt(S.vcadd(sums)), dist='ONEPT_B32')
                T.copy(lengths[:count], norms[start:start + count])

    return direction_norm
