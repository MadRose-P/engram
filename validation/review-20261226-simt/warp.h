// 16 warps: a warp owns one row. Each lane holds a pair from each segment.
constexpr int Threads = 512;
__simt_vf__ __launch_bounds__(Threads) inline void rowPartials(
    __ubuf__ BF* g, __ubuf__ float* m, __ubuf__ float* r, __ubuf__ float* c,
    __ubuf__ float* scratch, int count) {
    int row = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    if (row >= count) return;
    float scale = r[row];
    float q[2][4];
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        int col = 2 * lane + k * 64;
        int off = row * D + col;
        float2 grad = __bfloat1622float2(*(__ubuf__ bfloat16x2_t*)(g + off));
        float2 state = *(__ubuf__ float2*)(m + off);
        float2 cs = *(__ubuf__ float2*)(c + col);
        float2 value;
        value.x = (scale * fmaf(state.x, .95f, .05f * grad.x)) * cs.x;
        value.y = (scale * fmaf(state.y, .95f, .05f * grad.y)) * cs.y;
        *(__ubuf__ float2*)(m + off) = value;
        q[0][k] = fmaf(value.x, value.x, 0.f);
        q[1][k] = fmaf(value.y, value.y, 0.f);
    }
    float lo = (q[0][0] + q[0][2]) + (q[0][1] + q[0][3]);
    float hi = (q[1][0] + q[1][2]) + (q[1][1] + q[1][3]);
    float total = lo + hi;
    #pragma unroll
    for (int stride = 1; stride < 32; stride *= 2) {
        total += asc_shfl_xor(total, stride);
    }
    if (!lane) scratch[row] = total;
}

__simd_callee__ inline Vec scaledLengths(__ubuf__ BF*, __ubuf__ float*, __ubuf__ float*,
                                        __ubuf__ float*, __ubuf__ float* work, int count, vector_bool v) {
    Vec lengths;
    asc_loadalign(lengths, work + 128, 0);
    asc_sqrt(lengths, lengths, v);
    return lengths;
}
