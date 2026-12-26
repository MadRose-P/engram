// Partition the 16 rows among SIMT workers, each worker owns a subset of
// columns in all four 64-wide segments. Preserve the SIMD sum tree exactly.
constexpr int Threads = NTHREADS;
constexpr int PerRow = Threads / Tile;
__simt_vf__ __launch_bounds__(Threads) inline void rowPartials(
    __ubuf__ BF* g, __ubuf__ float* m, __ubuf__ float* r, __ubuf__ float* c,
    __ubuf__ float* scratch, int count) {
    int tid = threadIdx.x;
    int row = tid / PerRow;
    if (row >= count) return;
    float scale = r[row];
    #pragma unroll 1
    for (int i = tid % PerRow; i < 64; i += PerRow) {
        float q[4];
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            int col = i + k * 64;
            int off = row * D + col;
            float a = fmaf(m[off], .95f, .05f * __bfloat162float(g[off]));
            float x = (scale * a) * c[col];
            m[off] = x;
            q[k] = fmaf(x, x, 0.f);
        }
        scratch[row * 64 + i] = (q[0] + q[2]) + (q[1] + q[3]);
    }
}

__simd_callee__ inline Vec scaledLengths(__ubuf__ BF*, __ubuf__ float*, __ubuf__ float*,
                                        __ubuf__ float*, __ubuf__ float* work, int count, vector_bool v) {
    asc_storealign(work, scalar(0.f, v), 0, v);
    for (int j = 0; j < count; ++j) {
        Vec sum;
        asc_loadalign(sum, work + 128 + j * 64, 0);
        asc_reduce_sum(sum, sum, v);
        asc_storealign_1st(work + j, sum, 0);
    }
    mem_bar(VST_VLD);
    Vec lengths;
    asc_loadalign(lengths, work, 0);
    asc_sqrt(lengths, lengths, v);
    return lengths;
}
