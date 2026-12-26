// Compare the three adjacent FP32 quotients, as in reciprocalScale().
__simt_callee__ inline float corrected(float numerator, float length) {
    float d = length + 1.e-20f;
    float z = numerator / d;
    unsigned int bits = __float_as_uint(z);
    float lo = __uint_as_float(bits - 1);
    float hi = __uint_as_float(bits + 1);
    float midErr = fabsf(fmaf(z, -d, numerator));
    float loErr = fabsf(fmaf(lo, -d, numerator));
    float hiErr = fabsf(fmaf(hi, -d, numerator));
    float best = loErr < midErr ? lo : z;
    if (hiErr < (loErr < midErr ? loErr : midErr)) best = hi;
    return z > 0.f && bits < 0x7f800000u ? best : z;
}

// One SIMT VF per tile: no intermediate SIMD call. Each warp owns one row.
// After computing Y, switch ownership to columns for ordered accumulation.
template<bool write>
__simt_vf__ __launch_bounds__(512) inline void onePass(
    __ubuf__ BF* g, __ubuf__ float* m, __ubuf__ float* r, __ubuf__ float* c,
    __ubuf__ float* norms, __ubuf__ float* acc, __ubuf__ F8* w, __ubuf__ F8* dst,
    int count, float step) {
    int row = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    if (row < count) {
        float scale = r[row];
        float2 val[4];
        float q[2][4];
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            int col = 2 * lane + k * 64;
            int off = row * D + col;
            float2 grad = __bfloat1622float2(*(__ubuf__ bfloat16x2_t*)(g + off));
            float2 state = *(__ubuf__ float2*)(m + off);
            float2 cs = *(__ubuf__ float2*)(c + col);
            val[k].x = (scale * fmaf(state.x, .95f, .05f * grad.x)) * cs.x;
            val[k].y = (scale * fmaf(state.y, .95f, .05f * grad.y)) * cs.y;
            q[0][k] = fmaf(val[k].x, val[k].x, 0.f);
            q[1][k] = fmaf(val[k].y, val[k].y, 0.f);
        }
        float lo = (q[0][0] + q[0][2]) + (q[0][1] + q[0][3]);
        float hi = (q[1][0] + q[1][2]) + (q[1][1] + q[1][3]);
        float total = lo + hi;
        #pragma unroll
        for (int stride = 1; stride < 32; stride *= 2)
            total += asc_shfl_xor(total, stride);
        float norm = __sqrtf(total);
        float factor = corrected(write ? 16.f : 1.f, norm);
        if constexpr (!write) {
            if (!lane) {
                norms[row] = norm;
                r[row] = scale * factor;
            }
        }
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            int off = row * D + 2 * lane + k * 64;
            float2 y = {val[k].x * factor, val[k].y * factor};
            if constexpr (write) {
                float2 old = __e4m3x22float2(*(__ubuf__ float8_e4m3x2_t*)(w + off));
                float2 changed = {fmaf(y.x,step,old.x), fmaf(y.y,step,old.y)};
                *(__ubuf__ unsigned short*)(dst + off) =
                    __asc_cvt_float2_to_fp8x2(changed, __ASC_SATFINITE, __ASC_E4M3);
            } else {
                *(__ubuf__ float2*)(m + off) = y;
            }
        }
    }
    if constexpr (!write) {
        asc_syncthreads();
        int col = threadIdx.x;
        if (col < D) {
            float sum = acc[col];
            #pragma unroll 4
            for (int i = 0; i < count; ++i) {
                float x = m[i*D + col];
                sum = fmaf(x,x,sum);
            }
            acc[col] = sum;
        }
    }
}
