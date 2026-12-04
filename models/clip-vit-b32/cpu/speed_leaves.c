/* @locus component: cge.compiler_guided_extraction
 * Shape-specialized parallel leaves for the recovered CPU graph.
 */
#include <omp.h>

static int clip_workers(void) {
    int maximum = omp_get_max_threads();
    return maximum < 6 ? maximum : 6;
}

#define clip_gemm clip_gemm_reference
#define clip_patch clip_patch_reference
#include "speed_base.c"
#undef clip_gemm
#undef clip_patch

void clip_gemm(int m, int n, int k, int trans_a, int trans_b, float alpha,
               const float *a, int lda, const float *b, int ldb, float beta, float *c, int ldc) {
    if (m >= 512 && k >= 512 && trans_a && !trans_b && n > 1) {
        int workers = clip_workers();
        int tile = ((m + (64 * workers - 1)) / (64 * workers)) * 64;
        /* Parallelize independent output features. Each call retains the full
         * inner dimension and updates its columns at the original stride. */
        #pragma omp parallel for schedule(static) num_threads(workers)
        for (int begin = 0; begin < m; begin += tile) {
            int width = m - begin < tile ? m - begin : tile;
            clip_gemm_reference(width, n, k, trans_a, trans_b, alpha,
                                a + begin * lda, lda, b, ldb, beta, c + begin, ldc);
        }
        return;
    }
    clip_gemm_reference(m, n, k, trans_a, trans_b, alpha, a, lda, b, ldb, beta, c, ldc);
}

void clip_attention_prefix(const float *q, const float *k, const float *v, const float *mask,
                           float *output, int batches, int heads, int slots, int stride_b,
                           int stride_h, int stride_t, int live) {
    attention(q, k, v, mask, output, batches, heads, slots, stride_b, stride_h, stride_t, live);
}

void clip_attention(const float *q, const float *k, const float *v, const float *mask,
                    float *output, int batches, int heads, int slots, int stride_b,
                    int stride_h, int stride_t) {
    attention(q, k, v, mask, output, batches, heads, slots, stride_b, stride_h, stride_t, slots);
}

void clip_patch(const float *input, const float *packed, float *out, int batches) {
    #pragma omp parallel for collapse(2) schedule(static) num_threads(clip_workers())
    for (int batch = 0; batch < batches; ++batch) {
        for (int block = 0; block < 768 / 8; ++block) {
            const float *pixels = input + batch * 3 * 224 * 224;
            const float *weights = packed + block * 32 * 32 * 3 * 8;
            for (int y = 0; y < 7; ++y) {
                __m256 sums[7];
                for (int x = 0; x < 7; ++x)
                    sums[x] = _mm256_setzero_ps();
                const float *kernel = weights;
                for (int kh = 0; kh < 32; ++kh) {
                    const float *row = pixels + (y * 32 + kh) * 224;
                    for (int kw = 0; kw < 32; ++kw) {
                        for (int channel = 0; channel < 3; ++channel, kernel += 8) {
                            const float *pixel = row + channel * 224 * 224 + kw;
                            __m256 coefficients = _mm256_loadu_ps(kernel);
                            #pragma GCC unroll 7
                            for (int x = 0; x < 7; ++x) {
                                sums[x] = _mm256_fmadd_ps(
                                    _mm256_set1_ps(pixel[x * 32]), coefficients, sums[x]);
                            }
                        }
                    }
                }
                for (int x = 0; x < 7; ++x) {
                    float lanes[8];
                    _mm256_storeu_ps(lanes, sums[x]);
                    for (int lane = 0; lane < 8; ++lane)
                        out[((batch * 768 + 8 * block + lane) * 7 + y) * 7 + x] = lanes[lane];
                }
            }
        }
    }
}

void clip_quick_gelu(const float *input, float *out, int size, float scale) {
    const __m256 one = _mm256_set1_ps(1.0f);
    for (int i = 0; i < size; i += 8) {
        __m256 x = _mm256_loadu_ps(input + i);
        __m256 scaled = _mm256_mul_ps(x, _mm256_set1_ps(scale));
        __m256 negative = _mm256_xor_ps(scaled, _mm256_set1_ps(-0.0f));
        __m256 sigmoid = _mm256_div_ps(one, _mm256_add_ps(one, exp_u10(negative)));
        _mm256_storeu_ps(out + i, _mm256_mul_ps(x, sigmoid));
    }
}
