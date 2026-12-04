/* @locus component: cge.compiler_guided_extraction
 * CLIP numerical schedules for the registered AVX2 CPU.
 * BLAS calls use an independently installed oneMKL numerical library.
 */
#include <immintrin.h>
#include <math.h>
#include <stdint.h>

extern void sgemm_(const char *, const char *, const int *, const int *, const int *,
                   const float *, const float *, const int *, const float *, const int *,
                   const float *, float *, const int *);
void clip_gemm(int m, int n, int k, int trans_a, int trans_b, float alpha,
               const float *a, int lda, const float *b, int ldb, float beta, float *c, int ldc) {
    char ta = trans_a ? 'T' : 'N';
    char tb = trans_b ? 'T' : 'N';
    sgemm_(&ta, &tb, &m, &n, &k, &alpha, a, &lda, b, &ldb, &beta, c, &ldc);
}

typedef struct {
    int count;
    __m256 mean;
    __m256 second;
} VecMoments;

static void combine(VecMoments *dst, VecMoments src) {
    int count = dst->count + src.count;
    __m256 fraction = _mm256_set1_ps(count ? (float)src.count / count : 0.0f);
    __m256 delta = _mm256_sub_ps(src.mean, dst->mean);
    dst->mean = _mm256_fmadd_ps(fraction, delta, dst->mean);
    __m256 term = _mm256_mul_ps(_mm256_mul_ps(delta, delta), fraction);
    dst->second = _mm256_add_ps(dst->second, _mm256_fmadd_ps(term, _mm256_set1_ps((float)dst->count),
                                                           src.second));
    dst->count = count;
}

void clip_layer_norm(const float *input, const float *weight, const float *bias, float *output,
                     int rows, int width, float epsilon) {
    const VecMoments zero = {0, _mm256_setzero_ps(), _mm256_setzero_ps()};
    int chunks = width / 128;
    int depth = chunks == 4 ? 2 : 3;
    for (int row = 0; row < rows; ++row) {
        const float *x = input + row * width;
        float *y = output + row * width;
        VecMoments carry[3] = {zero, zero, zero};
        for (int chunk = 0; chunk < chunks; ++chunk) {
            VecMoments inner = zero;
            inner.count = 16;
            for (int step = 0; step < 16; ++step) {
                __m256 next = _mm256_loadu_ps(x + chunk * 128 + step * 8);
                __m256 delta = _mm256_sub_ps(next, inner.mean);
                inner.mean = _mm256_fmadd_ps(delta, _mm256_set1_ps(1.0f / (step + 1)), inner.mean);
                inner.second = _mm256_fmadd_ps(delta, _mm256_sub_ps(next, inner.mean), inner.second);
            }
            combine(carry, inner);
            int marker = chunk + 1;
            for (int level = 1; level < depth && !(marker & 1); ++level, marker >>= 1) {
                combine(&carry[level], carry[level - 1]);
                carry[level - 1] = zero;
            }
        }
        for (int level = 1; level < depth; ++level) {
            combine(carry, carry[level]);
        }
        float means[8], seconds[8];
        _mm256_storeu_ps(means, carry[0].mean);
        _mm256_storeu_ps(seconds, carry[0].second);
        float mean = 0.0f, second = 0.0f;
        int pop = 0;
        for (int lane = 0; lane < 8; ++lane) {
            int count = width / 8;
            float fraction = (float)count / (pop + count);
            float delta = means[lane] - mean;
            mean = fmaf(fraction, delta, mean);
            second += fmaf(delta * delta * fraction, (float)pop, seconds[lane]);
            pop += count;
        }
        float inv = 1.0f / sqrtf(second / width + epsilon);
        for (int col = 0; col < width; col += 8) {
            __m256 centered = _mm256_sub_ps(_mm256_loadu_ps(x + col), _mm256_set1_ps(mean));
            __m256 scaled = _mm256_mul_ps(centered, _mm256_set1_ps(inv));
            _mm256_storeu_ps(y + col, _mm256_fmadd_ps(scaled, _mm256_loadu_ps(weight + col),
                                                    _mm256_loadu_ps(bias + col)));
        }
    }
}

/* Constants and FMA order recovered from the AVX2 vector exp entry. */
static __m256 exp_u10(__m256 x) {
    __m256i exponent = _mm256_cvtps_epi32(_mm256_mul_ps(x, _mm256_set1_ps(0x1.715476p+0f)));
    __m256 exponent_f = _mm256_cvtepi32_ps(exponent);
    __m256 reduced = _mm256_fmadd_ps(exponent_f, _mm256_set1_ps(-0x1.62e4p-1f), x);
    reduced = _mm256_fmadd_ps(exponent_f, _mm256_set1_ps(-0x1.7f7d1cp-20f), reduced);
    __m256 poly = _mm256_set1_ps(0x1.a057b4p-13f);
    const float coefficients[] = {0x1.6d2d92p-10f, 0x1.11114cp-7f, 0x1.5554f4p-5f,
                                  0x1.555556p-3f, 0.5f};
    for (int i = 0; i < 5; ++i) {
        poly = _mm256_fmadd_ps(poly, reduced, _mm256_set1_ps(coefficients[i]));
    }
    __m256 result = _mm256_add_ps(_mm256_fmadd_ps(poly, _mm256_mul_ps(reduced, reduced), reduced),
                                  _mm256_set1_ps(1.0f));
    __m256i low = _mm256_srai_epi32(exponent, 1);
    __m256i high = _mm256_sub_epi32(exponent, low);
    result = _mm256_mul_ps(result, _mm256_castsi256_ps(
        _mm256_slli_epi32(_mm256_add_epi32(low, _mm256_set1_epi32(127)), 23)));
    result = _mm256_mul_ps(result, _mm256_castsi256_ps(
        _mm256_slli_epi32(_mm256_add_epi32(high, _mm256_set1_epi32(127)), 23)));
    result = _mm256_andnot_ps(_mm256_cmp_ps(x, _mm256_set1_ps(-104.0f), _CMP_LT_OQ), result);
    return _mm256_blendv_ps(result, _mm256_set1_ps(INFINITY),
                           _mm256_cmp_ps(x, _mm256_set1_ps(100.0f), _CMP_GT_OQ));
}

void clip_sigmoid(const float *input, float *out, int size) {
    const __m256 one = _mm256_set1_ps(1.0f);
    for (int i = 0; i < size; i += 8) {
        __m256 x = _mm256_xor_ps(_mm256_loadu_ps(input + i), _mm256_set1_ps(-0.0f));
        __m256 sum = _mm256_add_ps(one, exp_u10(x));
        _mm256_storeu_ps(out + i, _mm256_div_ps(one, sum));
    }
}

void clip_row_norm(const float *input, float *out, int rows) {
    for (int row = 0; row < rows; ++row) {
        __m256 squares = _mm256_setzero_ps();
        for (int i = 0; i < 512; i += 8) {
            __m256 x = _mm256_loadu_ps(input + row * 512 + i);
            squares = _mm256_add_ps(squares, _mm256_mul_ps(x, x));
        }
        float lanes[8];
        _mm256_storeu_ps(lanes, squares);
        float total = lanes[0];
        for (int lane = 1; lane < 8; ++lane)
            total += lanes[lane];
        out[row] = sqrtf(total);
    }
}

void clip_patch(const float *input, const float *packed, float *out, int batches) {
    for (int batch = 0; batch < batches; ++batch) {
        const float *pixels = input + batch * 3 * 224 * 224;
        for (int block = 0; block < 768 / 8; ++block) {
            const float *weights = packed + block * 32 * 32 * 3 * 8;
            for (int y = 0; y < 7; ++y) {
                for (int x = 0; x < 7; ++x) {
                    __m256 sum = _mm256_setzero_ps();
                    const float *kernel = weights;
                    for (int kh = 0; kh < 32; ++kh) {
                        const float *row = pixels + (y * 32 + kh) * 224 + x * 32;
                        for (int kw = 0; kw < 32; ++kw) {
                            for (int channel = 0; channel < 3; ++channel, kernel += 8) {
                                __m256 value = _mm256_set1_ps(row[channel * 224 * 224 + kw]);
                                sum = _mm256_fmadd_ps(value, _mm256_loadu_ps(kernel), sum);
                            }
                        }
                    }
                    float lanes[8];
                    _mm256_storeu_ps(lanes, sum);
                    for (int lane = 0; lane < 8; ++lane)
                        out[((batch * 768 + 8 * block + lane) * 7 + y) * 7 + x] = lanes[lane];
                }
            }
        }
    }
}

/* Torch AVX2 attention takes the fast exponential for complete vectors.
 * The final two visual or five text keys take the scalar tail.
 */
static __m256 exp_attention(__m256 x) {
    __m256 lower = _mm256_castsi256_ps(_mm256_set1_epi32(0xc2aeac50));
    __m256 z = _mm256_max_ps(x, lower);
    __m256 integral = _mm256_floor_ps(_mm256_fmadd_ps(z, _mm256_set1_ps(0x1.715476p+0f),
                                                    _mm256_set1_ps(0.5f)));
    __m256 remainder = _mm256_fnmadd_ps(integral, _mm256_set1_ps(0x1.62e43p-1f), z);
    __m256 poly = _mm256_set1_ps(0.00828929059f);
    const float coefficients[] = {0.0418978221f, 0.166676521f, 0.499991506f, 0.999999701f, 1.0f};
    for (int i = 0; i < 5; ++i) {
        poly = _mm256_fmadd_ps(remainder, poly, _mm256_set1_ps(coefficients[i]));
    }
    __m256i exponent = _mm256_add_epi32(_mm256_cvtps_epi32(integral), _mm256_set1_epi32(126));
    __m256 scale = _mm256_castsi256_ps(_mm256_slli_epi32(exponent, 23));
    scale = _mm256_blendv_ps(scale, _mm256_setzero_ps(), _mm256_cmp_ps(x, lower, _CMP_LT_OS));
    return _mm256_mul_ps(_mm256_mul_ps(poly, scale), _mm256_set1_ps(2.0f));
}

static float horizontal_sum(__m256 input) {
    __m256 sum = _mm256_add_ps(input, _mm256_permute2f128_ps(input, input, 1));
    sum = _mm256_add_ps(sum, _mm256_shuffle_ps(sum, sum, 0x4e));
    return _mm256_cvtss_f32(_mm256_add_ps(sum, _mm256_shuffle_ps(sum, sum, 0xb1)));
}

static void attention(const float *q, const float *k, const float *v, const float *mask,
                    float *output, int batches, int heads, int slots, int stride_b,
                    int stride_h, int stride_t, int live) {
    int width = heads * 64;
    #pragma omp parallel for collapse(2) schedule(static) num_threads(clip_workers())
    for (int batch = 0; batch < batches; ++batch) {
        for (int head = 0; head < heads; ++head) {
            float qk[32 * 77], value[32 * 64], reciprocals[32];
            int offset = batch * stride_b + head * stride_h;
            for (int start = 0; start < live; start += 32) {
                int rows = slots - start < 32 ? slots - start : 32;
                clip_gemm(slots, rows, 64, 1, 0, 1.0f, k + offset, stride_t,
                          q + offset + start * stride_t, stride_t, 0.0f, qk, slots);
                for (int i = 0; i < rows; ++i) {
                    float *row = qk + i * slots;
                    const float *additive = mask ? mask + (start + i) * slots : 0;
                    float max = -INFINITY;
                    for (int j = 0; j < slots; ++j) {
                        row[j] = additive ? fmaf(row[j], 0.125f, additive[j]) : row[j] * 0.125f;
                        max = fmaxf(max, row[j]);
                    }
                    __m256 acc = _mm256_setzero_ps();
                    int j = 0;
                    for (; j + 8 <= slots; j += 8) {
                        __m256 e = exp_attention(_mm256_sub_ps(_mm256_loadu_ps(row + j),
                                                              _mm256_set1_ps(max)));
                        _mm256_storeu_ps(row + j, e);
                        acc = _mm256_add_ps(acc, e);
                    }
                    float sum = horizontal_sum(acc);
                    for (; j < slots; ++j) {
                        row[j] = (float)exp((double)(row[j] - max));
                        sum += row[j];
                    }
                    reciprocals[i] = 1.0f / sum;
                }
                clip_gemm(64, rows, slots, 0, 0, 1.0f, v + offset, stride_t,
                          qk, slots, 0.0f, value, 64);
                for (int i = 0; i < rows; ++i) {
                    float *row = output + (batch * slots + start + i) * width + head * 64;
                    for (int j = 0; j < 64; ++j) {
                        row[j] = value[i * 64 + j] * reciprocals[i];
                    }
                }
            }
        }
    }
}
