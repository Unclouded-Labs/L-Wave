/* @locus component: cge.compiler_guided_extraction
 * Native batch-major CLIP ViT-B/32. Weight offsets are lowered from recovered.py.
 */
#include <cublas_v2.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdio>
#include <cstdint>
#include <exception>
#include <memory>
#include <stdexcept>
#include <string>

using Offset = uint64_t;

struct Norm { Offset weight, bias; };
struct Affine { Offset weight, bias; };
struct Block { Norm pre, post; Affine qkv, mix, up, down; float scale; };
#include "bindings.h"

namespace {
constexpr int threads = 256;
constexpr int max_batch = 4;
constexpr int context = 77;
constexpr int pixels = 3 * 224 * 224;
constexpr int patches = 49;
constexpr int patch_size = 3 * 32 * 32;
constexpr int image_width = 768;
constexpr int text_width = 512;
constexpr int output_width = 512;
constexpr int max_rows = max_batch * context;

void check(cudaError_t status) {
    if (status != cudaSuccess)
        throw std::runtime_error(cudaGetErrorString(status));
}

void check(cublasStatus_t status) {
    if (status != CUBLAS_STATUS_SUCCESS)
        throw std::runtime_error(cublasGetStatusString(status));
}

template <typename T> struct Device {
    T *ptr = nullptr;
    explicit Device(size_t count) { check(cudaMalloc(&ptr, count * sizeof(T))); }
    ~Device() { cudaFree(ptr); }
    Device(const Device &) = delete;
    Device &operator=(const Device &) = delete;
};

struct Stream {
    cudaStream_t value = nullptr;
    Stream() { check(cudaStreamCreateWithFlags(&value, cudaStreamNonBlocking)); }
    ~Stream() { cudaStreamDestroy(value); }
};

struct Blas {
    cublasHandle_t value = nullptr;
    Blas() { check(cublasCreate(&value)); }
    ~Blas() { cublasDestroy(value); }
};

__device__ float warp_sum(float value) {
    for (int step = 16; step > 0; step /= 2)
        value += __shfl_down_sync(0xffffffff, value, step);
    return value;
}

__device__ float block_sum(float value) {
    __shared__ float sums[threads / 32];
    int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    value = warp_sum(value);
    if (lane == 0) sums[warp] = value;
    __syncthreads();
    if (warp == 0) {
        float total = warp_sum(lane < threads / 32 ? sums[lane] : 0.0f);
        if (lane == 0) sums[0] = total;
    }
    __syncthreads();
    float result = sums[0];
    __syncthreads();
    return result;
}

__global__ void im2patch(const float *image, float *flat, int count) {
    int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= count) return;
    int position = index % patch_size;
    int patch = index / patch_size % patches;
    int batch = index / (patches * patch_size);
    int channel = position / 1024;
    int y = patch / 7 * 32 + position / 32 % 32;
    int x = patch % 7 * 32 + position % 32;
    flat[index] = image[batch * pixels + (channel * 224 + y) * 224 + x];
}

__global__ void image_tokens(const float *projected, const float *marker, const float *position,
                             float *state, int count) {
    int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= count) return;
    int row = index / image_width;
    int col = index % image_width;
    int slot = row % (patches + 1);
    float source = slot == 0 ? marker[col]
                            : projected[(row - row / (patches + 1) - 1) * image_width + col];
    state[index] = source + position[slot * image_width + col];
}

__global__ void text_tokens(const int *ids, const float *embedding, const float *position,
                            float *state, int slots, int count) {
    int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= count) return;
    int row = index / text_width, col = index % text_width;
    state[index] = embedding[ids[row] * text_width + col] + position[(row % slots) * text_width + col];
}

/* Optional residual/affine bias is consumed in the same pass as normalization. */
__global__ void layer_norm(float *state, float *out, int width, const float *weight,
                           const float *bias, const float *delta, const float *delta_bias) {
    float *row = state + blockIdx.x * width;
    float *target = out + blockIdx.x * width;
    int lane = threadIdx.x;
    float sum = 0.0f;
    for (int i = lane; i < width; i += threads) {
        float value = row[i];
        if (delta) {
            value += delta[blockIdx.x * width + i] + delta_bias[i];
            row[i] = value;
        }
        sum += value;
    }
    float mean = block_sum(sum) / width;
    float var = 0.0f;
    for (int i = lane; i < width; i += threads) {
        float centered = row[i] - mean;
        var = fmaf(centered, centered, var);
    }
    float inv = rsqrtf(block_sum(var) / width + 1e-5f);
    for (int i = lane; i < width; i += threads)
        target[i] = fmaf((row[i] - mean) * inv, weight[i], bias[i]);
}

__global__ void gelu_bias(float *values, const float *bias, float scale, int width, int count) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    float x = values[i] + bias[i % width];
    values[i] = x / (1.0f + expf(-scale * x));
}

__global__ void add_residual(float *state, const float *delta, const float *bias,
                             int width, int count) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) state[i] += delta[i] + bias[i % width];
}

/* Each block owns a complete query/head. Masked keys are absent from both reductions. */
__global__ void attention(const float *qkv, const float *bias, float *output,
                          int slots, int width, bool causal) {
    __shared__ float scores[context], inverse;
    int query = blockIdx.x, head = blockIdx.y;
    int slot = query % slots, first = query - slot;
    int visible = causal ? slot + 1 : slots;
    int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    int offset = head * 64;
    int stride = width * 3;
    const float *q = qkv + query * stride + offset;
    float q0 = q[lane] + bias[offset + lane];
    float q1 = q[lane + 32] + bias[offset + lane + 32];
    const float *kb = bias + width + offset;
    for (int key = warp; key < visible; key += 4) {
        const float *k = qkv + (first + key) * stride + width + offset;
        float product = fmaf(q1, k[lane + 32] + kb[lane + 32], q0 * (k[lane] + kb[lane]));
        float score = warp_sum(product);
        if (lane == 0) scores[key] = score * 0.125f;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        float max = scores[0];
        for (int key = 1; key < visible; ++key) max = fmaxf(max, scores[key]);
        float sum = 0.0f;
        for (int key = 0; key < visible; ++key) {
            scores[key] = expf(scores[key] - max);
            sum += scores[key];
        }
        inverse = 1.0f / sum;
    }
    __syncthreads();
    int col = threadIdx.x;
    if (col < 64) {
        float value = 0.0f;
        int column = 2 * width + offset + col;
        for (int key = 0; key < visible; ++key)
            value = fmaf(scores[key], qkv[(first + key) * stride + column] + bias[column], value);
        output[query * width + offset + col] = value * inverse;
    }
}

__global__ void gather(const float *state, const int *selected, float *out, int slots, int width) {
    int batch = blockIdx.x;
    int row = batch * slots + (selected ? selected[batch] : 0);
    for (int col = threadIdx.x; col < width; col += threads)
        out[batch * width + col] = state[row * width + col];
}

__global__ void normalize(const float *input, float *out) {
    const float *row = input + blockIdx.x * output_width;
    float *target = out + blockIdx.x * output_width;
    float sum = 0.0f;
    for (int col = threadIdx.x; col < output_width; col += threads)
        sum = fmaf(row[col], row[col], sum);
    float norm = sqrtf(block_sum(sum));
    for (int col = threadIdx.x; col < output_width; col += threads)
        target[col] = row[col] / norm;
}

__global__ void logits(const float *images, const float *texts, float *out, int text_count) {
    int image = blockIdx.x, text = blockIdx.y;
    float sum = 0.0f;
    for (int col = threadIdx.x; col < output_width; col += threads) {
        float scaled = score_scale * images[image * output_width + col];
        sum = fmaf(scaled, texts[text * output_width + col], sum);
    }
    float total = block_sum(sum);
    if (threadIdx.x == 0) out[image * text_count + text] = total;
}

int grid(int count) { return (count + threads - 1) / threads; }

struct Model {
    Stream stream;
    Blas blas;
    Device<uint8_t> weights{weight_bytes};
    Device<float> input{max_batch * pixels}, flat{max_batch * patches * patch_size};
    Device<int> ids{max_rows}, selected{max_batch};
    Device<float> state{max_rows * image_width}, normalized{max_rows * image_width};
    Device<float> packed{max_rows * 3 * image_width}, mixed{max_rows * image_width};
    Device<float> projection{max_rows * image_width}, expanded{max_rows * 4 * image_width};
    Device<float> picked{max_batch * image_width};
    Device<float> image{max_batch * output_width}, text{max_batch * output_width};
    Device<float> image_norm{max_batch * output_width}, text_norm{max_batch * output_width};
    Device<float> score{max_batch * max_batch};
    cublasComputeType_t precision;

    Model(const void *host, size_t bytes, bool tf32)
        : precision(tf32 ? CUBLAS_COMPUTE_32F_FAST_TF32 : CUBLAS_COMPUTE_32F) {
        if (bytes != weight_bytes) throw std::invalid_argument("compiled coefficient size differs");
        check(cublasSetStream(blas.value, stream.value));
        upload(weights.ptr, static_cast<const uint8_t *>(host), bytes);
        check(cudaStreamSynchronize(stream.value));
    }

    const float *at(Offset offset) const {
        return reinterpret_cast<const float *>(weights.ptr + offset);
    }

    template <typename T> void upload(T *to, const T *from, size_t count) {
        check(cudaMemcpyAsync(to, from, count * sizeof(T), cudaMemcpyHostToDevice, stream.value));
    }

    template <typename T> void download(T *to, const T *from, size_t count) {
        check(cudaMemcpyAsync(to, from, count * sizeof(T), cudaMemcpyDeviceToHost, stream.value));
    }

    void gemm(const float *x, Offset weight, float *y, int rows, int inner, int cols,
              bool input_major = false) {
        const float one = 1.0f, zero = 0.0f;
        check(cublasGemmEx(blas.value, input_major ? CUBLAS_OP_N : CUBLAS_OP_T, CUBLAS_OP_N,
                          cols, rows, inner, &one, at(weight), CUDA_R_32F,
                          input_major ? cols : inner, x, CUDA_R_32F, inner, &zero,
                          y, CUDA_R_32F, cols, precision, CUBLAS_GEMM_DEFAULT));
    }

    void norm(float *x, float *out, int rows, int width, Norm bindings,
              const float *delta = nullptr, const float *delta_bias = nullptr) {
        layer_norm<<<rows, threads, 0, stream.value>>>(
            x, out, width, at(bindings.weight), at(bindings.bias), delta, delta_bias);
        check(cudaGetLastError());
    }

    void blocks(const Block (&bindings)[12], int rows, int slots, int width, bool causal) {
        int count = rows * width;
        for (const Block &block : bindings) {
            norm(state.ptr, normalized.ptr, rows, width, block.pre);
            gemm(normalized.ptr, block.qkv.weight, packed.ptr, rows, width, 3 * width);
            attention<<<dim3(rows, width / 64), 128, 0, stream.value>>>(
                packed.ptr, at(block.qkv.bias), mixed.ptr, slots, width, causal);
            check(cudaGetLastError());
            gemm(mixed.ptr, block.mix.weight, projection.ptr, rows, width, width);
            norm(state.ptr, normalized.ptr, rows, width, block.post,
                 projection.ptr, at(block.mix.bias));
            gemm(normalized.ptr, block.up.weight, expanded.ptr, rows, width, 4 * width);
            gelu_bias<<<grid(4 * count), threads, 0, stream.value>>>(
                expanded.ptr, at(block.up.bias), block.scale, 4 * width, 4 * count);
            check(cudaGetLastError());
            gemm(expanded.ptr, block.down.weight, projection.ptr, rows, 4 * width, width);
            add_residual<<<grid(count), threads, 0, stream.value>>>(
                state.ptr, projection.ptr, at(block.down.bias), width, count);
            check(cudaGetLastError());
        }
    }

    void readout(int batches, int slots, int width, const int *selection, Norm bindings,
                 Offset weight, float *raw) {
        gather<<<batches, threads, 0, stream.value>>>(state.ptr, selection, picked.ptr, slots, width);
        check(cudaGetLastError());
        norm(picked.ptr, normalized.ptr, batches, width, bindings);
        gemm(normalized.ptr, weight, raw, batches, width, output_width, true);
    }

    void run(const float *host_pixels, const int *host_ids, const int *host_selected,
             int image_count, int text_count, int slots, float *outputs) {
        if (image_count < 1 || image_count > max_batch || text_count < 1 ||
            text_count > max_batch || slots < 1 || slots > context)
            throw std::invalid_argument("expected up to four images and four texts with 1–77 slots");
        const auto queue = stream.value;
        upload(input.ptr, host_pixels, image_count * pixels);
        upload(ids.ptr, host_ids, text_count * slots);
        upload(selected.ptr, host_selected, text_count);

        int patch_rows = image_count * patches;
        int image_rows = image_count * (patches + 1);
        im2patch<<<grid(patch_rows * patch_size), threads, 0, queue>>>(
            input.ptr, flat.ptr, patch_rows * patch_size);
        check(cudaGetLastError());
        gemm(flat.ptr, patch_weight, projection.ptr, patch_rows, patch_size, image_width);
        image_tokens<<<grid(image_rows * image_width), threads, 0, queue>>>(
            projection.ptr, at(class_marker), at(image_position), state.ptr, image_rows * image_width);
        check(cudaGetLastError());
        norm(state.ptr, normalized.ptr, image_rows, image_width, image_pre);
        std::swap(state.ptr, normalized.ptr);
        blocks(image_blocks, image_rows, patches + 1, image_width, false);
        readout(image_count, patches + 1, image_width, nullptr,
                image_post, image_readout, image.ptr);

        int text_rows = text_count * slots;
        text_tokens<<<grid(text_rows * text_width), threads, 0, queue>>>(
            ids.ptr, at(text_embedding), at(text_position), state.ptr, slots, text_rows * text_width);
        check(cudaGetLastError());
        blocks(text_blocks, text_rows, slots, text_width, true);
        readout(text_count, slots, text_width, selected.ptr, text_post, text_readout, text.ptr);

        normalize<<<image_count, threads, 0, queue>>>(image.ptr, image_norm.ptr);
        normalize<<<text_count, threads, 0, queue>>>(text.ptr, text_norm.ptr);
        logits<<<dim3(image_count, text_count), threads, 0, queue>>>(
            image_norm.ptr, text_norm.ptr, score.ptr, text_count);
        check(cudaGetLastError());
        int ni = image_count * output_width, nt = text_count * output_width;
        download(outputs, image.ptr, ni);
        download(outputs + ni, text.ptr, nt);
        download(outputs + ni + nt, image_norm.ptr, ni);
        download(outputs + 2 * ni + nt, text_norm.ptr, nt);
        download(outputs + 2 * (ni + nt), score.ptr, image_count * text_count);
        check(cudaStreamSynchronize(queue));
    }
};

thread_local std::string last_error;
}  // namespace

extern "C" const char *clip_cuda_error() { return last_error.c_str(); }

extern "C" void *clip_cuda_open(const void *weights, size_t bytes, int tf32) noexcept {
    try {
        return new Model(weights, bytes, tf32 != 0);
    } catch (const std::exception &error) {
        last_error = error.what();
        return nullptr;
    }
}

extern "C" int clip_cuda_run(void *handle, const float *pixels, const int *tokens,
                            const int *selected, int images, int texts, int slots,
                            float *outputs) noexcept {
    try {
        static_cast<Model *>(handle)->run(pixels, tokens, selected, images, texts, slots, outputs);
        return 0;
    } catch (const std::exception &error) {
        last_error = error.what();
        return 1;
    }
}

extern "C" void clip_cuda_close(void *handle) { delete static_cast<Model *>(handle); }
