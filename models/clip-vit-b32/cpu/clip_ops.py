"""Numerical primitives for the recovered AVX2 CLIP tensor schedule."""

# @locus component: cge.compiler_guided_extraction

import ctypes as C
import os
from pathlib import Path

import numpy as np


F32 = np.dtype("float32")
INT = C.c_int
FLOAT = C.c_float
PTR = C.c_void_p
library = None


def configure(directory):
    """Bind the compiled numerical implementation from a declared artifact."""
    global library
    library = C.CDLL(str(Path(directory).resolve() / "leaves.so"),
                     mode=os.RTLD_LOCAL | os.RTLD_DEEPBIND)
    signatures = {
        "clip_gemm": [INT, INT, INT, INT, INT, FLOAT, PTR, INT, PTR, INT, FLOAT, PTR, INT],
        "clip_layer_norm": [PTR, PTR, PTR, PTR, INT, INT, FLOAT],
        "clip_sigmoid": [PTR, PTR, INT],
        "clip_quick_gelu": [PTR, PTR, INT, FLOAT],
        "clip_row_norm": [PTR, PTR, INT],
        "clip_patch": [PTR, PTR, PTR, INT],
        "clip_attention_prefix": [PTR] * 5 + [INT] * 7,
    }
    for name, signature in signatures.items():
        leaf = getattr(library, name)
        leaf.argtypes = signature
        leaf.restype = None


def ptr(array):
    return array.ctypes.data


def leading_dimension(matrix):
    row, col = (stride // matrix.itemsize for stride in matrix.strides)
    if col == 1:
        return 0, row
    if row == 1:
        return 1, col
    raise ValueError(f"inadmissible matrix layout {matrix.strides}")


def multiply(a, b, bias=None):
    """Preserve the transposes and in-GEMM bias used by the CPU affine."""
    rows, inner = a.shape
    cols = b.shape[1]
    result = np.empty((rows, cols), dtype=F32)
    if bias is not None:
        result[:] = bias
    bt, bld = leading_dimension(b)
    at, ald = leading_dimension(a)
    library.clip_gemm(cols, rows, inner, bt, at, 1.0, ptr(b), bld, ptr(a), ald,
                      float(bias is not None), ptr(result), cols)
    return result


def linear_default(a, weight, bias=None):
    x = np.ascontiguousarray(a).reshape(-1, a.shape[-1])
    return multiply(x, weight.T, bias).reshape(*a.shape[:-1], weight.shape[0])


def matmul_default(a, b):
    return multiply(a, b)


def layer_norm_default(a, normalized_shape, weight, bias, eps, cudnn_enable):
    x = np.ascontiguousarray(a)
    out = np.empty_like(x)
    width, = normalized_shape
    if width not in (512, 768):
        raise ValueError("unregistered layer norm width")
    library.clip_layer_norm(ptr(x), ptr(weight), ptr(bias), ptr(out), x.size // width, width, eps)
    return out


def sigmoid_default(a):
    x = np.ascontiguousarray(a)
    out = np.empty_like(x)
    if x.size % 8:
        raise ValueError("unregistered sigmoid tail")
    library.clip_sigmoid(ptr(x), ptr(out), x.size)
    return out


def linalg_vector_norm_default(a, ord, dim, keepdim, *, dtype):
    if (ord, dim, keepdim, dtype) != (2, [1], True, None) or a.shape[1] != 512:
        raise ValueError("unregistered embedding norm")
    x = np.ascontiguousarray(a)
    out = np.empty((x.shape[0], 1), dtype=F32)
    library.clip_row_norm(ptr(x), ptr(out), x.shape[0])
    return out


def scaled_dot_product_attention_default(q, k, v, mask, dropout, causal, *, scale, enable_gqa):
    b, h, n, d = q.shape
    live = n
    if mask is not None and n < 77:
        # Keep the original key count, strides and 32-query GEMM tiles.
        storage = np.zeros((3, 77, b, h, d), dtype=F32).transpose(0, 2, 3, 1, 4)
        for padded, original in zip(storage, (q, k, v), strict=True):
            padded[:, :, :n] = original
        q, k, v = storage
        n = 77
    if d != 64 or n not in (50, 77) or q.strides != k.strides or k.strides != v.strides:
        raise ValueError("unregistered attention shape or QKV layout")
    if causal or enable_gqa or dropout != 0.0 or scale is not None:
        raise ValueError("unregistered attention mode")
    stride = [x // q.itemsize for x in q.strides[:3]]
    target = np.empty((b, n, h, d), dtype=F32)
    library.clip_attention_prefix(ptr(q), ptr(k), ptr(v), ptr(mask) if mask is not None else None,
                           ptr(target), b, h, n, *stride, live)
    return target[:, :live].transpose(0, 2, 1, 3)


def _convolution_default(a, w, bias, stride, padding, dilation, transposed, output_padding,
                         groups, benchmark, deterministic, cudnn_enabled, allow_tf32):
    if stride != [32, 32] or groups != 1 or bias is not None or transposed or any(padding):
        raise ValueError("unregistered visual patch projection")
    n = a.shape[0]
    if a.shape[1:] != (3, 224, 224) or w.shape != (768, 3, 32, 32):
        raise ValueError("unregistered patch tensor shapes")
    packed = np.ascontiguousarray(w.reshape(96, 8, 3, 32, 32).transpose(0, 3, 4, 2, 1))
    result = np.empty((n, 768, 7, 7), dtype=F32)
    contiguous = np.ascontiguousarray(a)
    library.clip_patch(ptr(contiguous), ptr(packed), ptr(result), n)
    return result


def add_Tensor(a, b, *, alpha=1):
    if alpha != 1:
        raise ValueError("unregistered residual alpha")
    return a + b


def mul_Tensor(a, b):
    if a.ndim == 0 and b.ndim:
        a = a.astype(b.dtype)
    if b.ndim == 0 and a.ndim:
        b = b.astype(a.dtype)
    return a * b


def div_Tensor(a, b):
    return a / b


def div_Tensor_mode(a, b, *, rounding_mode):
    if rounding_mode != "trunc":
        raise ValueError("unregistered shape division")
    return np.int64(int(a) // int(b))


def arange_default(end, *, dtype, layout, device, pin_memory):
    return np.arange(end, dtype=np.int64)


def zeros_default(shape, *, dtype, layout, device, pin_memory):
    return np.zeros(shape, dtype=F32)


def to_dtype(a, dtype, non_blocking, copy, memory_format):
    if dtype != 6:
        raise ValueError("unregistered cast dtype")
    return a.astype(F32, copy=copy)


def to_device(a, device, dtype, non_blocking, copy, memory_format):
    if device != "cpu":
        raise ValueError("unregistered device")
    return to_dtype(a, dtype, non_blocking, copy, memory_format)


def size_int(a, dim):
    return a.shape[dim]


def Int_Tensor(a):
    return int(a)


def NumToTensor_Scalar(a):
    return np.int64(a)


def permute_default(a, dims):
    return a.transpose(dims)


def transpose_int(a, left, right):
    return a.swapaxes(left, right)


def t_default(a):
    return a.T


def unflatten_int(a, dim, shape):
    dim %= a.ndim
    return a.reshape(*a.shape[:dim], *shape, *a.shape[dim + 1:])


def view_default(a, shape):
    return a.reshape(shape)


reshape_default = view_default


def unsqueeze_default(a, dim):
    return np.expand_dims(a, dim)


def squeeze_dim(a, dim):
    return a.squeeze(dim)


def select_int(a, dim, index):
    key = [slice(None)] * a.ndim
    key[dim] = index
    return a[tuple(key)]


def slice_Tensor(a, dim, start, end, step):
    key = [slice(None)] * a.ndim
    key[dim] = slice(start, end, step)
    return a[tuple(key)]


def contiguous_default(a, *, memory_format):
    return np.ascontiguousarray(a)


def cat_default(items, dim):
    return np.concatenate(items, axis=dim)


def embedding_default(weight, ids, padding_idx, scale_grad_by_freq, sparse):
    return weight[ids]


def argmax_default(a, dim, keepdim):
    return a.argmax(axis=dim, keepdims=keepdim)


def index_Tensor(a, indices):
    return a[tuple(indices)]


def quick_gelu(a, scale):
    x = np.ascontiguousarray(a)
    if x.size % 8:
        raise ValueError("unregistered QuickGELU tail")
    out = np.empty_like(x)
    library.clip_quick_gelu(ptr(x), ptr(out), x.size, float(scale))
    return out
