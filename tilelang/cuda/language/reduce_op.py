"""CUDA dialect of the reduction operators: the common ops plus CUDA knobs."""

from __future__ import annotations

from tvm import tirx

from tilelang.language.reduce_op import (
    reduce_absmax as _common_reduce_absmax,
    reduce_max as _common_reduce_max,
    reduce_min as _common_reduce_min,
)

__all__ = ["block_absmax_f32", "local_absmax", "reduce_absmax", "reduce_max", "reduce_min"]


def _with_nan_propagate(annotations: dict | None, nan_propagate: bool) -> dict | None:
    if not nan_propagate:
        return annotations
    ann = dict(annotations) if annotations is not None else {}
    ann.setdefault("nan_propagate", True)
    return ann


def reduce_max(
    buffer: tirx.Buffer,
    out: tirx.Buffer,
    dim: int = -1,
    clear: bool = True,
    batch: int = 1,
    nan_propagate: bool = False,
    annotations: dict | None = None,
) -> None:
    """Perform reduce max, with the CUDA NaN-propagation knob.

    Same semantics as the common :func:`tilelang.language.reduce_op.reduce_max`.
    ``nan_propagate=True`` requires float16 or bfloat16 output. Other output
    dtypes raise a compilation error. With NaN propagation enabled, the
    reduction lowers to ``__hmax_nan`` so NaNs propagate; when False (default)
    ``__hmax`` returns the non-NaN operand. Targets without these intrinsics
    reject the annotation at compile time.
    """
    _common_reduce_max(buffer, out, dim, clear, batch=batch, annotations=_with_nan_propagate(annotations, nan_propagate))


def reduce_min(
    buffer: tirx.Buffer,
    out: tirx.Buffer,
    dim: int = -1,
    clear: bool = True,
    batch: int = 1,
    nan_propagate: bool = False,
    annotations: dict | None = None,
) -> None:
    """Perform reduce min, with the CUDA NaN-propagation knob.

    See :func:`reduce_max`; this lowers to ``__hmin_nan``/``__hmin``.
    """
    _common_reduce_min(buffer, out, dim, clear, batch=batch, annotations=_with_nan_propagate(annotations, nan_propagate))


def reduce_absmax(
    buffer: tirx.Buffer,
    out: tirx.Buffer,
    dim: int = -1,
    clear: bool = True,
    batch: int = 1,
    nan_propagate: bool = False,
    annotations: dict | None = None,
) -> None:
    """Perform reduce absolute max, with the CUDA NaN-propagation knob.

    See :func:`reduce_max`.
    """
    _common_reduce_absmax(buffer, out, dim, clear, batch=batch, annotations=_with_nan_propagate(annotations, nan_propagate))


def _local_vector_length(buf: tirx.Buffer) -> int:
    from math import prod

    if not isinstance(buf, tirx.Buffer) or buf.scope() != "local" or not buf.shape:
        raise TypeError("Expected a non-empty local buffer")
    if any(not isinstance(d, tirx.IntImm) or int(d) <= 0 for d in buf.shape):
        raise ValueError("Expected positive static shape")
    return prod(int(d) for d in buf.shape)


def local_absmax(x: tirx.Buffer, *, chains: int = 1) -> tirx.PrimExpr:
    """FP32 maximum magnitude of an even-length local FP16/BF16 vector (SM80+).

    Reduces packed 16-bit pairs without unpacking to FP32 (using
    ``max.xorsign.abs.{bf16x2,f16x2}`` on SM86+ and masked ``max.{bf16x2,f16x2}``
    on SM80). ``chains`` selects independent accumulator chains (power of two).
    Inputs may include signed zeros and infinities but must be non-NaN.
    """
    from tilelang.language.builtin import access_ptr

    n = _local_vector_length(x)
    if n % 2 or str(x.dtype) not in ("float16", "bfloat16"):
        raise TypeError("Expected an even-length float16 or bfloat16 local buffer")
    if type(chains) is not int or not 1 <= chains <= n // 2 or (chains & (chains - 1)):
        raise ValueError("chains must be a positive power of two at most len(x) // 2")
    op = f"tl::local_absmax<{n}, {int(str(x.dtype) == 'bfloat16')}, {chains}>"
    return tirx.call_extern("float32", op, access_ptr(x, "r", extent=n))


def block_absmax_f32(value: tirx.PrimExpr, *, single_use: bool = False) -> tirx.PrimExpr:
    """CTA-wide maximum FP32 magnitude via SM80+ integer ``__reduce_max_sync``.

    All threads in the CTA must participate uniformly. Propagates any NaN.
    Set ``single_use=True`` only if no later call reuses the shared scratch before
    a synchronizing barrier or kernel exit.
    """
    from tilelang.language.kernel import KernelLaunchFrame

    value = tirx.convert(value)
    if str(value.dtype) != "float32" or type(single_use) is not bool:
        raise TypeError("Expected a scalar float32 value and static bool single_use")
    frame = KernelLaunchFrame.Current()
    if frame is None:
        raise RuntimeError("block_absmax_f32 must be called inside a T.Kernel block")
    threads = frame.get_num_threads()
    if not isinstance(threads, int) or threads % 32 or not 32 <= threads <= 1024:
        raise ValueError("block_absmax_f32 requires a positive multiple of 32 threads (<= 1024)")
    flat = frame.get_thread_extent(0) == threads
    op = f"tl::block_absmax_f32<{threads}, {int(single_use)}, {int(flat)}>"
    return tirx.call_extern("float32", op, value)
