"""CUDA dialect of the copy operators: the common ops plus CUDA copy hints."""

from __future__ import annotations

from typing import Any, Literal

from tvm import tirx

from tilelang._typing import BufferLikeType
from tilelang.language.copy_op import (
    EVICTION_POLICY_IDS,
    copy as _common_copy,
    im2col_impl,
)

__all__ = ["bulk_gather_rows", "copy", "im2col"]


def copy(
    src: BufferLikeType,
    dst: BufferLikeType,
    *,
    coalesced_width: int | None = None,
    disable_tma: bool = False,
    eviction_policy: Literal["evict_normal", "evict_first", "evict_last"] | None = None,
    prefer_instruction: str | None = None,
    annotations: dict | None = None,
    loop_layout: Any | None = None,
) -> tirx.PrimExpr | tirx.Stmt:
    """Copy data between memory regions, with CUDA lowering hints.

    Same semantics as the common :func:`tilelang.language.copy_op.copy`; the
    extra keywords steer how the CUDA backend lowers the copy. They are
    performance hints recorded on the tile op: compiling the same kernel for a
    target that has no use for them leaves the result unchanged.

    Args:
        src: Source memory region (Buffer, BufferLoad or BufferRegion).
        dst: Destination memory region.
        coalesced_width (Optional[int], keyword-only): Width for coalesced
            memory access. Defaults to None.
        disable_tma (bool, keyword-only): Never lower this copy through TMA
            even when the shape and scopes qualify. Defaults to False.
        eviction_policy (Optional[str], keyword-only): L2 cache eviction
            priority for the generated load/store or TMA instruction, one of
            ``"evict_normal"``, ``"evict_first"``, ``"evict_last"``.
        prefer_instruction (Optional[str], keyword-only): Preferred lowering
            instruction category: ``"tma"``, ``"cp_async"`` or ``"sync"``. For
            ``"tma"``, T.copy keeps synchronous copy semantics; global ->
            shared copies lower through TMA with an automatically allocated
            barrier and wait when constraints are satisfied.
        annotations (Optional[dict], keyword-only): Additional annotations
            dict; values in it take precedence over the individual keywords.
        loop_layout (Optional[Fragment], keyword-only): Parallel loop layout
            hint for the SIMT copy path.

    Returns:
        tirx.Call: A handle to the copy operation.
    """
    ann: dict = dict(annotations) if annotations is not None else {}
    if "disable_tma" not in ann and disable_tma:
        ann["disable_tma"] = disable_tma
    if "eviction_policy" not in ann and eviction_policy is not None:
        ann["eviction_policy"] = EVICTION_POLICY_IDS[eviction_policy]
    if "prefer_instruction" not in ann and prefer_instruction is not None:
        ann["prefer_instruction"] = tirx.StringImm(prefer_instruction)
    return _common_copy(
        src,
        dst,
        coalesced_width=coalesced_width,
        annotations=ann or None,
        loop_layout=loop_layout,
    )


def im2col(
    img: BufferLikeType,
    col: BufferLikeType,
    nhw_step: tirx.PrimExpr,
    c_step: tirx.PrimExpr,
    kernel: int,
    stride: int,
    dilation: int,
    pad: int,
    eviction_policy: Literal["evict_normal", "evict_first", "evict_last"] | None = None,
    annotations: dict | None = None,
) -> tirx.PrimExpr:
    """Perform im2col transformation for 2D convolution, with CUDA hints.

    Same semantics as the common :func:`tilelang.language.copy_op.im2col`;
    ``eviction_policy`` is the L2 cache hint consumed by the CUDA TMA im2col
    lowering (ignored by the generic SIMT fallback other targets use).
    """
    return im2col_impl(img, col, nhw_step, c_step, kernel, stride, dilation, pad, eviction_policy=eviction_policy, annotations=annotations)


def bulk_gather_rows(
    ids: tirx.Buffer,
    table: tirx.Buffer,
    out: tirx.Buffer,
    *,
    group: int = 1,
    eviction_policy: Literal["evict_normal", "evict_first", "evict_last"] = "evict_normal",
    vector_ids: bool = False,
) -> tirx.PrimExpr:
    """Gather compact rows on SM90+ with one producer per CTA, including a short last group.

    Use one terminal call in ``T.Kernel(T.ceildiv(count, group), threads=1)``.
    ``ids`` is a 1D vector of valid signed indices in ``[-rows, rows)``.
    ``table`` and ``out`` are compact 2D global buffers with 16-byte aligned
    bases and whole 16-byte rows, with disjoint storage. When ``vector_ids`` is
    enabled, ``ids`` must be 16-byte aligned and ``group`` must consist of
    complete 16-byte index packs.
    """
    from tvm import DataType
    from tilelang.language.builtin import access_ptr

    for buf, rank in ((ids, 1), (table, 2), (out, 2)):
        if not isinstance(buf, tirx.Buffer) or buf.scope() != "global" or len(buf.shape) != rank:
            raise TypeError(f"Expected compact rank-{rank} global buffer")
        if buf.strides:
            stride = 1
            for axis in reversed(range(rank)):
                if not isinstance(buf.strides[axis], tirx.IntImm) or int(buf.strides[axis]) != stride:
                    raise ValueError(f"Expected compact strides, got {buf.strides}")
                if axis:
                    if not isinstance(buf.shape[axis], tirx.IntImm):
                        raise ValueError("Expected static row width")
                    stride *= int(buf.shape[axis])
    if str(ids.dtype) not in ("int32", "int64"):
        raise TypeError("Expected signed 32-bit or 64-bit indices")
    rows, width = table.shape
    count = ids.shape[0]
    if not isinstance(width, tirx.IntImm) or int(width) <= 0:
        raise ValueError("Table width must be a positive compile-time integer")
    if not isinstance(out.shape[1], tirx.IntImm) or int(out.shape[1]) != int(width):
        raise ValueError("Output width must match table width")
    if not (
        count.same_as(out.shape[0])
        or (
            isinstance(count, tirx.IntImm)
            and isinstance(out.shape[0], tirx.IntImm)
            and int(count) == int(out.shape[0])
        )
    ):
        raise ValueError("Output length must match the index count")
    dtype = DataType(table.dtype)
    if out.dtype != table.dtype or dtype.lanes != 1 or dtype.bits not in (8, 16, 32, 64):
        raise TypeError("Expected matching byte-addressable table and output elements")
    size = int(width) * (dtype.bits // 8)
    if size % 16 or type(group) is not int or group < 1 or group * size > 48 * 1024 - 128:
        raise ValueError("Need complete 16-byte rows and a positive group fitting in static shared memory")
    if eviction_policy not in EVICTION_POLICY_IDS:
        raise ValueError("Expected evict_normal, evict_first or evict_last")
    policy = EVICTION_POLICY_IDS[eviction_policy]
    if type(vector_ids) is not bool or (vector_ids and group * DataType(ids.dtype).bits % 128):
        raise ValueError("vector_ids requires a boolean and whole 16-byte ID packs when enabled")
    op = f"tl::bulk_gather_rows<{size}, {group}, {policy}, {int(vector_ids)}>"
    return tirx.call_extern(
        "handle",
        op,
        access_ptr(ids, "r", extent=count),
        access_ptr(table, "r", extent=tirx.Cast("int64", rows) * width),
        access_ptr(out, "w", extent=tirx.Cast("int64", count) * width),
        rows,
        count,
    )
