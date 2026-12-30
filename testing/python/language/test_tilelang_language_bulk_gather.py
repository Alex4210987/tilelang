import pytest
import torch

import tilelang
import tilelang.language as T
import tilelang.testing


def _is_sm90_or_newer() -> bool:
    if not torch.cuda.is_available():
        return False
    major, _ = torch.cuda.get_device_capability()
    return major >= 9


def _make_bulk_gather_kernel(
    rows: int,
    count: int,
    width: int,
    dtype: str,
    idx_dtype: str,
    group: int,
    eviction_policy: str = "evict_normal",
    vector_ids: bool = False,
):
    @T.prim_func
    def main(
        ids: T.Tensor((count,), idx_dtype),
        table: T.Tensor((rows, width), dtype),
        out: T.Tensor((count, width), dtype),
    ):
        with T.Kernel(T.ceildiv(count, group), threads=1):
            T.bulk_gather_rows(
                ids,
                table,
                out,
                group=group,
                eviction_policy=eviction_policy,
                vector_ids=vector_ids,
            )

    return main


@pytest.mark.skipif(not _is_sm90_or_newer(), reason="bulk_gather_rows requires SM90+")
@pytest.mark.parametrize(
    "dtype_str,torch_dtype",
    [
        ("bfloat16", torch.bfloat16),
        ("float16", torch.float16),
        ("float32", torch.float32),
        ("int8", torch.int8),
    ],
)
@pytest.mark.parametrize("idx_dtype_str,torch_idx_dtype", [("int32", torch.int32), ("int64", torch.int64)])
def test_bulk_gather_rows_dtypes_and_negative_indices(dtype_str, torch_dtype, idx_dtype_str, torch_idx_dtype):
    rows, count, width, group = 64, 19, 128, 4
    kernel = tilelang.compile(
        _make_bulk_gather_kernel(rows, count, width, dtype_str, idx_dtype_str, group),
        out_idx=[-1],
        target="cuda",
    )
    if torch_dtype == torch.int8:
        table = torch.randint(-128, 127, (rows, width), device="cuda", dtype=torch_dtype)
    else:
        table = torch.randn((rows, width), device="cuda", dtype=torch_dtype)
    ids = torch.randint(-rows, rows, (count,), device="cuda", dtype=torch_idx_dtype)
    out = kernel(ids, table)
    ref = table[ids.to(torch.long)]
    assert torch.equal(out, ref)


@pytest.mark.skipif(not _is_sm90_or_newer(), reason="bulk_gather_rows requires SM90+")
@pytest.mark.parametrize("eviction_policy", ["evict_normal", "evict_first", "evict_last"])
@pytest.mark.parametrize("vector_ids", [False, True])
def test_bulk_gather_rows_policies_and_vector_ids(eviction_policy, vector_ids):
    rows, count, width, group = 256, 37, 256, 4
    kernel = tilelang.compile(
        _make_bulk_gather_kernel(
            rows,
            count,
            width,
            "bfloat16",
            "int32",
            group,
            eviction_policy=eviction_policy,
            vector_ids=vector_ids,
        ),
        out_idx=[-1],
        target="cuda",
    )
    table = torch.randn((rows, width), device="cuda", dtype=torch.bfloat16)
    ids = torch.randint(-rows, rows, (count,), device="cuda", dtype=torch.int32)
    out = kernel(ids, table)
    assert torch.equal(out, table[ids.to(torch.long)])


def test_bulk_gather_rows_validation_errors():
    with pytest.raises(ValueError, match="16-byte"):
        _make_bulk_gather_kernel(32, 8, 6, "bfloat16", "int32", group=1)

    with pytest.raises(ValueError, match="evict_normal"):
        _make_bulk_gather_kernel(32, 8, 64, "bfloat16", "int32", group=1, eviction_policy="bad")

    with pytest.raises(ValueError, match="vector_ids"):
        _make_bulk_gather_kernel(32, 8, 64, "bfloat16", "int32", group=2, vector_ids=True)


if __name__ == "__main__":
    tilelang.testing.main()
