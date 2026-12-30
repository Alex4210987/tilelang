import pytest
import torch

import tilelang
import tilelang.language as T
import tilelang.testing


def _is_sm80_or_newer() -> bool:
    if not torch.cuda.is_available():
        return False
    major, _ = torch.cuda.get_device_capability()
    return major >= 8


def _make_absmax_kernel(rows: int, cols: int, dtype: str, threads: int, chains: int, single_use: bool):
    per_thread = cols // threads

    @T.prim_func
    def main(
        x: T.Tensor((rows, cols), dtype),
        out: T.Tensor((rows,), "float32"),
    ):
        with T.Kernel(rows, threads=threads) as bx:
            tx = T.get_thread_binding(0)
            local = T.alloc_local((per_thread,), dtype)
            for i in T.serial(per_thread):
                local[i] = x[bx, tx * per_thread + i]
            local_max = T.local_absmax(local, chains=chains)
            block_max = T.block_absmax_f32(local_max, single_use=single_use)
            if tx == 0:
                out[bx] = block_max

    return main


@pytest.mark.skipif(not _is_sm80_or_newer(), reason="packed absmax requires SM80+")
@pytest.mark.parametrize("dtype_str,torch_dtype", [("bfloat16", torch.bfloat16), ("float16", torch.float16)])
@pytest.mark.parametrize("threads,per_thread,chains", [(32, 8, 1), (128, 16, 2), (256, 32, 4), (128, 6, 1)])
@pytest.mark.parametrize("single_use", [False, True])
def test_local_and_block_absmax_matches_reference(dtype_str, torch_dtype, threads, per_thread, chains, single_use):
    rows = 16
    cols = threads * per_thread
    kernel = tilelang.compile(
        _make_absmax_kernel(rows, cols, dtype_str, threads, chains, single_use),
        out_idx=[-1],
        target="cuda",
    )
    x = torch.randn((rows, cols), device="cuda", dtype=torch_dtype) * 5.0
    x[0].zero_()
    x[0, 0] = -0.0
    x[1, cols - 1] = -64.0
    x[2, 3] = float("-inf")
    out = kernel(x)
    ref = x.float().abs().amax(dim=-1)
    assert torch.equal(out, ref)


@pytest.mark.skipif(not _is_sm80_or_newer(), reason="block_absmax_f32 requires SM80+")
@pytest.mark.parametrize("threads", [32, 128, 256])
def test_block_absmax_f32_propagates_nan(threads):
    @T.prim_func
    def main(x: T.Tensor((2, threads), "float32"), out: T.Tensor((2,), "float32")):
        with T.Kernel(2, threads=threads) as bx:
            tx = T.get_thread_binding(0)
            v = T.block_absmax_f32(x[bx, tx])
            if tx == 0:
                out[bx] = v

    kernel = tilelang.compile(main, out_idx=[-1], target="cuda")
    x = torch.randn((2, threads), device="cuda", dtype=torch.float32)
    x[0, threads // 2] = float("nan")
    x[1, threads - 1] = -123.5
    out = kernel(x)
    assert torch.isnan(out[0]).item()
    assert out[1].item() == x[1].abs().max().item()


def test_packed_absmax_validation_errors():
    with pytest.raises(TypeError, match="even-length"):

        @T.prim_func
        def odd_len(out: T.Tensor((1,), "float32")):
            with T.Kernel(1, threads=32):
                v = T.alloc_local((3,), "bfloat16")
                out[0] = T.local_absmax(v)

    with pytest.raises(ValueError, match="power of two"):

        @T.prim_func
        def bad_chains(out: T.Tensor((1,), "float32")):
            with T.Kernel(1, threads=32):
                v = T.alloc_local((8,), "bfloat16")
                out[0] = T.local_absmax(v, chains=3)


if __name__ == "__main__":
    tilelang.testing.main()
