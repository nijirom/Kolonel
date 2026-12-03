"""The two reviewed Phase 2 GPU kernels. Import only for GPU work."""
import torch
import triton
import triton.language as tl


# One warp per program. The Phase 1 tail witness (35) spans two programs.
_BLOCK = 32
_DEVICE = torch.device('cuda:0')


@triton.jit
def _add(X, Y, OUT, N, SX, SY, BLOCK: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    valid = i < N
    x = tl.load(X + i * SX, mask=valid, other=0.)
    y = tl.load(Y + i * SY, mask=valid, other=0.)
    tl.store(OUT + i, x + y, mask=valid)


@triton.jit
def _relu(X, OUT, N, SX, BLOCK: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    valid = i < N
    x = tl.load(X + i * SX, mask=valid, other=0.)
    tl.store(OUT + i, tl.maximum(x, 0.), mask=valid)


def launch(op: str, xs: tuple[torch.Tensor, ...], out: torch.Tensor, *, warmup: bool = False) -> None:
    """Dispatch an admitted FP32 vector case on cuda:0's current stream.

    Tensor pointers already include their storage offsets. Pass the actual views
    (also for compile-only lookup) so Triton sees their strides and alignment.
    Domain/value checks belong to the caller, outside the measured region.
    """
    if op not in ('add', 'relu') or len(xs) != (2 if op == 'add' else 1):
        raise ValueError('unsupported operation or wrong input arity')
    if out.device != _DEVICE or out.dtype != torch.float32 or out.ndim != 1 or not out.is_contiguous():
        raise ValueError('expected contiguous FP32 output vector on cuda:0')
    if any(x.device != _DEVICE or x.dtype != torch.float32 or x.shape != out.shape or x.stride(0) <= 0 for x in xs):
        raise ValueError('expected matching positive-stride FP32 inputs on cuda:0')
    if torch.cuda.current_device() != 0:
        raise ValueError('cuda:0 must be the current device')
    n = out.numel()
    if not 1 <= n <= 4096:
        raise ValueError('expected vector length 1..4096')
    grid = (triton.cdiv(n, _BLOCK),)
    if op == 'add':
        kernel, args = _add, (*xs, out, n, xs[0].stride(0), xs[1].stride(0), _BLOCK)
    else:
        kernel, args = _relu, (xs[0], out, n, xs[0].stride(0), _BLOCK)
    if warmup:
        kernel.warmup(*args, grid=grid, num_warps=1)
    else:
        kernel[grid](*args, num_warps=1)
