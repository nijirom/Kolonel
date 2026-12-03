"""Published artifact ABIs and operator-owned controls; neither is an MCP argument."""
from __future__ import annotations

from hashlib import sha256

CONTRACTS = {f'{backend}-{op}-fp32-v1': (backend, op)
             for backend in ('wasm', 'cuda-vm') for op in ('add', 'relu')}
MAX_ARTIFACT = 65536


def baseline(contract: str) -> bytes:
    """Same ABI and placement as the candidate; never use a host call as a timing baseline."""
    backend, op = CONTRACTS[contract]
    if backend == 'cuda-vm':
        value = 'a[i*sa] + b[i*sb]' if op == 'add' else 'fmaxf(a[i*sa], 0.0f)'
        return ('''extern "C" __global__ void run(const float* a, const float* b, float* out,
                       int n, int sa, int sb) {
            int i = blockIdx.x * blockDim.x + threadIdx.x;
            if (i < n) out[i] = ''' + value + ';\n}\n').encode('ascii')
    from wasmtime import wat2wasm
    def load(ptr: str, stride: str) -> str:
        return f'(f32.load (i32.add (local.get ${ptr}) (i32.mul (local.get $i) (i32.shl (local.get ${stride}) (i32.const 2)))))'
    a = load('a', 'sa')
    value = f'(f32.add {a} {load("b", "sb")})' if op == 'add' else f'(f32.max {a} (f32.const 0))'
    return bytes(wat2wasm(f'''(module (memory (export "memory") 4 4)
      (func (export "run") (param $a i32) (param $b i32) (param $out i32)
                           (param $n i32) (param $sa i32) (param $sb i32)
        (local $i i32)
        (loop $next
          (f32.store (i32.add (local.get $out) (i32.shl (local.get $i) (i32.const 2))) {value})
          (local.set $i (i32.add (local.get $i) (i32.const 1)))
          (br_if $next (i32.lt_u (local.get $i) (local.get $n))))))'''))


def digest(blob: bytes) -> str:
    return sha256(blob).hexdigest()
