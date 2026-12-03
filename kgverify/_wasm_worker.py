"""Private fixed-width pipe protocol; invoked by wasm_sandbox in isolated Python."""

import ctypes
import os
import signal
import struct
import sys


VERSION = '51.0.0'
MAGIC = b'\0asm\1\0\0\0'
MAX_ARTIFACT = 64 * 1024
MAX_N = 4096
MAX_BACKING = 1024 * 1024
LINEAR_BYTES = 4 * 1024 * 1024
PROCESS_BYTES = 512 * 1024 * 1024
FUEL = 2_000_000  # Per instantiation and per call; wall time is per job.
SIZE = struct.Struct('<I')
STEP = struct.Struct('<IIIIiiii')  # Three byte lengths, n, two offset/stride pairs


def read_exact(stream, size):
    data = stream.read(size)  # Buffered pipe: fills until size bytes or EOF.
    if len(data) != size:
        raise EOFError
    return data


def validate_step(la, lb, lo, n, ax, ast, bx, bst):
    if not 0 <= n <= MAX_N or lo != 4 * n:
        raise ValueError('invalid output span')
    for required, length, offset, stride in ((True, la, ax, ast), (bool(lb), lb, bx, bst)):
        if not (0 <= length <= MAX_BACKING and length % 4 == 0
                and 0 <= offset <= length // 4 and -(1 << 31) <= stride < (1 << 31)):
            raise ValueError('invalid input span')
        if n and required and not (
                offset < length // 4 and 0 <= offset + (n - 1) * stride < length // 4):
            raise ValueError('input view exceeds backing')
    if not lb and (bx, bst) != (0, 1):
        raise ValueError('invalid absent input')


def _linux_limits(parent_pid):
    import resource

    libc = ctypes.CDLL(None, use_errno=True)
    if libc.prctl(1, signal.SIGKILL, 0, 0, 0) != 0:  # PR_SET_PDEATHSIG
        raise OSError(ctypes.get_errno(), 'cannot bind worker lifetime')
    if os.getppid() != parent_pid:  # Covers death before prctl.
        raise RuntimeError('parent already exited')
    _, hard = resource.getrlimit(resource.RLIMIT_AS)
    cap = PROCESS_BYTES if hard == resource.RLIM_INFINITY else min(PROCESS_BYTES, hard)
    resource.setrlimit(resource.RLIMIT_AS, (cap, cap))
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))


def _serve(source, sink):
    from importlib.metadata import version

    if version('wasmtime') != VERSION:
        raise RuntimeError('unsupported engine')
    import wasmtime as wt

    size, = SIZE.unpack(read_exact(source, SIZE.size))
    if not len(MAGIC) <= size <= MAX_ARTIFACT:
        raise ValueError('invalid module length')
    code = read_exact(source, size)
    if not code.startswith(MAGIC):
        raise ValueError('not a core wasm binary')

    cfg = wt.Config()
    cfg.consume_fuel = True
    cfg.parallel_compilation = False
    cfg.cranelift_opt_level = 'none'
    cfg.wasm_threads = False
    cfg.wasm_exceptions = False
    cfg.wasm_stack_switching = False
    cfg.wasm_gc = False
    cfg.wasm_function_references = False
    cfg.gc_support = False
    cfg.wasm_multi_memory = False
    cfg.wasm_memory64 = False
    cfg.wasm_custom_page_sizes = False
    cfg.max_wasm_stack = 128 * 1024
    cfg.memory_reservation = LINEAR_BYTES
    cfg.memory_guard_size = 64 * 1024
    cfg.memory_reservation_for_growth = 0
    cfg.memory_init_cow = False
    engine = wt.Engine(cfg)
    module = wt.Module(engine, code)  # No native deserialization, WASI, or linker.
    if module.imports:
        raise ValueError('imports forbidden')
    store = wt.Store(engine)
    store.set_limits(memory_size=LINEAR_BYTES, memories=1, instances=1, tables=1,
                     table_elements=1024)
    store.set_fuel(FUEL)
    exports = wt.Instance(store, module, []).exports(store)
    memory, run = exports['memory'], exports['run']
    if not isinstance(memory, wt.Memory) or not isinstance(run, wt.Func):
        raise ValueError('invalid exports')
    signature = run.type(store)
    if signature.params != [wt.ValType.i32()] * 6 or signature.results:
        raise ValueError('invalid run signature')
    sink.write(b'K')
    sink.flush()
    while True:
        header = source.read(STEP.size)
        if not header:
            return
        la, lb, lo, n, ax, ast, bx, bst = STEP.unpack(header)
        validate_step(la, lb, lo, n, ax, ast, bx, bst)
        a, b, out = 16, 16 + la, 16 + la + lb
        needed = out + lo - memory.data_len(store)
        if needed > 0:
            memory.grow(store, (needed + 65535) // 65536)
        buffers = ((a, la), (b, lb), (out, lo))
        for base, length in buffers:
            if length:
                memory.write(store, read_exact(source, length), base)
        store.set_fuel(FUEL)
        run(store, a + 4 * ax, b + 4 * bx if lb else 0, out, n, ast, bst)
        sink.write(b'K')
        for base, length in buffers:
            if length:
                sink.write(memory.read(store, base, base + length))
        sink.flush()


def main():
    if sys.platform == 'linux':
        _linux_limits(int(sys.argv[1]))
    elif sys.platform != 'win32':
        raise RuntimeError('unsupported worker')
    source, sink = sys.stdin.buffer, sys.stdout.buffer
    # Windows parent assigns its job before releasing this gate. On parent
    # death before assignment, the pipe closes without releasing the worker.
    if read_exact(source, 1) != b'G':
        raise ValueError('startup gate')
    sys.path.append(sys.argv[2])  # Trusted installed packages; no site/.pth execution.
    _serve(source, sink)


if __name__ == '__main__':
    try:
        main()
    except Exception:
        # Never relay engine diagnostics, which may contain artifact-controlled text.
        sys.exit(1)
