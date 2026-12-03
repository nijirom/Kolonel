"""Disposable Wasmtime session for one job, with no guest imports or WASI.

The artifact is a core Wasm v1 binary exporting a 32-bit linear ``memory``
and ``run(a, b, out, n, stride_a, stride_b)``: six i32 arguments, no result.
Pointers are byte addresses, strides are in fp32 elements, b=0 denotes unary.
The host owns the prefix starting at byte 16: full a backing, full b backing,
then contiguous output. For a given probe layout these addresses are stable.
The module must allow enough pages for its probe; globals and other memory
persist until the session closes. No expected values are sent to the worker.

``open_session(..., deadline=<absolute monotonic seconds>, config={})`` yields
a synchronous step function; only one call may be in flight. ``capability()``
checks the actual local containment, compiler, ABI and IPC with a trusted
one-element copy. No host paths, engine flags, or limit overrides in config.
The Wasmtime compiler/runtime and OS are trusted; this is not a native-code VM.
"""

from contextlib import contextmanager, ExitStack, suppress
import ctypes
import math
import os
from pathlib import Path
import subprocess
import sys
import sysconfig
import threading
import time

from . import _wasm_worker as wire


_WORKER = Path(wire.__file__).resolve()


class SandboxError(RuntimeError):
    """Worker rejected the module, trapped, or could not establish isolation."""


@contextmanager
def _windows_job(proc):
    """Private, non-inheritable Job Object; committed memory and one process."""
    from ctypes import wintypes as w

    size = ctypes.c_size_t

    class Basic(ctypes.Structure):
        _fields_ = [
            ('per_process_time', ctypes.c_int64), ('per_job_time', ctypes.c_int64),
            ('flags', w.DWORD), ('min_ws', size), ('max_ws', size),
            ('active', w.DWORD), ('affinity', size), ('priority', w.DWORD),
            ('scheduling', w.DWORD),
        ]

    class Extended(ctypes.Structure):
        _fields_ = [
            ('basic', Basic), ('io_counters', ctypes.c_uint64 * 6),
            ('process_memory', size), ('job_memory', size),
            ('peak_process_memory', size), ('peak_job_memory', size),
        ]

    kernel = ctypes.WinDLL('kernel32', use_last_error=True)
    kernel.CreateJobObjectW.argtypes = [ctypes.c_void_p, w.LPCWSTR]
    kernel.CreateJobObjectW.restype = w.HANDLE
    kernel.SetInformationJobObject.argtypes = [w.HANDLE, ctypes.c_int, ctypes.c_void_p, w.DWORD]
    kernel.AssignProcessToJobObject.argtypes = [w.HANDLE, w.HANDLE]
    kernel.CloseHandle.argtypes = [w.HANDLE]
    handle = kernel.CreateJobObjectW(None, None)
    if not handle:
        raise ctypes.WinError(ctypes.get_last_error())
    try:
        limits = Extended()
        # KILL_ON_JOB_CLOSE | JOB_MEMORY | ACTIVE_PROCESS. No breakaway.
        limits.basic.flags = 0x2000 | 0x200 | 0x8
        limits.basic.active = 1
        limits.job_memory = wire.PROCESS_BYTES
        if not kernel.SetInformationJobObject(handle, 9, ctypes.byref(limits), ctypes.sizeof(limits)):
            raise ctypes.WinError(ctypes.get_last_error())
        # Use the already-open process handle; never reopen by a reusable PID.
        if not kernel.AssignProcessToJobObject(handle, int(proc._handle)):
            raise ctypes.WinError(ctypes.get_last_error())
        yield
    finally:
        kernel.CloseHandle(handle)


def _remaining(deadline):
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        raise TimeoutError('wasm session deadline expired')
    return remaining


@contextmanager
def open_session(artifact: bytes, *, deadline: float, config: dict):
    if type(config) is not dict or config:
        raise ValueError('wasm backend requires empty config')
    if type(artifact) is not bytes or len(artifact) > wire.MAX_ARTIFACT or not artifact.startswith(wire.MAGIC):
        raise ValueError('expected a core wasm binary of at most 64 KiB')
    if not math.isfinite(deadline) or deadline - time.monotonic() > threading.TIMEOUT_MAX:
        raise ValueError('invalid session deadline')
    _remaining(deadline)
    if sys.platform not in ('win32', 'linux'):
        raise SandboxError('wasm process containment unavailable')

    windows = sys.platform == 'win32'
    env = {}
    if windows:
        if not os.environ.get('SystemRoot'):
            raise SandboxError('missing Windows system root')
        env['SystemRoot'] = os.environ['SystemRoot']
    if windows and os.environ.get('PROCESSOR_ARCHITECTURE') in ('AMD64', 'ARM64'):
        env['PROCESSOR_ARCHITECTURE'] = os.environ['PROCESSOR_ARCHITECTURE']
    # Avoid a Windows venv launcher spawning the real interpreter outside the
    # newly assigned job. -S also excludes arbitrary site startup hooks.
    cmd = [sys._base_executable, '-I', '-S', '-B', str(_WORKER), str(os.getpid()),
           sysconfig.get_path('platlib')]
    with ExitStack() as cleanup:
        proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                stderr=subprocess.DEVNULL, env=env, cwd=_WORKER.parent,
                                close_fds=True, creationflags=subprocess.CREATE_NO_WINDOW if windows else 0)
        cleanup.callback(proc.stdout.close)

        @cleanup.callback
        def close_input():
            # A killed worker can leave BufferedWriter with an unflushed frame.
            with suppress(OSError):
                proc.stdin.close()
        cleanup.callback(proc.wait)
        cleanup.callback(proc.kill)
        timer = threading.Timer(_remaining(deadline), proc.kill)
        timer.daemon = True
        timer.start()
        cleanup.callback(timer.join)
        cleanup.callback(timer.cancel)

        def check_status():
            status = proc.stdout.read(1)
            _remaining(deadline)
            if status != b'K':
                raise SandboxError('wasm worker rejected request or exited')

        try:
            if windows:
                cleanup.enter_context(_windows_job(proc))
            _remaining(deadline)
            proc.stdin.write(b'G' + wire.SIZE.pack(len(artifact)))
            proc.stdin.write(artifact)
            proc.stdin.flush()
            check_status()
        except OSError as exc:
            _remaining(deadline)
            raise SandboxError('wasm worker startup failed') from exc

        lock = threading.Lock()

        def step(a: bytes, b: bytes, out: bytes, n: int, ax: int, ast: int, bx: int, bst: int):
            _remaining(deadline)
            if any(type(x) is not bytes for x in (a, b, out)):
                raise ValueError('expected byte buffers')
            if any(type(x) is not int for x in (n, ax, ast, bx, bst)):
                raise ValueError('expected integer view parameters')
            lengths = len(a), len(b), len(out)
            args = *lengths, n, ax, ast, bx, bst
            wire.validate_step(*args)
            if not lock.acquire(blocking=False):
                raise SandboxError('concurrent wasm step')
            try:
                if proc.poll() is not None:
                    raise SandboxError('wasm session closed')
                proc.stdin.write(wire.STEP.pack(*args))
                for buf in (a, b, out):
                    proc.stdin.write(buf)
                proc.stdin.flush()
                check_status()
                result = tuple(wire.read_exact(proc.stdout, length) for length in lengths)
                _remaining(deadline)
                return result
            except (OSError, EOFError) as exc:
                proc.kill()
                _remaining(deadline)
                raise SandboxError('incomplete wasm step') from exc
            except BaseException:
                # Even a caller interruption halfway through a frame makes the
                # stream unusable for all subsequent steps.
                proc.kill()
                raise
            finally:
                lock.release()

        yield step


# (memory (export "memory") 1), run copies one i32 from a to out.
_COPY_ONE = bytes.fromhex(
    '0061736d01000000 010a0160067f7f7f7f7f7f00 03020100 0503010001 '
    '071002066d656d6f727902000372756e0000 0a0e010c00200220002802003602000b'
)


def capability(*, deadline=None):
    """Return {available: bool, engine: str}; an unavailable backend is not admitted."""
    if deadline is None:
        deadline = time.monotonic() + 5.0
    try:
        with open_session(_COPY_ONE, deadline=deadline, config={}) as step:
            value = b'\x00\x00\x80\x3f'
            available = step(value, b'', bytes(4), 1, 0, 1, 0, 1) == (value, b'', value)
    except (OSError, RuntimeError, ValueError):
        available = False
    return {'available': available, 'engine': f'wasmtime-{wire.VERSION}'}
