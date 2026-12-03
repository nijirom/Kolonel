"""Capability tests: only first-party, tiny fixtures are compiled here."""

import os
import struct
import sys
import time

import pytest

from kgverify import wasm_sandbox as sandbox
from kgverify import _wasm_worker as wire


def _session(artifact):
    return sandbox.open_session(artifact, deadline=time.monotonic() + 5, config={})


@pytest.fixture
def wasm():
    if sys.platform not in ('win32', 'linux'):
        pytest.skip('no process containment on this OS')
    engine = pytest.importorskip('wasmtime')
    return lambda wat: bytes(engine.wat2wasm(wat))


def _module(body='', *, prefix='', pages='1', params='i32 i32 i32 i32 i32 i32'):
    return f'''(module {prefix} (memory (export "memory") {pages})
        (func (export "run") (param {params}) {body}))'''


def _fp(*values):
    return struct.pack(f'<{len(values)}f', *values)


def _available():
    assert sandbox.capability() == {'available': True, 'engine': 'wasmtime-51.0.0'}


def test_real_capability(wasm):
    _available()
    assert not sandbox.capability(deadline=time.monotonic() - 1)['available']


def test_strided_add_and_complete_backings(wasm):
    wat = _module('''
        (local $i i32)
        (block $done (loop $next
          (br_if $done (i32.ge_u (local.get $i) (local.get 3)))
          (f32.store (i32.add (local.get 2) (i32.shl (local.get $i) (i32.const 2)))
            (f32.add
              (f32.load (i32.add (local.get 0)
                (i32.shl (i32.mul (local.get $i) (local.get 4)) (i32.const 2))))
              (f32.load (i32.add (local.get 1)
                (i32.shl (i32.mul (local.get $i) (local.get 5)) (i32.const 2))))))
          (local.set $i (i32.add (local.get $i) (i32.const 1))) (br $next)))''')
    with _session(wasm(wat)) as step:
        a = _fp(700, -3, 701, 5, 702)
        b = _fp(99, 1, 2, 98)
        assert step(a, b, _fp(8, 8), 2, 1, 2, 2, -1) == (a, b, _fp(-1, 6))
        assert step(a, b, _fp(9, 9), 2, 1, 0, 1, 1) == (a, b, _fp(-2, -1))
        assert step(b'', b'', b'', 0, 0, 1, 0, 1) == (b'', b'', b'')


def test_same_session_state_pointers_prefill_and_input_mutation(wasm):
    wat = _module('''
        (if (local.get 1) (then unreachable))
        (if (global.get $prev) (then
          (if (i32.ne (global.get $prev) (local.get 2)) (then unreachable))))
        (global.set $prev (local.get 2))
        (i32.store (local.get 0) (i32.load (local.get 2)))
        (i32.store (local.get 2) (global.get $calls))
        (global.set $calls (i32.add (global.get $calls) (i32.const 1)))''',
        prefix='(global $prev (mut i32) (i32.const 0)) (global $calls (mut i32) (i32.const 0))')
    code = wasm(wat)
    a = _fp(88, 42, 99)
    for _ in range(2):
        with _session(code) as step:
            for i in range(2):
                out = _fp(10 + i)
                assert step(a, b'', out, 1, 1, 1, 0, 1) == (
                    _fp(88, 10 + i, 99), b'', struct.pack('<I', i))


@pytest.mark.parametrize('bad', [
    b'(module)', b'\x7fELF', b'MZ', b'\x00asm\x0d\0\x01\0',
    wire.MAGIC + bytes(wire.MAX_ARTIFACT), bytearray(wire.MAGIC),
], ids=['text', 'elf', 'pe', 'component', 'oversize', 'mutable'])
def test_binary_only_before_spawn(bad):
    with pytest.raises(ValueError):
        with _session(bad):
            pytest.fail('must not admit non-core or oversized input')


@pytest.mark.parametrize('wat', [
    _module(prefix='(import "wasi_snapshot_preview1" "random_get" (func))'),
    _module(prefix='(import "env" "clock" (global i32))'),
    _module(params='i64'), '(module (memory (export "memory") 1))',
    '(module (func (export "run") (param i32 i32 i32 i32 i32 i32)))',
    _module(pages=str(wire.LINEAR_BYTES // 65536 + 1)),
    _module(prefix='(table 1025 funcref)'),
    _module(prefix='(func $start (loop $loop (br $loop))) (start $start)'),
])
def test_admission_fails_closed(wasm, wat):
    with pytest.raises(sandbox.SandboxError):
        with _session(wasm(wat)):
            pytest.fail('invalid module became ready')


def test_fuel_trap_then_recovery(wasm):
    with _session(wasm(_module('(loop $loop (br $loop))'))) as step:
        with pytest.raises(sandbox.SandboxError):
            step(_fp(1), b'', _fp(0), 1, 0, 1, 0, 1)
    _available()


def test_growth_denied_by_store(wasm):
    code = wasm(_module(f'(i32.store (local.get 2) (memory.grow (i32.const {wire.LINEAR_BYTES // 65536})))'))
    with _session(code) as step:
        a = _fp(1)
        assert step(a, b'', _fp(0), 1, 0, 1, 0, 1) == (a, b'', b'\xff' * 4)


def test_bounded_views(wasm):
    a = _fp(1)
    with _session(wasm(_module())) as step:
        for args in [
                (bytes(wire.MAX_BACKING + 4), b'', a, 1, 0, 1, 0, 1),
                (a, b'', a, 1, 1, 1, 0, 1), (a, b'', a, 1, 0, 1, 0, 0),
                (a, b'', a, 1, 0, 2**31, 0, 1), (a, b'', a, 2, 0, 0, 0, 1),
                (a, b'', bytes(4 * 4097), 4097, 0, 0, 0, 1)]:
            with pytest.raises(ValueError):
                step(*args)
        out = bytes(4 * wire.MAX_N)
        assert step(a, b'', out, wire.MAX_N, 0, 0, 0, 1) == (a, b'', out)


def _instrument_worker(monkeypatch, tmp_path, serve_body):
    """Replace only the candidate phase with trusted instrumentation in a child.

    Production launch flags, OS containment, startup gate and IPC are unchanged.
    No fixture or knob for this purpose exists in the worker protocol.
    """
    path = tmp_path / 'observer.py'
    path.write_text(
        'import runpy, sys, os, ctypes\n'
        f'main = runpy.run_path({str(sandbox._WORKER)!r})["main"]\n'
        'def observe(source, sink):\n'
        + ''.join('    ' + line + '\n' for line in serve_body.splitlines())
        + 'main.__globals__["_serve"] = observe\nmain()\n',
        encoding='utf-8')
    monkeypatch.setattr(sandbox, '_WORKER', path)


@pytest.mark.skipif(sys.platform not in ('win32', 'linux'), reason='no OS isolation')
def test_compiler_phase_has_os_limit_and_no_inherited_secret(monkeypatch, tmp_path, request):
    monkeypatch.setenv('KG_PRIVATE_TEST_TOKEN', 'must-not-be-inherited')
    private = (tmp_path / 'private-handle-marker').open('wb')
    request.addfinalizer(private.close)
    fd = private.fileno()
    os.set_inheritable(fd, True)
    if sys.platform == 'win32':
        import msvcrt
        fd = msvcrt.get_osfhandle(fd)
    _instrument_worker(monkeypatch, tmp_path, f'''
assert 'KG_PRIVATE_TEST_TOKEN' not in os.environ
assert sys.flags.no_site and sys.flags.isolated
cap = {wire.PROCESS_BYTES}
if sys.platform == 'linux':
    import resource
    soft, hard = resource.getrlimit(resource.RLIMIT_AS)
    assert 0 < soft <= hard <= cap
    assert not os.path.realpath('/proc/self/fd/{fd}').endswith('private-handle-marker')
else:
    # Commit without touching pages. Never populate a large resident allocation.
    api = ctypes.WinDLL('kernel32', use_last_error=True)
    name = ctypes.create_unicode_buffer(32768)
    api.GetFinalPathNameByHandleW(ctypes.c_void_p({fd}), name, len(name), 0)
    assert not name.value.endswith('private-handle-marker')
    api.VirtualAlloc.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_ulong, ctypes.c_ulong]
    api.VirtualAlloc.restype = ctypes.c_void_p
    assert api.VirtualAlloc(None, 4096, 0x3000, 4)
    assert not api.VirtualAlloc(None, cap, 0x3000, 4)
sink.write(b'K')
sink.flush()
source.read()
''')
    with _session(wire.MAGIC):
        pass


@pytest.mark.skipif(sys.platform not in ('win32', 'linux'), reason='no OS isolation')
def test_external_kill_before_compilation_ack_then_recovery(wasm, monkeypatch, tmp_path):
    with monkeypatch.context() as patch:
        # A compiler that never returns; no Wasm fuel counter is running yet.
        _instrument_worker(patch, tmp_path, 'source.read()')
        with pytest.raises(TimeoutError):
            with sandbox.open_session(wire.MAGIC, deadline=time.monotonic() + 0.3, config={}):
                pytest.fail('worker that never acknowledged was admitted')
    _available()


@pytest.mark.skipif(sys.platform not in ('win32', 'linux'), reason='no OS isolation')
def test_deadline_kills_a_stalled_step_without_cooperation(monkeypatch, tmp_path):
    _instrument_worker(monkeypatch, tmp_path, '''
import struct
length, = struct.unpack('<I', source.read(4))
source.read(length)
sink.write(b'K')
sink.flush()
source.read()
''')
    with sandbox.open_session(wire.MAGIC, deadline=time.monotonic() + 1, config={}) as step:
        with pytest.raises(TimeoutError):
            step(_fp(1), b'', _fp(0), 1, 0, 1, 0, 1)


@pytest.mark.skipif(sys.platform not in ('win32', 'linux'), reason='no OS isolation')
def test_truncated_worker_response_is_never_an_after_buffer(monkeypatch, tmp_path):
    _instrument_worker(monkeypatch, tmp_path, '''
import struct
length, = struct.unpack('<I', source.read(4))
source.read(length)
sink.write(b'K')
sink.flush()
source.read(32 + 8)
sink.write(b'K' + bytes(3))
sink.flush()
''')
    with _session(wire.MAGIC) as step:
        with pytest.raises(sandbox.SandboxError):
            step(_fp(1), b'', _fp(0), 1, 0, 1, 0, 1)
