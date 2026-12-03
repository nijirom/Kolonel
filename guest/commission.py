"""Host-only offline gate. No candidate source, public RPC, or arbitrary QEMU arguments."""

import argparse
import json
from pathlib import Path
import signal
import struct
import time

from kgverify import vm_sandbox as vm


_ADD = b'''extern "C" __global__ void run(const float *a, const float *b,
float *out, int n, int sa, int sb) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = a[i*sa] + b[i*sb];
}'''


class _Killed(Exception):
    pass


def _control(fd, lock, bdf, deadline, *, interrupt=False):
    try:
        with vm._boot(_ADD, bdf, fd, deadline, lock) as (step, p):
            for v in (2., -4., 2.):
                a = struct.pack("<4f", 77., v, 88., 5.)
                b = struct.pack("<2f", 1., 3.)
                want = struct.pack("<2f", v + 1., 8.)
                if step(a, b, b"\xff" * 8, 2, 1, 2, 0, 1) != (a, b, want):
                    raise vm.Unavailable("known-control readback failed")
            if interrupt:
                # Stop consuming without requesting cleanup. Only the real host
                # watchdog can terminate this idle, live guest at the deadline.
                left = vm._remaining(deadline)
                if p.poll() is not None or p.wait(timeout=left + 2.) != -signal.SIGKILL \
                        or time.monotonic() < deadline:
                    raise vm.Unavailable("deadline kill not confirmed")
                raise _Killed
    except _Killed:
        pass


def _offline(cfg, mode):
    def deadline():
        return time.monotonic() + vm._SESSION_SECONDS

    with vm._claim(cfg, deadline(), accepted=False) as (state, fd, lock, receipt):
        bdf = cfg["gpu_bdf"]
        if mode == "commission":
            try:
                Path(cfg["acceptance"]).lstat()
            except FileNotFoundError:
                pass
            else:
                raise vm.Unavailable("withdraw existing acceptance before commissioning")
            vm._arm(state)
            started = time.monotonic()
            _control(fd, lock, bdf, deadline())
            short_budget = min(vm._SESSION_SECONDS, 2 * (time.monotonic() - started) + 2.)
            vm._reset(bdf, deadline(), lock)
            _control(fd, lock, bdf, time.monotonic() + short_budget, interrupt=True)
        # Exercise the same admission guard used by hardware()/open_session().
        # Manual recover must start dirty, and must leave the marker intact on
        # every failure, including a failed reset or incorrect post-reset data.
        try:
            vm._clean(state)
        except vm.Unavailable:
            pass
        else:
            raise vm.Unavailable("no quarantined GPU to recover")
        recovery_deadline = deadline()
        vm._reset(bdf, recovery_deadline, lock)
        _control(fd, lock, bdf, recovery_deadline)
        vm._reset(bdf, recovery_deadline, lock)
        vm._remaining(recovery_deadline)
        vm._disarm(state)
        return receipt if mode == "commission" else None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("commission", "recover"))
    parser.add_argument("config", type=Path)
    args = parser.parse_args()
    if not args.config.is_absolute():
        parser.error("config must be an absolute operator path")
    vm._trusted(args.config)
    with args.config.open("rb") as f:
        raw = f.read(8193)
    vm._require(len(raw) <= 8192, "oversize operator configuration")
    result = _offline(vm._config(json.loads(raw)), args.mode)
    if result is not None:
        print(json.dumps(result, sort_keys=True))


if __name__ == "__main__":
    main()
