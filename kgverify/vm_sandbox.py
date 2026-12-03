"""Disposable Linux KVM/VFIO worker. The public API never executes CUDA on the host."""

from __future__ import annotations

from contextlib import ExitStack, contextmanager
import ctypes
import errno
import hashlib
import json
import math
import os
from pathlib import Path, PurePosixPath
import platform
import re
import select
import signal
import stat
import struct
import subprocess
import sys
import threading
import time


_QEMU = Path("/usr/bin/qemu-system-x86_64")
_STATE = PurePosixPath("/var/lib/kernelguard/vfio")
_SYS = Path("/sys/bus/pci/devices")
_FIELDS = {"image", "image_sha256", "gpu_bdf", "state_dir", "acceptance"}
_BDF = re.compile(r"[0-9a-f]{4}:[0-9a-f]{2}:[01][0-9a-f]\.[0-7]")
_HELLO = b"KGCUDA1\n"
_STEP = struct.Struct("<IIIIiiii")
_MAX_N = 4096
_BACKING = 1 << 20
_SESSION_SECONDS = 180
_HERE = str(Path(__file__).resolve())
_PYTHON = Path(sys.executable).resolve()


class Unavailable(RuntimeError):
    """Public diagnostics deliberately contain neither operator paths nor guest text."""


def _require(ok, reason):
    if not ok:
        raise Unavailable(reason)


@contextmanager
def _check(reason):
    try:
        yield
    except TimeoutError:
        raise
    except (OSError, ValueError, KeyError, subprocess.SubprocessError) as e:
        raise Unavailable(reason) from e


def _remaining(deadline):
    left = deadline - time.monotonic()
    if left <= 0:
        raise TimeoutError("VM deadline expired")
    return left


def _trusted(path, *, directory=False):
    """Only real, root-owned entries under non-writable real, root-owned parents."""
    for parent in (*reversed(path.parents), path):
        st = parent.lstat()
        kind = stat.S_ISDIR if parent != path or directory else stat.S_ISREG
        _require(st.st_uid == 0 and not st.st_mode & 0o022 and kind(st.st_mode),
                 "unsafe operator path")


def _config(config):
    _require(type(config) is dict and set(config) == _FIELDS, "VM not configured")
    _require(all(type(v) is str for v in config.values()), "invalid VM configuration")
    bdf = config["gpu_bdf"]
    _require(_BDF.fullmatch(bdf) and re.fullmatch("[0-9a-f]{64}", config["image_sha256"]),
             "invalid device or image identity")
    for field in ("image", "acceptance", "state_dir"):
        p = PurePosixPath(config[field])
        _require(p.root == "/" and ".." not in p.parts and str(p) == config[field]
                 and "\0" not in config[field],
                 "operator paths must be canonical")
    _require(PurePosixPath(config["state_dir"]) == _STATE / bdf, "noncanonical device state")
    return config


def _native(deadline):
    _require(sys.platform == "linux" and platform.machine() == "x86_64", "native Linux x86_64 required")
    _require(os.getuid() == os.geteuid() != 0, "dedicated unprivileged service required")
    caps = dict(line.split(":", 1) for line in Path("/proc/self/status").read_text().splitlines()
                if ":" in line)
    _require(all(int(caps[k], 16) == 0 for k in ("CapEff", "CapPrm", "CapAmb"))
             and caps["NoNewPrivs"].strip() == "1", "capability-free NoNewPrivileges service required")
    detect = Path("/usr/bin/systemd-detect-virt")
    _trusted(detect)
    # systemd returns 1 AND prints "none" on bare metal. Errors aren't evidence.
    try:
        r = subprocess.run([detect], stdin=subprocess.DEVNULL, capture_output=True,
                           timeout=min(1., _remaining(deadline)),
                           env={"LC_ALL": "C", "PATH": "/usr/bin:/bin"}, cwd="/")
    except subprocess.TimeoutExpired:
        _remaining(deadline)
        raise Unavailable("bare metal detection unavailable") from None
    _require((r.returncode, r.stdout.strip(), r.stderr) == (1, b"none", b"")
             and "microsoft" not in platform.release().lower(), "bare metal required")
    cg = Path("/proc/self/cgroup").read_text().strip().split("::")
    _require(len(cg) == 2 and cg[0] == "0" and cg[1].startswith("/") and ".." not in Path(cg[1]).parts,
             "dedicated cgroup v2 service required")
    leaf = Path("/sys/fs/cgroup") / cg[1].lstrip("/")
    cpu = (leaf / "cpu.max").read_text().split()
    mem = (leaf / "memory.max").read_text().strip()
    tasks = (leaf / "pids.max").read_text().strip()
    _require(len(cpu) == 2 and cpu[0].isdecimal() and cpu[1].isdecimal()
             and 0 < int(cpu[0]) <= 2 * int(cpu[1])
             and mem.isdecimal() and 0 < int(mem) <= 6 << 30
             and tasks.isdecimal() and 0 < int(tasks) <= 256, "bounded service cgroup required")


def _vfio(bdf):
    import fcntl

    dev = _SYS / bdf
    group = (dev / "iommu_group").resolve(strict=True)
    _require(re.fullmatch(r"[0-9]+", group.name) and group.parent == Path("/sys/kernel/iommu_groups")
             and sorted(p.name for p in (group / "devices").iterdir()) == [bdf],
             "dedicated singleton IOMMU group required")
    _require((dev / "driver").resolve(strict=True) == Path("/sys/bus/pci/drivers/vfio-pci")
             and (dev / "vendor").read_text().strip() == "0x10de"
             and (dev / "class").read_text().strip()[:4] == "0x03"
             and sorted(p.name for p in _SYS.glob(bdf[:-1] + "*")) == [bdf]
             and not (dev / "physfn").exists() and not (dev / "sriov_totalvfs").exists()
             and (not (dev / "boot_vga").exists() or (dev / "boot_vga").read_text().strip() == "0"),
             "exclusive non-boot NVIDIA display function required")
    _require((dev / "reset_method").read_text().split() == ["flr"]
             and os.access(dev / "reset", os.W_OK), "exclusive writable FLR required")
    group_node = Path("/dev/vfio") / group.name
    for path, kind in ((group_node, stat.S_ISCHR), (dev / "reset", stat.S_ISREG)):
        st = path.lstat()
        _require(kind(st.st_mode) and st.st_uid == 0 and st.st_gid == os.getegid()
                 and not st.st_mode & 0o007, "private service group device permissions required")
        try:
            os.getxattr(path, "system.posix_acl_access")
        except OSError as e:
            if e.errno not in (errno.ENODATA, errno.ENOTSUP):
                raise
        else:
            raise Unavailable("extended device access ACL not allowed")
    cmd = Path("/proc/cmdline").read_text().split()
    _require(not any(s.startswith("pcie_acs_override") or s in ("iommu=off", "intremap=off")
                     for s in cmd), "unsafe IOMMU configuration")
    for module, param in (("vfio", "enable_unsafe_noiommu_mode"),
                          ("vfio_iommu_type1", "allow_unsafe_interrupts")):
        _require((Path("/sys/module") / module / "parameters" / param).read_text().strip() in ("N", "0"),
                 "unsafe VFIO mode")
    # Legacy VFIO group API, not cdev/no-IOMMU. Opening the group requires exclusive
    # kernel ownership. QEMU acquires it anew; an intervening claim fails closed.
    with open("/dev/kvm", "rb+", buffering=0) as kvm, \
            open("/dev/vfio/vfio", "rb+", buffering=0) as vfio, \
            open(group_node, "rb+", buffering=0) as grp:
        _require(fcntl.ioctl(kvm, 0xAE00) == 12, "KVM API unavailable")
        _require(fcntl.ioctl(vfio, 0x3B64) == 0 and fcntl.ioctl(vfio, 0x3B65, 1) > 0,
                 "VFIO type1 IOMMU unavailable")
        _, flags = struct.unpack("=II", fcntl.ioctl(grp, 0x3B67, struct.pack("=II", 8, 0)))
        _require(flags == 1, "VFIO group unavailable or already attached")
    return group.name


def _verity(fd):
    import fcntl

    # FS_IOC_MEASURE_VERITY, struct fsverity_digest { u16 algorithm, size; u8 digest[]; }.
    buf = bytearray(struct.pack("=HH", 0, 64) + bytes(64))
    fcntl.ioctl(fd, 0xC0046686, buf, True)
    _require(struct.unpack_from("=HH", buf) == (1, 32), "SHA-256 fs-verity image required")
    return buf[4:36].hex()


def _receipt(cfg, group, deadline):
    digest = hashlib.sha256()
    with _QEMU.open("rb") as f:
        while chunk := f.read(1 << 20):
            _remaining(deadline)
            digest.update(chunk)
    dev = _SYS / cfg["gpu_bdf"]
    return {"gate": "kgcuda-v1-control-kill-flr-control", "boot": Path(
        "/proc/sys/kernel/random/boot_id").read_text().strip(), "kernel": platform.release(),
        "group": group, "qemu_sha256": digest.hexdigest(), "config": dict(cfg),
        "worker_sha256": hashlib.sha256(Path(_HERE).read_bytes()).hexdigest(),
        "pci_ids": [(dev / k).read_text().strip() for k in
                    ("vendor", "device", "subsystem_vendor", "subsystem_device", "revision")],
        "uid": os.geteuid()}


def _accepted(path, expected):
    _trusted(path)
    with path.open("rb") as f:
        raw = f.read(8193)
    _require(len(raw) <= 8192 and json.loads(raw) == expected, "current hardware acceptance required")


@contextmanager
def _claim(cfg, deadline, *, accepted):
    import fcntl

    cfg = _config(cfg)
    with _check("bare-metal identity or cgroup controls unavailable"):
        _native(deadline)
    with ExitStack() as stack:
        with _check("device reservation state unavailable"):
            state = Path(cfg["state_dir"])
            _trusted(state.parent, directory=True)
            st = state.lstat()
            _require(stat.S_ISDIR(st.st_mode) and st.st_uid == os.geteuid()
                     and stat.S_IMODE(st.st_mode) == 0o700, "unsafe device state directory")
            lock = os.open(state / "lock", os.O_NOFOLLOW | os.O_RDWR | os.O_CLOEXEC | os.O_NONBLOCK)
            stack.callback(os.close, lock)
            st = os.fstat(lock)
            _require(stat.S_ISREG(st.st_mode) and st.st_nlink == 1 and st.st_uid == os.geteuid()
                     and stat.S_IMODE(st.st_mode) == 0o600, "unsafe device lock")
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                raise Unavailable("GPU already reserved") from None
            if accepted:
                _clean(state)
        with _check("exclusive KVM/VFIO group or reset controls unavailable"):
            group = _vfio(cfg["gpu_bdf"])
        with _check("operator files or fs-verity pin unavailable"):
            image = Path(cfg["image"])
            _trusted(image)
            _trusted(_QEMU)
            _trusted(Path(_HERE))
            _trusted(_PYTHON)
            _trusted(Path(cfg["acceptance"]).parent, directory=True)
            fd = os.open(image, os.O_RDONLY | os.O_CLOEXEC | os.O_NOFOLLOW)
            stack.callback(os.close, fd)
            _require(_verity(fd) == cfg["image_sha256"], "pinned guest image mismatch")
            receipt = _receipt(cfg, group, deadline)
        if accepted:
            with _check("current hardware acceptance required"):
                _accepted(Path(cfg["acceptance"]), receipt)
        _remaining(deadline)
        yield state, fd, lock, receipt


def _admitted_hardware(receipt):
    encoded = json.dumps(receipt, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("ascii")
    vendor, device = receipt["pci_ids"][:2]
    return {"backend": "vm", "available": True, "device": "dedicated NVIDIA GPU",
            "pci_vendor_id": vendor, "pci_device_id": device,
            "placement_sha256": hashlib.sha256(encoded).hexdigest(),
            "reason": "accepted dedicated VFIO GPU"}


def hardware(config=None):
    """Probe admission without launching QEMU, resetting a device, or creating state."""
    try:
        _config(config)
        if sys.platform != "linux":
            raise Unavailable("native Linux x86_64 required")
        with _claim(config, time.monotonic() + 3, accepted=True) as (_, _, _, receipt):
            return _admitted_hardware(receipt)
    except Unavailable as e:
        reason = str(e)
    except (OSError, ValueError, KeyError, subprocess.SubprocessError, ImportError):
        reason = "VM admission checks unavailable"
    return {"backend": "vm", "available": False, "reason": reason}


def _sync_dir(state):
    fd = os.open(state, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _clean(state):
    try:
        (state / "quarantine").lstat()
    except FileNotFoundError:
        return
    raise Unavailable("GPU quarantined; offline recovery required")


def _arm(state):
    # Crash/power loss must never convert "possibly in use" to "available".
    _clean(state)
    fd = os.open(state / "quarantine", os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)
    _sync_dir(state)


def _disarm(state):
    (state / "quarantine").unlink()
    _sync_dir(state)


def _argv(bdf, image_fd):
    return [str(_QEMU), "-no-user-config", "-nodefaults", "-machine", "q35,accel=kvm",
            "-cpu", "host", "-smp", "2", "-m", "2048", "-no-reboot", "-display", "none",
            "-vga", "none", "-nic", "none", "-monitor", "none", "-serial", "none",
            "-parallel", "none", "-sandbox", "on,obsolete=deny,elevateprivileges=deny,spawn=deny,resourcecontrol=deny",
            "-add-fd", f"fd={image_fd},set=1", "-drive",
            "file=/dev/fdset/1,format=raw,if=none,id=os,readonly=on",
            "-device", "virtio-blk-pci,drive=os,bootindex=1", "-device", f"vfio-pci,host={bdf},rombar=0",
            "-chardev", "stdio,id=wire,signal=off,mux=off", "-device", "virtio-serial-pci",
            "-device", "virtserialport,chardev=wire,name=kgverify.v1"]


def _child(mode, parent, budget, args):
    import resource

    # No preexec_fn in the threaded parent. This isolated interpreter becomes
    # QEMU; the kernel kills it if the launching parent thread disappears.
    libc = ctypes.CDLL(None, use_errno=True)
    if libc.prctl(1, signal.SIGKILL, 0, 0, 0) != 0 or os.getppid() != parent:
        return 2
    # QEMU may ftruncate an anonymous memory backing; a zero FSIZE limit
    # would reject legitimate RAM setup even though the only guest disk is RO.
    for what, cap in ((resource.RLIMIT_CORE, 0), (resource.RLIMIT_FSIZE, 3 << 30),
                      (resource.RLIMIT_AS, 12 << 30), (resource.RLIMIT_CPU, 2 * budget + 2)):
        _, hard = resource.getrlimit(what)
        limit = cap if hard == resource.RLIM_INFINITY else min(cap, hard)
        resource.setrlimit(what, (limit, limit))
    if mode == "_qemu" and len(args) == 2 and _BDF.fullmatch(args[0]) and args[1].isdecimal():
        fd = int(args[1])
        if fd >= 3:
            os.execv(_QEMU, _argv(args[0], fd))
    if mode == "_reset" and len(args) == 1 and _BDF.fullmatch(args[0]):
        with (_SYS / args[0] / "reset").open("wb", buffering=0) as f:
            return 0 if f.write(b"1") == 1 else 1
    return 2


def _spawn(mode, args, deadline, lock, *, image_fd=None):
    wire = image_fd is not None
    return subprocess.Popen([_PYTHON, "-I", "-S", _HERE, mode, str(os.getpid()),
                             str(math.ceil(_remaining(deadline))), *args],
                            cwd="/", env={"PATH": "/usr/bin:/bin", "HOME": "/nonexistent", "LC_ALL": "C"},
                            close_fds=True, pass_fds=(lock, image_fd) if wire else (lock,),
                            stdin=subprocess.PIPE if wire else subprocess.DEVNULL,
                            stdout=subprocess.PIPE if wire else subprocess.DEVNULL,
                            stderr=subprocess.DEVNULL, bufsize=0, start_new_session=True)


def _stop(p, deadline):
    p.kill()
    try:
        p.wait(timeout=max(0, deadline - time.monotonic()))
    except subprocess.TimeoutExpired:
        # A VFIO/reset ioctl may be stuck in the kernel. Leave the marker in
        # place. No recovery attempt races an unconfirmed process exit.
        threading.Thread(target=p.wait, daemon=True).start()
        raise TimeoutError("worker teardown unconfirmed; GPU quarantined") from None


def _reset(bdf, deadline, lock):
    _remaining(deadline)
    _vfio(bdf)
    p = _spawn("_reset", [bdf], deadline, lock)
    try:
        rc = p.wait(timeout=_remaining(deadline))
        _require(rc == 0, "device recovery failed")
    except subprocess.TimeoutExpired:
        raise TimeoutError("device reset deadline expired") from None
    finally:
        if p.poll() is None:
            _stop(p, deadline)
    _vfio(bdf)


def _shape(a, b, out, n, ax, ast, bx, bst):
    if (any(type(x) is not int or not -(1 << 31) <= x < (1 << 31) for x in (n, ax, ast, bx, bst))
            or not 0 <= n <= _MAX_N or any(type(x) is not bytes for x in (a, b, out))
            or len(out) != n * 4 or any(len(x) > _BACKING or len(x) % 4 for x in (a, b))):
        raise ValueError("invalid VM step extent")
    b_valid = _in_bounds(len(b), n, bx, bst) if b else (bx, bst) == (0, 1)
    if not _in_bounds(len(a), n, ax, ast) or not b_valid:
        raise ValueError("invalid VM input view")


def _in_bounds(size, n, x, s):
    elements = size // 4
    return 0 <= x <= elements if n == 0 else (0 <= x < elements and 0 <= x + (n - 1) * s < elements)


class _Wire:
    def __init__(self, rd, wr, deadline):
        self.rd = rd
        self.wr = wr
        self.deadline = deadline
        for fd in (self.rd, self.wr):
            os.set_blocking(fd, False)
        self.readable = select.poll()
        self.readable.register(self.rd, select.POLLIN)
        self.writable = select.poll()
        self.writable.register(self.wr, select.POLLOUT)

    def ready(self, poller):
        while not poller.poll(math.ceil(_remaining(self.deadline) * 1000)):
            _remaining(self.deadline)
        _remaining(self.deadline)

    def send(self, data):
        view = memoryview(data)
        while view:
            self.ready(self.writable)
            try:
                sent = os.write(self.wr, view)
            except BlockingIOError:
                continue
            except BrokenPipeError:
                _remaining(self.deadline)
                raise Unavailable("VM transport closed") from None
            _require(sent > 0, "VM transport closed")
            view = view[sent:]

    def recv(self, size):
        # Sizes are derived exclusively from the trusted request, never from a guest length.
        buf = bytearray(size)
        view = memoryview(buf)
        while view:
            self.ready(self.readable)
            try:
                read = os.readv(self.rd, [view])
            except BlockingIOError:
                continue
            _require(read > 0, "VM transport closed")
            view = view[read:]
        return bytes(buf)

    def ok(self):
        _require(self.recv(1) == b"K", "guest rejected request")


@contextmanager
def _boot(artifact, bdf, image_fd, deadline, lock):
    p = _spawn("_qemu", [bdf, str(image_fd)], deadline, lock, image_fd=image_fd)
    # Independent of the oracle/consumer returning to the context manager.
    timer = threading.Timer(max(0, deadline - time.monotonic()), p.kill)
    timer.daemon = True
    try:
        timer.start()
        wire = _Wire(p.stdout.fileno(), p.stdin.fileno(), deadline)
        _require(wire.recv(len(_HELLO)) == _HELLO, "guest protocol unavailable")
        wire.send(struct.pack("<I", len(artifact)))
        wire.send(artifact)
        wire.ok()
        live = True
        guard = threading.Lock()
        budget = 128 << 20

        def step(a, b, out, n, ax, ast, bx, bst):
            nonlocal live, budget
            if not guard.acquire(blocking=False):
                raise RuntimeError("concurrent VM step")
            try:
                _require(live, "VM session closed")
                _shape(a, b, out, n, ax, ast, bx, bst)
                cost = len(a) + len(b) + len(out) + 1
                _require(cost <= budget, "VM readback budget exhausted")
                budget -= cost
                try:
                    wire.send(b"R" + _STEP.pack(len(a), len(b), len(out), n, ax, ast, bx, bst))
                    for data in (a, b, out):
                        wire.send(data)
                    wire.ok()
                    return wire.recv(len(a)), wire.recv(len(b)), wire.recv(len(out))
                except BaseException:
                    live = False
                    raise
            finally:
                guard.release()

        try:
            yield step, p
            with guard:
                _require(live, "VM transport failed")
                live = False
                wire.send(b"Q")
                wire.ok()  # CUDA context destroyed before guest acknowledges.
        finally:
            with guard:
                live = False
    finally:
        timer.cancel()
        try:
            _stop(p, deadline)
        finally:
            p.stdin.close()
            p.stdout.close()


@contextmanager
def open_session(artifact: bytes, *, deadline: float, config: dict):
    if type(artifact) is not bytes or not 0 < len(artifact) <= 65536 or b"\0" in artifact:
        raise ValueError("invalid CUDA source extent")
    if type(deadline) not in (int, float) or not math.isfinite(deadline):
        raise ValueError("finite monotonic deadline required")
    deadline = min(deadline, time.monotonic() + _SESSION_SECONDS)
    _remaining(deadline)
    if sys.platform != "linux":
        raise Unavailable("native Linux x86_64 required")
    config = _config(config).copy()
    with _claim(config, deadline, accepted=True) as (state, fd, lock, _):
        _arm(state)
        bdf = config["gpu_bdf"]
        with _boot(artifact, bdf, fd, deadline, lock) as (step, _):
            yield step
        _reset(bdf, deadline, lock)
        _remaining(deadline)
        _disarm(state)


if __name__ == "__main__":
    if len(sys.argv) < 5 or sys.argv[1] not in ("_qemu", "_reset"):
        raise SystemExit("use the offline guest/commission.py for operator actions")
    raise SystemExit(_child(sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4:]))
