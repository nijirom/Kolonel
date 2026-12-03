"""Host-only boundary checks. Hardware acceptance is guest/commission.py, not pytest."""

import os
import sys
import time

import pytest

from kgverify import vm_sandbox as vm


_CFG = dict(image="/opt/kernelguard/guest.raw", image_sha256="b" * 64, gpu_bdf="0000:03:00.0",
            state_dir="/var/lib/kernelguard/vfio/0000:03:00.0", acceptance="/etc/kernelguard/accepted.json")


def test_admission_has_no_default_device_or_launch_options():
    status = vm.hardware()
    assert status["available"] is False and status["reason"] and "placement_sha256" not in status
    assert vm._config(_CFG) == _CFG
    for fields in ({"nic": "none"}, {"gpu_bdf": "0000:03:20.0"}, {"image_sha256": "short"},
                   {"image": "disk.raw"}, {"image": "/opt/../tmp/disk.raw"}, {"state_dir": "/tmp/state"}):
        assert vm.hardware(_CFG | fields)["available"] is False
        with pytest.raises(vm.Unavailable):
            vm._config(_CFG | fields)


def test_placement_matches_only_the_same_enrollment():
    pci = ["0x10de", "0x1234", "0x10de", "0x1000", "0x01"]
    receipt = {"config": _CFG, "boot": "host-boot", "worker_sha256": "a" * 64, "pci_ids": pci}
    info = vm._admitted_hardware(receipt)
    reordered = dict(reversed(receipt.items())) | {"config": dict(reversed(_CFG.items()))}
    assert vm._admitted_hardware(reordered) == info
    placement = info["placement_sha256"]
    assert info == {"backend": "vm", "available": True, "device": "dedicated NVIDIA GPU",
                    "pci_vendor_id": pci[0], "pci_device_id": pci[1],
                    "placement_sha256": placement, "reason": "accepted dedicated VFIO GPU"}
    assert len(placement) == 64 and bytes.fromhex(placement).hex() == placement
    for changed in ({"boot": "another-boot"}, {"worker_sha256": "c" * 64},
                    {"pci_ids": [pci[0], "0x4321", *pci[2:]]},
                    {"config": _CFG | {"image_sha256": "d" * 64}},
                    {"config": _CFG | {"gpu_bdf": "0000:04:00.0"}}):
        assert vm._admitted_hardware(receipt | changed)["placement_sha256"] != placement


def test_invalid_artifact_and_deadline_rejected_without_device():
    for source in (b"", b"x" * 65537, b"source\0"):
        with pytest.raises(ValueError), vm.open_session(source, deadline=0., config={}):
            pytest.fail("invalid source admitted")
    with pytest.raises(TimeoutError), vm.open_session(b"x", deadline=0., config={}):
        pytest.fail("expired session admitted")


def test_qemu_exposes_only_fixed_readonly_disk_gpu_and_data_channel():
    argv = vm._argv(_CFG["gpu_bdf"], 17)
    for opt in ("-nic", "-monitor", "-serial", "-display", "-parallel", "-vga"):
        assert argv[argv.index(opt) + 1] == "none"
    assert argv.count("-drive") == 1
    assert argv[argv.index("-drive") + 1] == "file=/dev/fdset/1,format=raw,if=none,id=os,readonly=on"
    assert argv[argv.index("-add-fd") + 1] == "fd=17,set=1"
    assert {argv[i+1] for i, v in enumerate(argv) if v == "-device"} == {
        "virtio-blk-pci,drive=os,bootindex=1", "vfio-pci,host=0000:03:00.0,rombar=0",
        "virtio-serial-pci", "virtserialport,chardev=wire,name=kgverify.v1",
    }
    assert "-nodefaults" in argv and "-no-user-config" in argv
    assert "q35,accel=kvm" in argv
    assert argv[argv.index("-smp") + 1] == "2"
    assert argv[argv.index("-m") + 1] == "2048"


def test_view_extent_is_in_elements_and_covers_the_entire_backing():
    a, b, out = bytes(20), bytes(8), bytes(8)
    vm._shape(a, b, out, 2, 1, 3, 1, -1)
    vm._shape(a, b"", out, 2, 4, 0, 0, 1)
    vm._shape(b"", b"", b"", 0, 0, 1, 0, 1)
    for args in ((a, b, out, 2, 1, 4, 0, 1), (a, b, out, 2, 1, 1, 0, -1),
                 (a, b"", out, 2, 1, 2, 1, 1), (a, b, out, 3, 1, 1, 0, 1),
                 (a, b, out, 2, 0, 2**31, 0, 1), (a[1:], b, out, 2, 1, 1, 0, 1),
                 (b"", b"", out, 2, 0, 1, 0, 1)):
        with pytest.raises(ValueError):
            vm._shape(*args)


@pytest.mark.skipif(sys.platform != "linux", reason="Linux poll and fsync directory semantics")
def test_exact_binary_wire_and_truncated_reply():
    rd, wr = os.pipe()
    try:
        wire = vm._Wire(rd, wr, time.monotonic() + 1)
        wire.send(b"K\x00\xffK")
        wire.ok()
        assert wire.recv(2) == b"\x00\xff" and wire.recv(0) == b""
        wire.ok()
        os.close(wr)
        wr = -1
        with pytest.raises(vm.Unavailable, match="closed"):
            wire.recv(4)
    finally:
        os.close(rd)
        if wr >= 0:
            os.close(wr)


@pytest.mark.skipif(sys.platform != "linux", reason="Linux poll semantics")
def test_stalled_open_pipe_uses_session_deadline():
    rd, wr = os.pipe()
    try:
        wire = vm._Wire(rd, wr, time.monotonic() + .015)
        with pytest.raises(TimeoutError):
            wire.recv(1)
    finally:
        os.close(rd)
        os.close(wr)


@pytest.mark.skipif(sys.platform != "linux", reason="Linux durable directory state")
def test_incomplete_use_stays_quarantined_across_new_admission(tmp_path):
    vm._arm(tmp_path)
    with pytest.raises(vm.Unavailable, match="quarantined"):
        vm._arm(tmp_path)
    # Even an unexpected, dangling marker must not present as a clean device.
    (tmp_path / "quarantine").unlink()
    (tmp_path / "quarantine").symlink_to(tmp_path / "missing")
    with pytest.raises(vm.Unavailable):
        vm._clean(tmp_path)
