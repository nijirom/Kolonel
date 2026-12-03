# Dedicated CUDA worker: build, enroll, recover

This backend is **off until a physical host passes commissioning**. No hardware acceptance result ships with the repository. A CUDA installation, passing Python tests, or seeing `/dev/kvm` is not acceptance. There is no host CUDA fallback.

## What runs where

The host starts one disposable KVM guest per session. It supplies one pinned, read-only raw disk, one PCI function and one virtio-serial data port. There is no guest NIC, QMP/interactive console, writable shared disk, filesystem share, clipboard, host environment, GPU compiler or host extension. BIOS and emulated chipset devices come from trusted QEMU/SeaBIOS packages. The guest is not given oracle outputs, seeds, credentials or job metadata.

The immutable `kgcuda` worker compiles up to 65,536 non-NUL bytes with NVRTC, targeting its one GPU's SM, and loads the resulting CUBIN (at most 8 MiB) with the guest CUDA Driver API. It resolves only `extern "C" __global__ void run(const float*, const float*, float*, int n, int stride_a, int stride_b)`. The compiled parameter count, sizes and offsets must match; CUDA metadata does not establish C++ constness or semantic correctness.

The host and guest check views independently. Offsets and signed strides are in fp32 elements. Each step uploads both full backing arrays and a contiguous output prefill, adjusts the input pointers, launches blocks of 128, synchronizes, then returns all three full after-images. An absent second input has null device pointer, offset 0, stride 1. Backing allocations and the module live across steps; they do not carry over to another job. `0 <= n <= 4096`; each input backing is at most 1 MiB; output is exactly `4*n` bytes. No timings are certified.

Wire v1 is little-endian, not object serialization. Guest sends `KGCUDA1\n`; host sends `u32 source_length` plus source; guest replies `K` on successful setup. Each `R` request contains `u32 la,lb,lo,n; i32 ax,sa,bx,sb` followed by exactly `la+lb+lo` bytes. Reply: `K` plus that many bytes in input/input/output order. `Q` requests teardown; `K` acknowledges CUDA cleanup. Any other status, short read, failed transfer or deadline aborts the session. The host never accepts a guest-declared allocation length, filename, timing or diagnostic. Total step readback budget is 128 MiB including step status bytes. No log stream is attached.

## Build the trusted disk

1. Use a clean, offline-capable **builder guest**, never an existing workstation disk or a downloaded candidate VM. Create a raw, BIOS-bootable x86-64 Ubuntu 24.04 systemd disk with GRUB for `i386-pc`, ext4 root, virtio-blk, virtio-pci and virtio-console. Use verified distribution/NVIDIA packages from retained signed package snapshots. Do not copy host homes, SSH keys, tokens, cloud-init data, private enrollment keys or production datasets into this disk, even temporarily: deleted disk blocks are still readable. Keep package/disk provenance outside the worker.
2. The guest build target is [CUDA Toolkit 12.9 Update 1](https://docs.nvidia.com/cuda/archive/12.9.1/cuda-toolkit-release-notes/index.html): NVRTC **12.9.86**, matching builtins, headers and driver stubs in `/usr/local/cuda-12.9`. Use a supported, security-maintained NVIDIA driver compatible with this toolkit and GPU, including the matching kernel module, UVM, `libcuda.so.1` and `/usr/bin/nvidia-modprobe`; the release's corresponding Linux driver is 575.57.08. Freeze the exact approved driver/kernel package revisions in the image manifest. No Python CUDA binding is needed. With `build-essential`, guest headers and driver installed, copy these trusted `guest/` sources into the builder and run `sh guest/provision.sh` there as root. The script compiles the worker, installs the two units and udev port rule, and records the installed package versions and worker hashes under `/usr/local/share/kgcuda/`. It does not install an OS or fetch packages.
3. Configure GRUB to boot without a prompt, mount root by UUID with `ro rootflags=noload`, and rebuild GRUB/initramfs with virtio block support. Mount root `ro,noload` in `/etc/fstab`, no fsck writes or swap. Use bounded tmpfs for writable runtime locations (e.g. `/tmp` 128M mode 1777, `/var/tmp` 16M mode 1777, `/var/log` 16M; `/run` already tmpfs). Use volatile journald. Disable cloud-init, wait-online, SSH, guest agents, login services and unattended upgrades. `kgcuda.service` starts when the named virtio port appears; it runs as a capability-free non-login user with only the GPU nodes and port admitted. Runtime image must already contain a working matching kernel module and NVRTC libraries. Shut down the builder cleanly, leaving the ext4 journal clean.
4. On the dedicated host install the raw disk as e.g. `/opt/kernelguard/images/cuda.raw`, root-owned and non-writable by the service. Put it on a local fs-verity-enabled filesystem (e.g. ext4 with the `verity` feature). As root run `fsverity enable --hash-alg sha256 /opt/kernelguard/images/cuda.raw` and `fsverity measure /opt/kernelguard/images/cuda.raw`. Record the 64 lowercase hex characters after `sha256:`. This is the **fs-verity file digest**, not `sha256sum` of the disk. QEMU receives the already measured open descriptor read-only with explicit raw format; there is no qcow backing chain, temporary disk overlay or writable EFI variables.

## Prepare one dedicated host and device

Use native Linux x86-64, a trusted, patched kernel, cgroup v2, KVM, legacy VFIO type1, seccomp-capable `/usr/bin/qemu-system-x86_64`, SeaBIOS, `/usr/bin/systemd-detect-virt`, and supported CPython 3.11–3.13. No host Python dependency beyond the standard library. Install the package, its interpreter, and the commissioning script in root-controlled paths, not a user checkout. Record exact host kernel, QEMU, firmware, systemd and package revisions alongside the acceptance record. No nested VM, container or WSL. Reserve a separate physical worker without valuable data and with out-of-band power control.

* Enable hardware DMA **and interrupt** remapping in firmware/kernel. Use actual hardware isolation, not an ACS override. Confirm kernel logs, physical PCIe topology, reset domain, and that the card has no access to another tenant's fabric/devices (including NVLink or peer-to-peer paths). Require a non-boot NVIDIA display/3D function in a singleton IOMMU group with no sibling functions, no VF/PF sharing, and independently supported function-level reset. A gaming card with a companion audio function is intentionally ineligible.
* Bind this BDF to `vfio-pci` **at boot** using the host's initramfs/driver override mechanism; reserve it exclusively for this service. Do not detach a live host display or storage controller. Load `vfio_iommu_type1`. Both unsafe no-IOMMU and unsafe-interrupt module parameters must be present and disabled. Select **only** `flr` in the device's `reset_method`; a bus reset is not an allowed substitute.
* Create a non-login `kgvm` user with private primary group `kgvm`; no other accounts/jobs use this identity/group. Permit it to open `/dev/kvm`, `/dev/vfio/vfio`, and *only* its VFIO group. Example below assumes root in a host shell, an already verified device `0000:03:00.0`, and a fresh enrollment. Apply the device permissions each boot after VFIO has bound. Do not recreate/truncate the lock or remove a marker on service restart.

```sh
bdf=0000:03:00.0
dev=/sys/bus/pci/devices/$bdf
group=$(basename "$(readlink -f "$dev/iommu_group")")
printf '%s\n' flr > "$dev/reset_method"
chown root:kgvm "/dev/vfio/$group" "$dev/reset"
chmod 0660 "/dev/vfio/$group"
chmod 0620 "$dev/reset"
install -d -o root -g root -m 0755 /etc/kernelguard /var/lib/kernelguard/vfio
install -d -o kgvm -g kgvm -m 0700 "/var/lib/kernelguard/vfio/$bdf"
(set -C; umask 077; : > "/var/lib/kernelguard/vfio/$bdf/lock") &&
  chown kgvm:kgvm "/var/lib/kernelguard/vfio/$bdf/lock"
```

Keep the state directory on local persistent storage with working `flock` and directory `fsync`, never `/tmp`, NFS or rollback/snapshot storage. No extended device access ACLs; group membership must be exclusive. `/dev/kvm` normally uses the `kvm` group and `/dev/vfio/vfio` is the VFIO control node. The GPU group (not the control node) authorizes physical device access.

The operator supplies exactly these JSON fields in a root-owned, non-group/world-writable `/etc/kernelguard/vm.json`, all paths absolute, symlink-free and under trusted parents:

```json
{
  "image": "/opt/kernelguard/images/cuda.raw",
  "image_sha256": "<64 lowercase hex from fsverity measure>",
  "gpu_bdf": "0000:03:00.0",
  "state_dir": "/var/lib/kernelguard/vfio/0000:03:00.0",
  "acceptance": "/etc/kernelguard/vm.accepted.json"
}
```

This is private service configuration, **not an MCP request parameter**. The admission probe checks the actual service identity, limits, KVM API, group availability/viability, driver, reset path, verity digest and current receipt. On success `hardware(config)` returns `device: dedicated NVIDIA GPU`, PCI vendor and device IDs, and `placement_sha256` (SHA-256 of the canonical accepted receipt). The digest is stable across sessions on that enrollment. Compare the full identity for baseline matching; a new boot or different admitted configuration is not the same placement. No private paths, PCI addresses or boot IDs are reported. Missing, busy, quarantined or unsupported returns `available: false` with a reason and no placement digest. The probe never boots a guest or resets a card.

## Commission before activation

Keep submissions disabled and the acceptance file absent. For a new host, inspect the package manifests, hardware inventory and reset/data-retention documentation; review the image for secrets and verify physical isolation. With only a trusted control running, inspect host process arguments, cgroup counters, open device FDs and IOMMU/kernel logs: exactly the intended GPU, KVM enabled, no guest NIC/share/writable image, bounded resources, no AER/IOMMU faults. A working addition kernel alone does not establish those properties.

Run the following offline gate **as the same service UID, in the same service confinement** as production. Example root Bash function for a stdio-only worker; provide the actual installed paths and group selected above. The production leaf cgroup must have `cpu.max` at most two CPUs, `memory.max` at most 6 GiB and `pids.max` at most 256. QEMU itself has two vCPUs, 2 GiB guest RAM, a 12 GiB virtual address limit (cards with very large BAR mappings may not fit), no core dumps, and a monotonic wall budget of at most 180 seconds including boot/compile/readback/cleanup. Do not set `ProtectKernelTunables=yes` without allowing the one FLR sysfs write.

```bash
as_worker() {
  systemd-run --quiet --pipe --wait --collect \
    -p User=kgvm -p Group=kgvm -p SupplementaryGroups=kvm \
    -p NoNewPrivileges=yes -p 'CapabilityBoundingSet=' -p PrivateNetwork=yes \
    -p CPUQuota=200% -p MemoryMax=6G -p MemorySwapMax=0 -p TasksMax=128 \
    -p LimitMEMLOCK=3G -p LimitCORE=0 -p KillMode=control-group \
    -p DevicePolicy=closed -p 'DeviceAllow=/dev/kvm rw' \
    -p 'DeviceAllow=/dev/vfio/vfio rw' -p "DeviceAllow=/dev/vfio/$group rw" \
    "$@"
}
python=/opt/kernelguard/venv/bin/python
gate=/opt/kernelguard/guest/commission.py
cfg=/etc/kernelguard/vm.json
receipt=/etc/kernelguard/vm.accepted.json
```

`as_worker "$python" -I "$gate" commission "$cfg"` can only send a built-in reviewed addition kernel. It checks full readbacks on offset/strided A–B–A inputs; reaps the guest and FLRs the device; then boots again with a shorter absolute deadline based on the observed control duration. It leaves QEMU holding a live CUDA context without further requests. The production watchdog must SIGKILL it at the deadline, with confirmed process exit within a two-second observation grace. The gate checks the admission marker denies reuse; then resets, checks a fresh guest/control, tears it down and resets again. Any failure after arming leaves quarantine in place and produces no approval. No deliberately hung or untrusted kernel is necessary.

After physical checks, run the gate and install its output **only on exit 0**. Run this as root, not in a directory writable by `kgvm`:

```bash
umask 077
tmp=$(mktemp /etc/kernelguard/.vm-gate.XXXXXX)
if as_worker "$python" -I "$gate" commission "$cfg" > "$tmp"; then
  chmod 0644 "$tmp" && mv -T "$tmp" "$receipt"
else
  rm -f "$tmp"
  exit 1
fi
as_worker "$python" -Ic 'import json,sys; from kgverify.vm_sandbox import hardware; h=hardware(json.load(open(sys.argv[1]))); print(h); sys.exit(not h["available"])' "$cfg"
```

Archive the observed control/kill/recovery outcome and host inventory. Only enable submissions after the service itself reports available. The receipt binds config, PCI IDs/group, boot ID, kernel, QEMU and host backend hashes, service UID, and pinned guest image. A reboot or changed identity needs fresh commissioning. Revoke the receipt and repeat acceptance after hardware, topology, firmware, dependency, driver or isolation-policy changes even if the kernel boot ID did not change.

## Quarantine and recovery

Before any QEMU launch the host exclusively locks the BDF and durably arms its quarantine marker. On clean completion the guest releases its CUDA context, the host reaps QEMU, performs FLR and checks the group again; only then does it durably disarm. The host deadline watchdog kills QEMU independently of guest cooperation; child processes have a parent-death signal. Unconfirmed exit, compile/transport failure, cancellation, timeout, reset failure or host process death may deny all further work on that GPU.

Stop submissions. Check for surviving worker/reset processes and kernel/IOMMU/AER errors. In the same service confinement run `as_worker "$python" -I "$gate" recover "$cfg"`. This requires the lock, a viable unattached group and an existing quarantine; it resets, runs a new known control on the pinned image and resets again. It does not issue an acceptance receipt. **Never unlink the marker to recover.** If the kernel/PCI function is wedged, a kill cannot force an uninterruptible ioctl to return. Keep the device out of service, power-cycle using out-of-band control, inspect it, and run recovery and full commissioning again. Do not hand it to another tenant/host driver.

This gate is a scoped operational test, not a proof of hypervisor/firmware security, GPU-memory erasure, hard VRAM quotas, or safety across shared reset domains. Keep the device dedicated to this workload; do not mix confidential data or rely on FLR alone to sanitize it.
