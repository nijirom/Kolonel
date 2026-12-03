#!/bin/sh
# Run as root INSIDE the trusted Debian-family image builder, before sealing.
# No packages are fetched, no candidate source is accepted, and no disk is mounted.
set -eu
test "$(id -u)" = 0
test "$(uname -m)" = x86_64
src=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
cuda=/usr/local/cuda-12.9
test -r "$cuda/include/nvrtc.h"
test -x /usr/bin/nvidia-modprobe
for pkg in cuda-nvrtc-12-9 cuda-nvrtc-dev-12-9; do
    version=$(dpkg-query -W -f='${Version}' "$pkg")
    case "${version#*:}" in
        12.9.86|12.9.86-*) ;;
        *) printf '%s\n' "Expected NVRTC 12.9.86, got $pkg=$version" >&2; exit 1 ;;
    esac
done
getent group video >/dev/null
if ! id kgworker >/dev/null 2>&1; then
    useradd --system --user-group --no-create-home --home-dir /nonexistent \
        --shell /usr/sbin/nologin kgworker
fi
install -d -m 0755 /usr/local/libexec /usr/local/share/kgcuda /etc/udev/rules.d
c++ -std=c++17 -O2 -Wall -Wextra -Werror -fstack-protector-strong -D_FORTIFY_SOURCE=2 \
    -Wl,-z,relro,-z,now -I"$cuda/include" "$src/kgcuda.cpp" \
    -L"$cuda/lib64" -L"$cuda/lib64/stubs" -Wl,-rpath,"$cuda/lib64" -lnvrtc -lcuda \
    -o /usr/local/libexec/kgcuda
install -m 0644 "$src/kgcuda.service" "$src/kgcuda-devices.service" /etc/systemd/system/
printf '%s\n' 'SUBSYSTEM=="virtio-ports", ATTR{name}=="kgverify.v1", SYMLINK+="virtio-ports/kgverify.v1", OWNER="kgworker", MODE="0600", TAG+="systemd", ENV{SYSTEMD_WANTS}+="kgcuda.service"' \
    > /etc/udev/rules.d/81-kgcuda.rules
install -d /etc/modules-load.d
printf '%s\n' nvidia nvidia_uvm virtio_console > /etc/modules-load.d/kgcuda.conf
dpkg-query -W -f='${binary:Package}=${Version}\n' > /usr/local/share/kgcuda/packages.lock
sha256sum /usr/local/libexec/kgcuda /etc/systemd/system/kgcuda*.service \
    /etc/udev/rules.d/81-kgcuda.rules > /usr/local/share/kgcuda/worker.sha256
