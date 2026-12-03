// Trusted Linux x86_64 guest worker; no subprocess, host compiler or host wrapper.
// The only port carries little-endian integers and bounded raw storage bytes.
#include <cuda.h>
#include <nvrtc.h>

#include <algorithm>
#include <array>
#include <cerrno>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fcntl.h>
#include <memory>
#include <unistd.h>

namespace {
constexpr std::uint32_t backing = 1u << 20;
constexpr std::uint32_t max_n = 4096;
constexpr std::size_t max_cubin = 8u << 20;
int port;

bool get(void* dest, std::size_t size) {
    auto* p = static_cast<unsigned char*>(dest);
    while (size) {
        ssize_t n = read(port, p, size);
        if (n < 0 && errno == EINTR) continue;
        if (n <= 0) return false;
        p += n;
        size -= static_cast<std::size_t>(n);
    }
    return true;
}

bool put(const void* src, std::size_t size) {
    auto* p = static_cast<const unsigned char*>(src);
    while (size) {
        ssize_t n = write(port, p, size);
        if (n < 0 && errno == EINTR) continue;
        if (n <= 0) return false;
        p += n;
        size -= static_cast<std::size_t>(n);
    }
    return true;
}

struct Step {
    std::uint32_t la, lb, lo, n;
    std::int32_t ax, sa, bx, sb;
};
static_assert(sizeof(Step) == 32);
static_assert(__BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__);

bool view(std::uint32_t bytes, std::uint32_t n, std::int32_t x, std::int32_t stride) {
    if (bytes > backing || bytes % 4 || x < 0) return false;
    const std::int64_t extent = bytes / 4;
    if (!n) return x <= extent;
    const auto last = x + static_cast<std::int64_t>(n - 1) * stride;
    return x < extent && last >= 0 && last < extent;
}

bool valid(const Step& s) {
    return s.n <= max_n && s.lo == 4 * s.n && view(s.la, s.n, s.ax, s.sa)
        && (s.lb ? view(s.lb, s.n, s.bx, s.sb) : s.bx == 0 && s.sb == 1);
}

bool compile(CUdevice dev, CUmodule& mod, CUfunction& run) {
    std::uint32_t size;
    if (!get(&size, sizeof(size)) || !size || size > 65536) return false;
    std::unique_ptr<char[]> src(new char[size + 1]);
    src[size] = '\0';
    if (!get(src.get(), size) || std::memchr(src.get(), '\0', size)) return false;
    int major, minor;
    if (cuDeviceGetAttribute(&major, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR, dev) != CUDA_SUCCESS
        || cuDeviceGetAttribute(&minor, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR, dev) != CUDA_SUCCESS)
        return false;
    char arch[64];
    std::snprintf(arch, sizeof(arch), "--gpu-architecture=sm_%d%d", major, minor);
    const char* opts[] = {arch, "--std=c++17"};
    nvrtcProgram program;
    if (nvrtcCreateProgram(&program, src.get(), "candidate.cu", 0, nullptr, nullptr) != NVRTC_SUCCESS)
        return false;
    std::size_t len;
    // Nothing emitted by the compiler, including diagnostics, crosses the port.
    bool ok = nvrtcCompileProgram(program, 2, opts) == NVRTC_SUCCESS
        && nvrtcGetCUBINSize(program, &len) == NVRTC_SUCCESS && len && len <= max_cubin;
    std::unique_ptr<char[]> image(ok ? new char[len] : nullptr);
    ok = ok && nvrtcGetCUBIN(program, image.get()) == NVRTC_SUCCESS;
    if (nvrtcDestroyProgram(&program) != NVRTC_SUCCESS || !ok) return false;
    if (cuModuleLoadData(&mod, image.get()) != CUDA_SUCCESS
        || cuModuleGetFunction(&run, mod, "run") != CUDA_SUCCESS) return false;
    // Never let an untrusted signature determine how many pointers the driver
    // reads from a host-side kernelParams array. Validate the compiled entry.
    constexpr std::array<std::size_t, 6> offsets{0, 8, 16, 24, 28, 32};
    constexpr std::array<std::size_t, 6> sizes{8, 8, 8, 4, 4, 4};
    std::size_t off, bytes;
    for (std::size_t i = 0; i < sizes.size(); ++i)
        if (cuFuncGetParamInfo(run, i, &off, &bytes) != CUDA_SUCCESS
            || off != offsets[i] || bytes != sizes[i]) return false;
    return cuFuncGetParamInfo(run, sizes.size(), &off, &bytes) == CUDA_ERROR_INVALID_VALUE;
}

bool work() {
    int ndev;
    CUdevice dev;
    CUcontext ctx;
    if (cuInit(0) != CUDA_SUCCESS || cuDeviceGetCount(&ndev) != CUDA_SUCCESS || ndev != 1
        || cuDeviceGet(&dev, 0) != CUDA_SUCCESS
        || cuDevicePrimaryCtxRetain(&ctx, dev) != CUDA_SUCCESS
        || cuCtxSetCurrent(ctx) != CUDA_SUCCESS || !put("KGCUDA1\n", 8)) return false;

    CUmodule mod;
    CUfunction run;
    CUdeviceptr a, b, out;
    if (!compile(dev, mod, run) || cuMemAlloc(&a, backing) != CUDA_SUCCESS
        || cuMemAlloc(&b, backing) != CUDA_SUCCESS || cuMemAlloc(&out, max_n * 4) != CUDA_SUCCESS)
        return false;
    // No unwritten backing, including outside a shorter probe, initially
    // contains allocator residue. Addresses stay fixed for the session.
    if (cuMemsetD8(a, 0, backing) != CUDA_SUCCESS || cuMemsetD8(b, 0, backing) != CUDA_SUCCESS
        || cuMemsetD8(out, 0, max_n * 4) != CUDA_SUCCESS || cuCtxSynchronize() != CUDA_SUCCESS)
        return false;
    std::unique_ptr<unsigned char[]> scratch(new unsigned char[backing]);
    if (!put("K", 1)) return false;
    for (;;) {
        char op;
        if (!get(&op, 1)) return false;
        if (op == 'Q') break;
        Step s;
        if (op != 'R' || !get(&s, sizeof(s)) || !valid(s)) return false;
        const CUdeviceptr ptrs[] = {a, b, out};
        const std::uint32_t lengths[] = {s.la, s.lb, s.lo};
        for (int i = 0; i < 3; ++i) {
            if (!lengths[i]) continue;
            if (!get(scratch.get(), lengths[i])
                || cuMemcpyHtoD(ptrs[i], scratch.get(), lengths[i]) != CUDA_SUCCESS) return false;
        }
        struct Args {
            CUdeviceptr a, b, out;
            std::int32_t n, sa, sb;
        } args{a + 4ULL * s.ax, s.lb ? b + 4ULL * s.bx : 0, out,
               static_cast<std::int32_t>(s.n), s.sa, s.sb};
        static_assert(offsetof(Args, sb) == 32);
        std::size_t used = offsetof(Args, sb) + sizeof(args.sb);
        void* extra[] = {CU_LAUNCH_PARAM_BUFFER_POINTER, &args,
                         CU_LAUNCH_PARAM_BUFFER_SIZE, &used, CU_LAUNCH_PARAM_END};
        if (cuLaunchKernel(run, std::max(1u, (s.n + 127) / 128), 1, 1, 128, 1, 1,
                           0, nullptr, nullptr, extra) != CUDA_SUCCESS
            || cuCtxSynchronize() != CUDA_SUCCESS || !put("K", 1)) return false;
        for (int i = 0; i < 3; ++i) {
            if (!lengths[i]) continue;
            if (cuMemcpyDtoH(scratch.get(), ptrs[i], lengths[i]) != CUDA_SUCCESS
                || !put(scratch.get(), lengths[i])) return false;
        }
    }
    return cuMemFree(out) == CUDA_SUCCESS && cuMemFree(b) == CUDA_SUCCESS
        && cuMemFree(a) == CUDA_SUCCESS && cuModuleUnload(mod) == CUDA_SUCCESS
        && cuDevicePrimaryCtxRelease(dev) == CUDA_SUCCESS && put("K", 1);
}
}  // namespace

int main() {
    port = open("/dev/virtio-ports/kgverify.v1", O_RDWR | O_CLOEXEC);
    if (port < 0) return 1;
    const bool ok = work();
    if (!ok) (void)put("E", 1);
    close(port);
    return ok ? 0 : 1;
}
