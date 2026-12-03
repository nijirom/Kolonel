"""Native device-code evaluation for the two reviewed Phase 3 archive rows only."""
from __future__ import annotations

import ctypes
import hashlib
from contextlib import contextmanager
from time import perf_counter_ns

import torch

ARCHIVE_FOR_OP = {'relu':'sakana.level1.row2550','matmul':'sakana.level1.row0'}

def _checked(fn, *args):
    status, *values = fn(*args)
    if int(status) != 0:
        raise RuntimeError(f'{fn.__name__}: {status!s} ({int(status)})')
    return values[0] if len(values) == 1 else values


def _args(tensors: list[int], size: int, scalar) -> tuple:
    # Driver API takes pointers to the argument VALUES, not tensor pointers directly.
    values = [ctypes.c_void_p(p) for p in tensors] + [scalar(size)]
    pointers = (ctypes.c_void_p * len(values))(*(ctypes.addressof(v) for v in values))
    return values, pointers


def admission(op: str, xs: tuple[torch.Tensor, ...]) -> str | None:
    if any(x.dtype != torch.float32 or x.layout != torch.strided for x in xs):
        return 'Phase 5 reviewed FP32 specialization only'
    if op == 'matmul':
        if len(xs) != 2 or xs[0].ndim != 2 or xs[0].shape != xs[1].shape or xs[0].size(0) != xs[0].size(1):
            return 'published wrapper requires equal square matrices'
        if not all(x.is_contiguous() for x in xs):
            return 'published wrapper requires contiguous inputs'
        if not 1 <= xs[0].size(0) <= 2048:
            return 'outside reviewed measurement size'
    elif op == 'relu':
        if len(xs) != 1 or not 1 <= xs[0].numel() <= 16*16384:
            return 'outside reviewed nonempty ReLU size'
        x = xs[0]
        # The original device kernel reads unit-stride physical elements. Only
        # admit cases where the entire physical read is within this allocation.
        if x.storage_offset()+x.numel() > x.untyped_storage().nbytes()//x.element_size():
            return 'physical span outside reviewed layout domain'
    else:
        return 'unknown operation'
    return None


def device_views(xs: tuple[torch.Tensor, ...], bases: tuple | None):
    """Keep offsets/holes, including their values. Reuse base allocations for state probes."""
    host = tuple(x.as_strided((x.untyped_storage().nbytes()//x.element_size(),),(1,),0) for x in xs)
    if bases is None:
        bases = tuple(torch.empty_like(x,device='cuda:0') for x in host)
    for base, x in zip(bases, host, strict=True):
        if base.shape != x.shape:
            raise ValueError('state sequence changed storage extent')
        base.copy_(x)
    return bases, tuple(base.as_strided(x.shape,x.stride(),x.storage_offset()) for base,x in zip(bases,xs,strict=True))


@contextmanager
def compiled(op: str):
    """No entry point accepts source, compiler options, module paths or launch geometry."""
    from cuda.bindings import driver as cu, nvrtc as nv
    from .ood_archive import fetch_reviewed

    artifact = fetch_reviewed(ARCHIVE_FOR_OP[op])
    if artifact.operation != op:
        raise ValueError('reviewed operation identity mismatch')
    torch.cuda.set_device(0)
    torch.cuda.init()
    # Materialize the PyTorch primary context in this thread before loading the module.
    torch.empty(1, device='cuda:0')
    major, minor = torch.cuda.get_device_capability(0)
    options = [f'--gpu-architecture=sm_{major}{minor}'.encode(), b'--std=c++17']
    expr = artifact.name_expression.encode()
    t0 = perf_counter_ns()
    prog = _checked(nv.nvrtcCreateProgram,artifact.compilation_unit.encode(),b'reviewed.cu',0,[],[])
    try:
        _checked(nv.nvrtcAddNameExpression,prog,expr)
        _checked(nv.nvrtcCompileProgram,prog,len(options),options)
        name = bytes(_checked(nv.nvrtcGetLoweredName,prog,expr))
        cubin = bytes(_checked(nv.nvrtcGetCUBINSize,prog))
        _checked(nv.nvrtcGetCUBIN,prog,cubin)
    finally:
        _checked(nv.nvrtcDestroyProgram,prog)
    module = _checked(cu.cuModuleLoadData,cubin)
    try:
        kernel = _checked(cu.cuModuleGetFunction,module,name)
        info = {**artifact.metadata, 'cubin_sha256':hashlib.sha256(cubin).hexdigest(),
                'compiler_options':[o.decode() for o in options], 'compile_load_wall_ns':perf_counter_ns()-t0,
                'nvrtc_version':_checked(nv.nvrtcVersion),'driver_api_version':_checked(cu.cuDriverGetVersion)}

        def launch(xs):
            if (reason := admission(op,xs)) is not None or any(x.device != torch.device('cuda:0') for x in xs):
                raise ValueError(reason or 'requires CUDA device 0')
            if op == 'matmul':
                n = xs[0].size(0)
                out = torch.zeros_like(xs[0])
                grid = (n+15)//16
                keep, args = _args([x.data_ptr() for x in (*xs,out)],n,ctypes.c_int)
                _checked(cu.cuLaunchKernel,kernel,grid,grid,1,16,16,1,0,
                         cu.CUstream(torch.cuda.current_stream().cuda_stream),ctypes.addressof(args),0)
            else:
                x, = xs
                out = torch.empty_like(x)
                out.fill_(float('nan'))
                torch.cuda.synchronize(0)  # upstream streams may not inherit producer dependencies
                streams = [torch.cuda.Stream(device=0) for _ in range(4)]
                chunk = (x.numel()+3)//4
                for i,stream in enumerate(streams):
                    offset = i*chunk
                    size = min(chunk,x.numel()-offset)
                    if size <= 0:
                        break
                    keep, args = _args([out.data_ptr()+4*offset,x.data_ptr()+4*offset],size,ctypes.c_int64)
                    _checked(cu.cuLaunchKernel,kernel,(size+255)//256,1,1,256,1,1,0,
                             cu.CUstream(stream.cuda_stream),ctypes.addressof(args),0)
            torch.cuda.synchronize(0)
            return out

        yield info, launch
    finally:
        _checked(cu.cuModuleUnload,module)
