"""Post-clip DDR read experiment, independent of the training pipeline.

Run with torchrun after obtaining devices. No gradient hooks or early updates.
The caller supplies the final gradient, as if optimizer.step() was authorized.
"""
import argparse
from contextlib import contextmanager
import ctypes as ct
import json
import os
from pathlib import Path
from statistics import median
import sys
from time import perf_counter

from benchmark_sinkhorn_local import bind_rank, visible_devices

if __name__ == "__main__" and sys.argv[1:2] != ["--bound"]:
    bind_rank(__file__)

import torch
import torch.distributed as dist
import torch_npu

from benchmark_sinkhorn_backends import ROWS, barriers, inputs
from sinkhorn_ascendc import invoke, library

P = ct.c_void_p
CHUNK = 131072


def check(rc, call):
    if rc:
        raise RuntimeError(f"{call}: CANN error {rc}")


@contextmanager
def mapped(tensor):
    """Register once, keep storage alive through the last device read, then unregister."""
    if not tensor.is_pinned() or not tensor.is_contiguous() or tensor.data_ptr() % 4096:
        raise ValueError("Expected a page-aligned contiguous pinned CPU tensor")
    acl = ct.CDLL("libascendcl.so")
    flag, ptr, device = ct.c_int(), P(tensor.data_ptr()), P()
    # CANN 9.2.1 acl_rt.h: ACL_RT_HAC_TYPE_AIV = 3, ACL_HOST_REG_MAPPED = 2.
    check(acl.aclrtHostMemMapCapabilities(torch.npu.current_device(), 3, ct.byref(flag)), "map capabilities")
    if flag.value != 1:
        raise RuntimeError("This AIV cannot read mapped host memory")
    check(acl.aclrtHostRegisterV2(ptr, ct.c_uint64(tensor.nbytes), 2), "register")
    try:
        check(acl.aclrtHostGetDevicePointer(ptr, ct.byref(device), 0), "get device pointer")
        if not device.value:
            raise RuntimeError("Empty device mapping")
        yield device.value
    finally:
        torch.npu.synchronize()
        check(acl.aclrtHostUnregister(ptr), "unregister")


def setup():
    lib = library()
    lib.copyMapped.argtypes = [ct.c_int, P, P, P, ct.c_int64]
    lib.copyMapped.restype = None
    lib.prepareMapped.argtypes = [ct.c_int, P, P, P, P, P, ct.c_int]
    lib.prepareMapped.restype = None
    return lib


def verify(result, ref, name):
    if not torch.equal(result.view(torch.uint8), ref.view(torch.uint8)):
        raise ValueError(f"{name}: byte mismatch")


def smoke(device, cores):
    lib = setup()
    src = torch.empty((2048, 256), dtype=torch.float, pin_memory=True)
    dst = torch.empty_like(src, device=device)
    grad = torch.randn(src.shape).bfloat16().to(device)
    norms = torch.empty(len(src), device=device)
    ref_norms = torch.empty_like(norms)
    stream = torch.npu.current_stream().npu_stream
    with mapped(src) as addr:
        for rows in (1, 15, 16, 17, 1025, 2048):
            # Refill the same host address to catch stale reads on reuse.
            torch.npu.synchronize()
            src.normal_()
            ref = src[:rows].to(device)
            lib.copyMapped(cores, stream, addr, dst.data_ptr(), ref.nbytes)
            verify(dst[:rows], ref, "copy")
            invoke(0, cores, rows, grad, ref, None, None, ref_norms, None, None)
            lib.prepareMapped(cores, stream, addr, dst.data_ptr(), grad.data_ptr(), norms.data_ptr(), rows)
            verify(dst[:rows], ref, "momentum")
            verify(norms[:rows], ref_norms[:rows], "lengths")
    print("PASS: mapped copy, fused prepare and address reuse", flush=True)


def experiment(device, cores, warmup, repeats):
    lib = setup()
    initial_w, initial_m, g = inputs("dense", ROWS, device)
    # T1 is already updated. Make its outgoing values distinguishable from T4.
    out_w = initial_w.bitwise_xor(7)
    out_m = initial_m.neg()
    slot_w, slot_m = torch.empty_like(initial_w), torch.empty_like(initial_m)
    dst_w, dst_m = [torch.empty_like(t, device="cpu", pin_memory=True) for t in (slot_w, slot_m)]
    src_w, src_m = [torch.empty_like(t, pin_memory=True) for t in (dst_w, dst_m)]
    src_w.copy_(initial_w)
    src_m.copy_(initial_m)
    mask = torch.ones(ROWS, dtype=torch.bool, device=device)
    mask_cpu = torch.empty(ROWS, dtype=torch.bool, pin_memory=True)
    lengths = torch.empty(ROWS, device=device)
    ref_m, ref_lengths = initial_m.clone(), torch.empty_like(lengths)
    invoke(0, cores, ROWS, g, ref_m, None, None, ref_lengths, None, None)
    upload, download = torch.npu.Stream(), torch.npu.Stream()
    compute = torch.npu.current_stream()

    def read(mode, host, addr, dst, start, end):
        if mode == "dma":
            dst[start:end].copy_(host[start:end], non_blocking=True)
            return
        view = dst[start:end]
        source = addr + start * dst.stride(0) * dst.element_size()
        stream = torch.npu.current_stream().npu_stream
        if mode == "copy":
            lib.copyMapped(cores, stream, source, view.data_ptr(), view.nbytes)
        else:
            lib.prepareMapped(cores, stream, source, view.data_ptr(), g[start:].data_ptr(),
                              lengths[start:].data_ptr(), end - start)

    def run(mode, scope):
        exchange = scope == "exchange_prepare"
        # The mapped and DMA paths have the same input buffers and slot dependencies.
        if exchange:
            slot_m.copy_(out_m)
            slot_w.copy_(out_w)
        barriers()
        begin, finish = [torch.npu.Event(enable_timing=True) for _ in range(2)]
        begin.record()
        if exchange:
            download.wait_event(begin)
            with torch.npu.stream(download):
                mask_cpu.copy_(mask, non_blocking=True)
            for slot, dst, src, addr in ((slot_w, dst_w, src_w, addr_w), (slot_m, dst_m, src_m, addr_m)):
                for i in range(0, ROWS, CHUNK):
                    j = min(i + CHUNK, ROWS)
                    with torch.npu.stream(download):
                        dst[i:j].copy_(slot[i:j], non_blocking=True)
                        free = download.record_event()
                    with torch.npu.stream(upload):
                        upload.wait_event(free)
                        method = mode if slot is slot_m or mode == "copy" else "dma"
                        read(method, src, addr, slot, i, j)
            compute.wait_stream(upload)
        else:
            read(mode, src_m, addr_m, slot_m, 0, ROWS)
        if scope != "load_m" and mode != "fused":
            invoke(0, cores, ROWS, g, slot_m, None, None, lengths, None, None)
        finish.record()
        finish.synchronize()
        return begin.elapsed_time(finish)


    modes = ["dma", "copy", "fused"]
    samples = {}
    barriers()
    start = perf_counter()
    with mapped(src_w) as addr_w, mapped(src_m) as addr_m:
        registration_ms = (perf_counter() - start) * 1000
        for scope in ("load_m", "load_prepare", "exchange_prepare"):
            cases = modes[:2] if scope == "load_m" else modes
            samples[scope] = {key: [] for key in cases}
            for key in cases:
                slot_m.fill_(float("nan"))
                lengths.fill_(float("nan"))
                if scope == "exchange_prepare":
                    dst_m.zero_()
                    dst_w.zero_()
                    mask_cpu.zero_()
                run(key, scope)
                verify(slot_m, initial_m if scope == "load_m" else ref_m, "M")
                if scope != "load_m":
                    verify(lengths, ref_lengths, "lengths")
                if scope == "exchange_prepare":
                    verify(dst_m.to(device), out_m, "T1 M")
                    verify(dst_w.to(device), out_w, "T1 W")
                    verify(mask_cpu.to(device), mask, "T1 mask")
                    verify(slot_w, initial_w, "T4 W")
            for i in range(warmup + repeats):
                pos = i % len(cases)
                for key in cases[pos:] + cases[:pos]:
                    t = run(key, scope)
                    if i >= warmup:
                        samples[scope][key].append(t)
            print(dist.get_rank(), scope, {key: round(median(v), 4) for key, v in samples[scope].items()},
                  flush=True)
        verify(src_m.to(device), initial_m, "T4 old M")
        verify(src_w.to(device), initial_w, "T4 old W")
    return dict(samples=samples, registration_ms=registration_ms, cores=cores,
                cpus=sorted(os.sched_getaffinity(0)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(sys.argv[2:])
    rank = int(os.environ["LOCAL_RANK"])
    device = torch.device(f"npu:{rank}")
    torch.npu.set_device(device)
    dist.init_process_group("hccl", device_id=device)
    try:
        cores = torch.npu.get_device_properties(device).cube_core_num * 2
        smoke(device, cores)
        warmup, repeats = 3, 18
        result = experiment(device, cores, warmup, repeats)
        ranks = [None] * dist.get_world_size()
        dist.all_gather_object(ranks, result)
        if not dist.get_rank():
            summary = {}
            for scope, cases in result["samples"].items():
                summary[scope] = {}
                for key in cases:
                    series = [r["samples"][scope][key] for r in ranks]
                    summary[scope][key] = median(max(times) for times in zip(*series, strict=True))
            report = dict(cards=visible_devices(), device=torch.npu.get_device_name(), rows=ROWS, width=256,
                          chunk=CHUNK, warmup=warmup, repeats=repeats, ranks=ranks,
                          max_rank_median_ms=summary, passed=True)
            print(summary, flush=True)
            args.output.parent.mkdir(exist_ok=True, parents=True)
            args.output.write_text(json.dumps(report, allow_nan=False) + "\n")
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
