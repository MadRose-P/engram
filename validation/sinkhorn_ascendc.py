"""Ascend C launch adapter. Importing and running this module needs no TileLang."""
import ctypes as ct
from functools import lru_cache
import os
from pathlib import Path
import subprocess
import tempfile

import torch


def build(output):
    output = Path(output).resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        lib = Path(tmp) / output.name
        subprocess.run(["bisheng", "-O2", "-fPIC", "-std=c++20", "-mllvm",
                        "-cce-aicore-dcpreload-args=false", "--npu-arch=dav-3510", "-shared",
                        str(Path(__file__).with_suffix(".asc")), "-o", str(lib), "-lascendcl"], check=True)
        lib.replace(output)


@lru_cache(None)
def library():
    lib = ct.CDLL(os.environ["ENGRAM_ASCENDC_LIB"])
    launch = lib.launch
    launch.argtypes = [ct.c_int, ct.c_int, *([ct.c_void_p] * 8), ct.c_int, ct.c_float]
    launch.restype = ct.c_int
    return lib


def invoke(phase, cores, rows, *args, step=0.):
    if not 0 < cores <= 128:
        raise ValueError("Unsupported vector core count for the reduction buffer")
    stream = torch.npu.current_stream().npu_stream
    pointers = [None if t is None else t.data_ptr() for t in args]
    rc = library().launch(phase, cores, stream, *pointers, rows, step)
    if rc:
        raise RuntimeError(f"Ascend C phase {phase} launch returned {rc}")


if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    build(args.output)
