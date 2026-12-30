# Copyright 2026 Huawei Technologies Co., Ltd.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Build the optional Ascend 950 extension in the per-user Torch cache."""

import hashlib
import shutil
import subprocess
from functools import lru_cache
from importlib.metadata import distribution
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from filelock import FileLock
from torch.utils.cpp_extension import get_default_build_root, include_paths, library_paths


@lru_cache(maxsize=1)
def load_extension() -> None:
    """Build once per toolchain and source revision, then register the NPU kernels."""
    src = Path(__file__).resolve().parent
    compiler = shutil.which("bisheng")
    if not compiler:
        raise RuntimeError("Source the CANN environment before building SinkhornMomentum.")
    toolkit = Path(compiler).parent.parent
    npu = distribution("torch-npu")
    package = Path(npu.locate_file("torch_npu"))
    abi = int(torch.compiled_with_cxx11_abi())
    key = hashlib.sha256(f"{compiler}:{torch.__version__}:{npu.version}:{abi}".encode())
    for file in (src / "binding.cpp", src / "sinkhorn.asc", Path(__file__)):
        key.update(file.read_bytes())
    cache = Path(get_default_build_root()) / "fsdp_turbo" / key.hexdigest()
    cache.mkdir(parents=True, exist_ok=True)
    target = cache / "sinkhorn.so"
    with FileLock(str(target) + ".lock"):
        if not target.exists():
            with TemporaryDirectory(dir=cache) as tmp:
                obj = Path(tmp) / "binding.o"
                lib = Path(tmp) / target.name
                includes = [*include_paths(), package / "include", toolkit / "include",
                            package / "include/third_party/acl/inc"]
                subprocess.run([
                    "c++", "-c", "-fPIC", "-std=c++17", f"-D_GLIBCXX_USE_CXX11_ABI={abi}",
                    *(f"-I{p}" for p in includes), str(src / "binding.cpp"), "-o", str(obj),
                ], check=True)
                subprocess.run([
                    compiler, "-O2", "-fPIC", "-std=c++20", "-mllvm", "-cce-aicore-dcpreload-args=false",
                    "--npu-arch=dav-3510", "-shared", str(src / "sinkhorn.asc"), str(obj),
                    *(f"-L{p}" for p in library_paths()), f"-L{package / 'lib'}", f"-L{toolkit / 'lib64'}",
                    "-ltorch_npu", "-ltorch_cpu", "-lc10", "-lascendcl", "-o", str(lib),
                ], check=True)
                lib.replace(target)
    torch.ops.load_library(str(target))


if __name__ == "__main__":
    load_extension()
