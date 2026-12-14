"""Four-CPU-per-rank variant of the pinned FSDPTurbo benchmark. Run under torchrun and npu-run."""

import os
from pathlib import Path
import re
import subprocess
import sys


def bind_rank(script):
    rank = int(os.environ["LOCAL_RANK"])
    physical = int(os.environ["ASCEND_RT_VISIBLE_DEVICES"].split(",")[rank])
    topo = subprocess.check_output(["npu-smi", "info", "-t", "topo"], text=True)
    match = re.search(rf"^NPU{physical}\s+.*?\s+(\d+)-(\d+)\s*$", topo, re.MULTILINE)
    if not match:
        raise RuntimeError(f"Cannot identify CPU affinity for NPU{physical}")
    first, last = map(int, match.groups())
    eligible = sorted(c for c in os.sched_getaffinity(0) if first <= c <= last)
    cores = eligible[4 * rank : 4 * rank + 4]
    if len(cores) != 4:
        raise RuntimeError(f"Rank {rank} needs four permitted CPUs in its NPU's affinity range")
    nodes = list(Path(f"/sys/devices/system/cpu/cpu{cores[0]}").glob("node[0-9]*"))
    node = nodes[0].name[4:]
    print(f"rank={rank} npu={physical} numa={node} cpus={cores}", flush=True)
    os.execvp("numactl", ["numactl", f"--physcpubind={','.join(map(str, cores))}", f"--membind={node}",
                          sys.executable, script, "--bound", *sys.argv[1:]])


if __name__ == "__main__":
    if sys.argv[1:2] != ["--bound"]:
        bind_rank(__file__)
    sys.argv.pop(1)

    import torch
    import benchmark_sinkhorn_momentum as benchmark

    benchmark._DDR_CPU_THREADS = 4
    if os.environ.get("ENGRAM_BENCH_W_STD") == "0.02":
        # The upstream benchmark generates W, then M and G. Vary only W before quantization.
        original_input = benchmark._random_input

        def generate_weight(rows, width, dtype, generator):
            result = torch.empty(rows, width, dtype=dtype)
            for block in result.split(max(1, (1 << 20) // width)):
                block.copy_(torch.randn(block.shape, dtype=torch.float32, generator=generator).mul_(0.02))
            benchmark._random_input = original_input
            return result

        benchmark._random_input = generate_weight
    benchmark.main()
