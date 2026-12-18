"""Four-CPU-per-rank variant of the pinned FSDPTurbo benchmark. Run under torchrun and npu-run."""

import os
from pathlib import Path
import re
import subprocess
import sys


def visible_devices():
    # Some npu-run containers isolate device nodes instead of setting a list.
    visible = os.getenv("ASCEND_RT_VISIBLE_DEVICES")
    if visible:
        return visible
    devices = sorted(int(p.name[7:]) for p in Path("/dev").glob("davinci[0-9]*") if p.name[7:].isdigit())
    return ",".join(map(str, devices))


def bind_rank(script):
    rank = int(os.environ["LOCAL_RANK"])
    devices = visible_devices().split(",")
    physical = devices[rank] if rank < len(devices) else ""
    if not physical.isdigit():
        raise RuntimeError("No visible NPU for this rank. Check the npu-run lease.")
    topo = subprocess.run(["npu-smi", "info", "-t", "topo"], text=True, capture_output=True)
    match = re.search(rf"^NPU{physical}\s+.*?\s+(\d+)-(\d+)\s*$", topo.stdout, re.MULTILINE)
    eligible = sorted(os.sched_getaffinity(0))
    if match:
        first, last = map(int, match.groups())
        eligible = [c for c in eligible if first <= c <= last]
    else:
        print("NPU topology unavailable; using the allowed CPU set", flush=True)
    cores = eligible[4 * rank : 4 * rank + 4]
    if len(cores) != 4:
        raise RuntimeError(f"Rank {rank} needs four permitted CPUs in its NPU's affinity range")
    nodes = list(Path(f"/sys/devices/system/cpu/cpu{cores[0]}").glob("node[0-9]*"))
    os.sched_setaffinity(0, cores)
    cmd = [sys.executable, script, "--bound", *sys.argv[1:]]
    if match and nodes:
        policy = f"--membind={nodes[0].name[4:]}"
        if subprocess.run(["numactl", policy, "true"], capture_output=True).returncode == 0:
            cmd = ["numactl", policy, *cmd]
    print(f"rank={rank} npu={physical} cpus={cores} memory={cmd[1] if cmd[0]=='numactl' else 'default'}", flush=True)
    os.execvp(cmd[0], cmd)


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
