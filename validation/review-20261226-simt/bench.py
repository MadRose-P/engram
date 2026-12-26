"""Compare entire Sinkhorn steps, interleaving unchanged SIMD and experimental libraries."""
import importlib.util
import json
import os
from pathlib import Path
from statistics import median
import sys

import torch
import torch.distributed as dist
import torch_npu
from build import BASE, KEYS

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from benchmark_sinkhorn_backends import ROWS, PHASES, inputs, replay
from sinkhorn_update import update
import sinkhorn_ascendc as ac

lab = Path(sys.argv[1]).resolve()
out = lab / 'paired.json'
keys = list(KEYS)
torch.set_num_threads(4)
torch.manual_seed(4235)
torch.npu.set_device(0)
torch.use_deterministic_algorithms(True, warn_only=True)
device = torch.device('npu:0')
cores = torch.npu.get_device_properties(device).cube_core_num * 2


def adapter(key):
    spec = importlib.util.spec_from_file_location('native_' + key, ac.__file__)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    os.environ['ENGRAM_ASCENDC_LIB'] = str(lab / (key + '.so'))
    mod.library()
    return mod.invoke


impl = {k: adapter(k) for k in keys}


def select(key):
    # Only phases 1 and 2 can differ; use the *same binary* for prepare and reduce.
    def dispatch(phase, *args, **kwargs):
        return impl[key if phase in (1, 2) else 'simd'](phase, *args, **kwargs)
    ac.invoke = dispatch


def diff(a, b):
    return (a.view(torch.uint8) != b.view(torch.uint8)).sum().item()


def edge(n):
    g = torch.randn(n, 256).bfloat16()
    g[::5] = 0
    m = torch.randn(n, 256)
    m[::7] = 0
    w = (.009 * torch.randn(n, 256)).to(torch.float8_e4m3fn).view(torch.uint8)
    w[::3] = 0
    c, r = torch.rand(256), torch.rand(n)
    r[1::5] = 0
    c[::11] = 0
    g, m, w, r, c = [x.to(device) for x in (g, m, w, r, c)]
    result = {}
    for key, invoke in impl.items():
        x, state, weight = r.clone(), m.clone(), w.clone()
        norms = torch.full_like(x, float('nan'))
        partial = torch.full((cores, 256), float('nan'), device=device)
        invoke(1, cores, n, g, state, x, c, norms, partial, None)
        if n == 1:
            torch.npu.synchronize()
        invoke(2, cores, n, g, state, r, c, None, None, weight, step=-.0018)
        vals = [x, norms, partial, weight]
        if key == 'simd':
            ref = vals
            assert torch.isfinite(norms).all().item() and torch.isfinite(partial).all().item()
        result[key] = [diff(a, b) for a, b in zip(vals, ref)] + [diff(m, state)]
    return result


def full(profile, active, repeats):
    initial = inputs(profile, ROWS, device)
    w, m, g = initial
    refw, refm = w.clone(), m.clone()
    refmask = update(refw.view(torch.float8_e4m3fn), refm, g, backend='official')
    result = dict(profile=profile, kept=refmask.sum().item(), changed=diff(w, refw), checks={})
    assert result['changed'] > 0
    for key in active:
        select(key)
        weight, state = w.clone(), m.clone()
        mask = update(weight.view(torch.float8_e4m3fn), state, g, backend='ascendc')
        diffs = [diff(a, b) for a, b in zip((weight, state, mask), (refw, refm, refmask))]
        print('official vs', key, profile, diffs, flush=True)
        result['checks'][key] = diffs
        del weight, state, mask
    del refw, refm, refmask
    good = [k for k in active if not any(result['checks'][k])]
    assert 'simd' in good
    samples = {k: [] for k in good}
    result['samples'] = samples
    for i in range(-5, repeats):
        offset = i % len(good)
        order = good[offset:] + good[:offset]
        if (i // len(good)) % 2:
            order.reverse()
        for key in order:
            select(key)
            t = replay(initial, 'ascendc')
            if i >= 0:
                samples[key].append(t)
    result['p50'] = {k: [median(v) for v in zip(*arr)] for k, arr in samples.items()}
    print(profile, result['kept'], result['changed'], result['p50'], flush=True)
    return result


sizes = [1, 3, 7, 15, 16, 17, 31, 32, 33, 255, 256, 257, 1025, 65555]
data = dict(card=os.environ.get('ASCEND_RT_VISIBLE_DEVICES'), cores=cores, rows=ROWS,
            device=torch.npu.get_device_name(0), phases=PHASES, keys=keys,
            edge_diff_fields=['r', 'length', 'partial', 'W', 'M'], edge={}, cases=[],
            base=BASE, full_diff_fields=['W', 'M', 'mask'],
            tile_rows=16, balance_slots=4, writeback_slots=2, cann='9.2.1',
            warmup=5, repeats=24, passed=False)
print('card', data['card'], data['device'], cores, flush=True)
for n in sizes:
    d = data['edge'][n] = edge(n)
    if any(any(v) for v in d.values()):
        print('mismatch', n, d, flush=True)
out.write_text(json.dumps(data))
active = [k for k in keys if not any(any(d[k]) for d in data['edge'].values())]
print('passed edge', active, flush=True)
assert 'simd' in active and len(active) > 1
dist.init_process_group('hccl', init_method='tcp://127.0.0.1:29783', rank=0, world_size=1, device_id=device)
try:
    for name in ('history', 'dense'):
        data['cases'].append(full(name, active, data['repeats']))
        data['passed'] = len(data['cases']) == 2 and active == keys and all(
            not any(v) for case in data['cases'] for v in case['checks'].values())
        out.write_text(json.dumps(data, allow_nan=False) + '\n')
finally:
    dist.destroy_process_group()
assert data['passed']
