"""Four-rank PTB language modelling with native FSDPTurbo host lookup and 256-wide offloaded updates."""
import argparse
from contextlib import nullcontext
import gc
import hashlib
import json
import math
import os
from pathlib import Path
import statistics
import sys
import time

from benchmark_sinkhorn_local import bind_rank, visible_devices

if __name__ == '__main__':
    if sys.argv[1:2] != ['--bound']:
        bind_rank(__file__)
    sys.argv.pop(1)

import numpy as np
import torch
import torch.distributed as dist
import torch_npu
from tokenizers import Tokenizer, models
from transformers import PreTrainedTokenizerFast
from fsdp_turbo.models.deepseek.deepseek_v41.adapter import _build_deepseek_v41_model, initialize_deepseek_v41_model
from fsdp_turbo.models.deepseek.deepseek_v41.engram.engram import build_compressed_token_map
from fsdp_turbo.models.deepseek.deepseek_v41.model_args import ModelArgs
from fsdp_turbo.ops.registry import set_ops_backend_config
from sinkhorn_update import RECIPE, WEIGHT_STEP, WIDTH


def digest(tensor):
    data = tensor.detach().contiguous().view(torch.uint8).cpu().numpy()
    return hashlib.sha256(memoryview(data)).hexdigest()


def corpus(root):
    def words(split):
        path = root / f'ptb.{split}.txt'
        return [w for line in path.read_text().splitlines() for w in (*line.split(), '<eos>')]
    train = words('train')
    vocab = {w: i for i, w in enumerate(sorted(set(train)))}
    unk = vocab['<unk>']
    return vocab, {name: torch.tensor([vocab.get(w, unk) for w in src]) for name, src in
                   [('train', train), ('valid', words('valid')), ('test', words('test'))]}


def batches(tokens, batch, length, device, steps=None):
    # Adjacent blocks share one context word. Score every next word exactly once in full evaluation.
    per_step = dist.get_world_size() * batch * length
    total = math.ceil((len(tokens) - 1) / per_step) if steps is None else steps
    if steps is not None and steps * per_step + 1 > len(tokens):
        raise ValueError('training schedule exceeds one pass through PTB')
    positions = torch.arange(length + 1) + (dist.get_rank() * batch + torch.arange(batch))[:, None] * length
    result = []
    for i in range(total):
        idx = positions + i * per_step
        result.append((tokens[idx.clamp_max(len(tokens) - 1)].to(device), (idx[:, 1:] < len(tokens)).to(device)))
    return result


def checkpoint_arrays(checkpoint, source_layer):
    index = json.loads((checkpoint / 'model.safetensors.index.json').read_text())['weight_map']
    key = f'layers.{source_layer}.engram.embed.'
    file = checkpoint / index[key + 'weight']
    with file.open('rb') as f:
        size = int.from_bytes(f.read(8), 'little')
        hdr = json.loads(f.read(size))
    def array(name, dtype):
        spec = hdr[key + name]
        if spec['dtype'] != dtype:
            raise ValueError(f'Unexpected checkpoint format {spec}')
        return np.memmap(file, dtype='uint8', mode='c', offset=8 + size + spec['data_offsets'][0], shape=tuple(spec['shape']))
    return array('weight', 'F8_E4M3'), array('scale', 'F8_E8M0')


def initialize_table(table, checkpoint, source_layer, out=None, *, source_start=None):
    weights, scales = checkpoint_arrays(checkpoint, source_layer)
    start = len(weights) * dist.get_rank() // dist.get_world_size() if source_start is None else source_start
    for offset in range(0, table.local_rows, 8192):
        end = min(offset + 8192, table.local_rows)
        rows = slice(start + offset, start + end)
        raw = torch.from_numpy(weights[rows]).view(torch.float8_e4m3fn).float().view(-1, 8, 32)
        exp = torch.from_numpy(scales[rows]).int()
        if (exp == 255).any():
            raise ValueError('NaN block scale in source weights')
        decoded = torch.ldexp(raw, (exp - 127).unsqueeze(-1)).reshape(-1, WIDTH)
        if not decoded.isfinite().all() or decoded.abs().max() > 448:
            raise ValueError('Unexpected value outside finite unscaled FP8 range')
        quant = decoded.to(torch.float8_e4m3fn)
        if out is not None:
            out[offset:end].copy_(quant.view(torch.uint8))
        table.weight.data[offset:end].copy_(quant.float())
    return [start, start + table.local_rows]


class State:
    def __init__(self, table, checkpoint, layer, device, count_rows=False):
        self.table = table
        shape = (table.local_rows, WIDTH)
        self.weight = torch.empty(shape, dtype=torch.uint8, pin_memory=True)
        self.momentum = torch.zeros(shape, dtype=torch.float32, pin_memory=True)
        self.gradient = torch.empty(shape, dtype=torch.bfloat16, device=device)
        self.source_range = initialize_table(table, checkpoint, layer, self.weight)
        self.seen = torch.zeros(shape[0], dtype=torch.bool)
        self.count_rows = count_rows
        if count_rows:
            self.ever_kept = torch.zeros_like(self.seen)
            self.ever_changed = torch.zeros_like(self.seen)

    def init_master(self):
        # All groups start from the same quantized values, including subnormals.
        self.master = torch.empty(self.weight.shape, dtype=torch.float32, pin_memory=True)
        for start in range(0, len(self.weight), 16384):
            block = slice(start, start + 16384)
            self.master[block].copy_(self.weight[block].view(torch.float8_e4m3fn).float())

    def collect_gradient(self):
        sparse = self.table.pending_sparse_grad().coalesce()
        indices = sparse.indices()[0]
        self.seen[indices] = True
        grad = sparse.values().div(dist.get_world_size()).to(torch.bfloat16)
        if self.count_rows:
            self.touched_count = indices.numel()
            self.nonzero_rows = indices[grad.ne(0).any(dim=1)]
        self.gradient.zero_()
        self.gradient.index_copy_(0, indices.to(self.gradient.device), grad.to(self.gradient.device))
        self.table.clear_sparse_gradient()

    def update(self, mode, events=None, refresh_times=None, trace=False, probe=False, *,
               weight_step=WEIGHT_STEP, reduction_probe=None):
        if mode == 'frozen':
            # Preserve lookup, backward and gradient collection. No W/M change.
            return None
        from benchmark_sinkhorn_offload_training import update_shard
        mask = update_shard(self, mode, events=events, trace=trace, weight_step=weight_step,
                            reduction_probe=reduction_probe)
        label = torch.profiler.record_function('Engram/refresh_BF16_lookup') if trace else nullcontext()
        with label:
            # The blocking mask copy on the same stream waits for the W/M commit.
            keep = mask.cpu()
            started = time.perf_counter_ns() if refresh_times is not None else None
            kept_indices = keep.nonzero().flatten()
            rows = self.weight.index_select(0, kept_indices).view(torch.float8_e4m3fn).float().to(torch.bfloat16)
            if probe:
                self.probe = probe_rounding(self, kept_indices, rows)
            if self.count_rows:
                # The host lookup still contains the previous FP8 values expanded exactly to BF16.
                previous = self.table.weight.data.index_select(0, kept_indices)
                changed_indices = kept_indices[rows.ne(previous).any(dim=1)]
                self.ever_kept[kept_indices] = True
                self.ever_changed[changed_indices] = True
                self.row_counts = dict(
                    touched=self.touched_count, nonzero_gradient=self.nonzero_rows.numel(),
                    kept=kept_indices.numel(), kept_with_nonzero_gradient=int(keep[self.nonzero_rows].sum()),
                    changed=changed_indices.numel(), ever_touched=int(self.seen.sum()),
                    ever_kept=int(self.ever_kept.sum()), ever_changed=int(self.ever_changed.sum()),
                )
            self.table.weight.data.index_copy_(0, kept_indices, rows)
            if refresh_times is not None:
                refresh_times.append((time.perf_counter_ns() - started) / 1e6)
        return mask


def replay_direction(state, indices):
    """Recompute the normalized FP32 direction from G and the new momentum."""
    beta, _, eps, k = RECIPE
    device = state.gradient.device
    g = state.gradient.index_select(0, indices.to(device)).float()
    m = state.momentum.index_select(0, indices).to(device)
    x = g.mul_(1 - beta).add_(m, alpha=beta)
    for _ in range(k // 2):
        x.div_(torch.linalg.vector_norm(x, dim=1, keepdim=True) + eps)
        energy = x.square().sum(dim=0)
        dist.all_reduce(energy)
        x.div_(energy.sqrt_().add_(eps))
    x.div_(torch.linalg.vector_norm(x, dim=1, keepdim=True) + eps)
    direction = x.mul_(math.sqrt(WIDTH)).cpu()
    if not torch.isfinite(direction).all():
        raise ArithmeticError("Nonfinite FP32 direction in rounding probe")
    return direction


def probe_rounding(state, indices, stored):
    """Replay kept rows in FP32 without modifying optimizer state or lookup data."""
    direction = replay_direction(state, indices)
    old = state.table.weight.detach().index_select(0, indices).float()
    delta = direction * WEIGHT_STEP
    changed = stored.ne(old)
    stats = dict(kept=len(indices), actual_changed=int(changed.any(dim=1).sum()),
                 actual_changed_elements=int(changed.sum()), max_abs_delta=float(delta.abs().max()) if len(indices) else 0.,
                 replay=[])
    if len(indices):
        def sample(flat_index):
            row, col = divmod(int(flat_index), WIDTH)
            local = int(indices[row])
            return dict(local_row=local, table_row=state.table.row_start + local, column=col,
                        old=float(old[row, col]), delta=float(delta[row, col]),
                        fp32=float(old[row, col] - delta[row, col]), actual_fp8=float(stored[row, col]),
                        gradient_nonzero=bool(state.gradient[local].ne(0).any()))
        stats["largest_update"] = sample(delta.abs().argmax())
        if stats["actual_changed"]:
            stats["first_change"] = sample(changed.flatten().to(torch.uint8).argmax())
    # The paper uses 5x the base learning rate and a 0.18 correction.
    for step in (WEIGHT_STEP, 2.6e-4 * 5 * .18, .0005 * 5 * .18):
        value = old - direction * step
        fp8 = value.clamp(-448, 448).to(torch.float8_e4m3fn).float()
        stats['replay'].append(dict(step=step, fp32_changed=int(value.ne(old).any(dim=1).sum()),
                                    fp8_changed=int(fp8.ne(old).any(dim=1).sum())))
    return stats


def ptb_model_args(args, vocab, *, depth=6, layers=(1, 4), storage="host_offload"):
    torch.manual_seed(args.seed)
    tokenizer = PreTrainedTokenizerFast(tokenizer_object=Tokenizer(models.WordLevel(vocab, unk_token='<unk>')))
    _, compressed = build_compressed_token_map(tokenizer)
    rows = args.rows * dist.get_world_size()
    # Main infers request capacity at lookup; the pinned PTB branch needs it up front.
    capacity = {"max_batch_size": args.batch} if "max_batch_size" in ModelArgs.__dataclass_fields__ else {}
    cfg = ModelArgs(**capacity, max_seq_len=args.length + 1, vocab_size=len(vocab), dim=256,
                    moe_inter_dim=512, n_layers=depth, n_mtp_layers=0, n_heads=4, n_routed_experts=4,
                    n_activated_experts=2, q_lora_rank=64, head_dim=getattr(args, "attention_dim", 64),
                    rope_head_dim=getattr(args, "rope_dim", 32), o_groups=1,
                    o_lora_rank=64, window_size=getattr(args, "window", args.length + 1),
                    compress_ratios=(0,) * depth, kv_source_layers=(),
                    index_source_layers=(), original_seq_len=0, engram_layer_ids=layers, engram_max_ngram_size=3,
                    engram_num_embeddings=(rows, rows), engram_vocab_size=rows // 4 - 256, engram_n_heads=2,
                    engram_head_dim=WIDTH, engram_compressed_vocab_size=compressed, engram_storage_backend=storage)
    return tokenizer, cfg


def build_backbone(args, vocab, device, *, depth=6, layers=(1, 4), storage="host_offload", a5=None):
    tokenizer, cfg = ptb_model_args(args, vocab, depth=depth, layers=layers, storage=storage)
    options = {}
    if a5:
        cfg.ops = a5["ops"]
        options["head_compute_dtype"] = a5["model"]["head_compute_dtype"]
    model = _build_deepseek_v41_model(cfg, tokenizer=tokenizer, **options)
    initialize_deepseek_v41_model(model)
    set_ops_backend_config(a5["ops"] if a5 else {'mhc_pre_sinkhorn_premix': 'eager', 'mhc_post': 'eager'})
    modules = [model.model.layers[i].engram for i in layers]
    tables = [m.embed for m in modules]
    for m in modules:
        m.embed = torch.nn.Identity()
    model.to(device)
    return model, modules, tables


def build(args, vocab, device, mesh, *, depth=6, layers=(1, 4)):
    model, modules, tables = build_backbone(args, vocab, device, depth=depth, layers=layers)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.0005, weight_decay=0.0, foreach=False)
    for m, t in zip(modules, tables, strict=True):
        if mesh.size() == 1:
            # The pinned branch only materializes EP>1. For the single-owner
            # control, initialize its local storage and reuse TorchHostFetch.
            from fsdp_turbo.models.deepseek.deepseek_v41.engram.host_offload_engram import TorchHostOffloadEngram
            if not isinstance(t, TorchHostOffloadEngram) or t.slots_per_hash != 1:
                raise ValueError("Single-owner control needs a one-slot Torch host table")
            t.mesh, t.local_rows = mesh, t.num_embeddings
            local = torch.empty(t.weight.shape, dtype=t.weight.dtype, pin_memory=t.pin_memory, device="cpu")
            t.weight = torch.nn.Parameter(local, requires_grad=t.weight.requires_grad)
            t.weight._engram_host_offload = True
            t._grad_keepalive = torch.zeros((), device=device, requires_grad=True)
        else:
            t.shard_(mesh)
        m.embed = t
    states = [State(t, args.checkpoint, i, device, args.row_counts) for t, i in zip(tables, (1, 14), strict=True)]
    return model, states, optimizer


@torch.no_grad()
def evaluate(model, data, device):
    model.eval()
    tally = torch.zeros(4, dtype=torch.float64, device='cpu')
    predictions = hashlib.sha256()
    for ids, mask in data:
        logits = model(input_ids=ids).logits[:, :-1].float()
        targets = ids[:, 1:].contiguous()
        loss = torch.nn.functional.cross_entropy(logits.flatten(0, 1), targets.flatten(), reduction='none').view_as(targets)
        top = logits.topk(5).indices
        hit = top == targets.unsqueeze(-1)
        sums = torch.stack([(loss * mask).sum(), (hit[:, :, 0] & mask).sum(), (hit.any(-1) & mask).sum(), mask.sum()])
        tally += sums.detach().cpu().double()
        predictions.update(top[:, :, 0].cpu().contiguous().numpy()[mask.cpu().numpy()].tobytes())
    gathered = [None] * dist.get_world_size()
    dist.all_gather_object(gathered, (tally.tolist(), predictions.hexdigest()))
    loss, top1, top5, count = [sum(v) for v in zip(*(x[0] for x in gathered), strict=True)]
    return dict(words=int(count), nll=loss/count, perplexity=math.exp(loss/count), top1=top1/count, top5=top5/count,
                prediction_sha256_by_rank=[x[1] for x in gathered])


def state_signature(model, states):
    params = hashlib.sha256()
    for name, p in model.named_parameters():
        if getattr(p, '_engram_host_offload', False):
            continue
        params.update(name.encode())
        params.update(bytes.fromhex(digest(p)))
    local = dict(backbone=params.hexdigest(), tables=[dict(weight=digest(s.weight), momentum=digest(s.momentum),
                 lookup_bf16=digest(s.table.weight), seen=int(s.seen.sum()), source_range=s.source_range) for s in states])
    if hasattr(states[0], 'master'):
        local['masters'] = [digest(s.master) for s in states]
    result = [None] * dist.get_world_size()
    dist.all_gather_object(result, local)
    return result


@torch.no_grad()
def evaluate_initial_tables(model, states, initial, valid, device):
    """After all training and scoring, swap just the lookup values back to step 0."""
    local = []
    for state, original in zip(states, initial, strict=True):
        changed = elements = master_rows = 0
        for start in range(0, len(original), 16384):
            sl = slice(start, start + 16384)
            old = original[sl].view(torch.float8_e4m3fn).float()
            new = state.weight[sl].view(torch.float8_e4m3fn).float()
            if not new.isfinite().all() or not torch.equal(new, state.table.weight[sl].float()):
                raise RuntimeError("Invalid weight or stale host lookup")
            if hasattr(state, 'master'):
                master = state.master[sl]
                if not torch.equal(new, master.to(torch.float8_e4m3fn).float()):
                    raise RuntimeError("FP8 weight differs from rounded FP32 master")
                master_rows += int(master.ne(old).any(dim=1).sum())
            diff = new.ne(old)
            changed += int(diff.any(dim=1).sum())
            elements += int(diff.sum())
            state.table.weight[sl].copy_(old)
        local.append(dict(layer=state.table.layer_id, changed_rows=changed, changed_elements=elements))
        if hasattr(state, 'master'):
            local[-1]['master_changed_rows'] = master_rows
    by_rank = [None] * dist.get_world_size()
    dist.all_gather_object(by_rank, local)
    return dict(changes_by_rank=by_rank, validation=evaluate(model, valid, device))


def profile_updates(model, states, optimizer, train, mode, trace_dir, *, pipe=False):
    from benchmark_sinkhorn_offload_training import PHASES, profile_context
    from compare_sinkhorn_tilelang_training import train_step
    samples = []
    for ids, _ in train[-5:]:
        tables = []

        def measure(state):
            events, refresh = [], []
            mask = state.update(mode, events=events, refresh_times=refresh)
            tables.append((state.table.layer_id, events, refresh[0]))
            return mask

        train_step(model, states, optimizer, ids, mode, None, table_update=measure)
        samples.append([
            dict(layer=layer, refresh_cpu_ms=refresh, **{
                phase: left.elapsed_time(right)
                for phase, left, right in zip(PHASES, events[:-1], events[1:], strict=True)
            })
            for layer, events, refresh in tables
        ])

    def trace_update(state):
        with torch.profiler.record_function(f'Engram/layer_{state.table.layer_id}'):
            return state.update(mode, trace=True)

    with profile_context(trace_dir, mode, pipe=pipe):
        train_step(model, states, optimizer, train[-1][0], mode, None, table_update=trace_update)
    gathered = [None] * dist.get_world_size()
    dist.all_gather_object(gathered, samples)
    return gathered


def main():
    from compare_sinkhorn_tilelang_training import train_step
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--ptb', type=Path, required=True)
    p.add_argument('--checkpoint', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--rows', type=int, default=3_000_000)
    p.add_argument('--steps', type=int, default=256)
    p.add_argument('--batch', type=int, default=4)
    p.add_argument('--length', type=int, default=128)
    p.add_argument('--seed', type=int, default=1541)
    p.add_argument('--valid-batches', type=int, default=8)
    p.add_argument('--trace-dir', type=Path, help='Run separate device-event samples and export a rank-0 device trace')
    p.add_argument('--pipe', action='store_true', help='Collect per-kernel PipeUtilization counters in the rank-0 trace')
    p.add_argument('--row-counts', action='store_true', help='Record per-rank touched, threshold-kept and changed rows')
    p.add_argument('--probe-first-step', action='store_true', help='Replay first-step rounding on kept rows outside steady-state timings')
    p.add_argument('--probe-steps', type=int, nargs='+', default=[],
                   help='Replay FP32 rounding on specific steps (diagnostic run, not for timing)')
    p.add_argument('--compare-initial', action='store_true',
                   help='After scoring, measure final numeric changes and re-evaluate with initial lookup values')
    p.add_argument('--modes', nargs='+', choices=['baseline','fused_prepare_writeback','frozen','fp32_master'],
                   default=['baseline','fused_prepare_writeback'])
    args = p.parse_args()
    if args.pipe and args.trace_dir is None:
        p.error('--pipe requires --trace-dir')
    if any(i < 1 or i > args.steps for i in args.probe_steps):
        p.error('--probe-steps must be between 1 and --steps')
    if 'frozen' in args.modes and (args.row_counts or args.probe_first_step or args.probe_steps or args.trace_dir):
        p.error('frozen has no optimizer update to profile or probe')
    if 'fp32_master' in args.modes and (args.probe_first_step or args.probe_steps):
        p.error('the rounding probe assumes a directly updated FP8 weight')
    if args.compare_initial and args.trace_dir:
        p.error('evaluate the initial tables and profile in separate runs')
    device = torch.device('npu', int(os.environ['LOCAL_RANK']))
    torch.npu.set_device(device)
    torch.use_deterministic_algorithms(True, warn_only=True)
    dist.init_process_group('hccl', device_id=device)
    try:
        assert dist.get_world_size() == 4
        mesh = dist.device_mesh.DeviceMesh.from_group(dist.group.WORLD, 'npu')
        vocab, splits = corpus(args.ptb)
        train = batches(splits['train'], args.batch, args.length, device, args.steps)
        valid = batches(splits['valid'], args.batch, args.length, device)[:args.valid_batches]
        test = batches(splits['test'], args.batch, args.length, device)
        result = dict(seed=args.seed, device=torch.npu.get_device_name(), cards=visible_devices(),
                      torch=str(torch.__version__), torch_npu=torch_npu.__version__, recipe=RECIPE, vocab=len(vocab),
                      data_sha256={k:hashlib.sha256((args.ptb / f'ptb.{k}.txt').read_bytes()).hexdigest() for k in splits},
                      words_per_step=args.batch*args.length*4, split_words={k:len(v) for k,v in splits.items()}, runs=[])
        def save():
            if dist.get_rank() == 0:
                args.output.write_text(json.dumps(result, indent=2)+'\n')
        for mode in args.modes:
            model, states, opt = build(args, vocab, device, mesh)
            if mode == 'fp32_master':
                for state in states:
                    state.init_master()
                del state
            initial = [s.weight.clone() for s in states] if args.compare_initial else None
            run = dict(mode=mode, rows_per_rank=states[0].weight.shape[0],
                       backbone_parameters=sum(p.numel() for group in opt.param_groups for p in group['params']),
                       records=[], validation={}, initial_state=state_signature(model, states))
            result['runs'].append(run)
            run['validation'][0] = evaluate(model, valid, device)
            save()
            for i,(ids, _) in enumerate(train, 1):
                mem = {}
                probe = (args.probe_first_step and i == 1) or i in args.probe_steps
                loss, upd, wall, extra, masks = train_step(model, states, opt, ids, mode, None,
                                                          table_update=lambda t:t.update(mode, probe=probe), memory_log=mem)
                del masks
                if probe:
                    samples = [None] * dist.get_world_size()
                    dist.all_gather_object(samples, {s.table.layer_id: s.probe for s in states})
                    if i == 1:
                        run['first_step_probe'] = samples
                    else:
                        run.setdefault('rounding_by_step', {})[i] = samples
                if not math.isfinite(loss):
                    raise RuntimeError(f'Non-finite training loss at {i}')
                run['records'].append(dict(step=i, loss=loss, update_ms=upd, step_ms=wall,
                                           peak_bytes=mem['allocated'], before_update_bytes=mem['before_update_allocated'],
                                           update_peak_bytes=mem['update_allocated'], update_extra_bytes=extra,
                                           update_peak_reserved_bytes=mem['update_reserved'],
                                           update_peak_bytes_by_layer={
                                               s.table.layer_id: peak for s, peak in
                                               zip(states, mem['table_allocated'], strict=True)}))
                if args.row_counts:
                    local = {s.table.layer_id: s.row_counts for s in states}
                    by_rank = [None] * dist.get_world_size()
                    dist.all_gather_object(by_rank, local)
                    run['records'][-1]['row_counts_by_rank'] = by_rank
                if i % 32 == 0 or i == len(train):
                    run['validation'][i] = evaluate(model, valid, device)
                    save()
                    if dist.get_rank()==0:
                        print(mode,i,loss,run['validation'][i]['perplexity'], flush=True)
            run['test'] = evaluate(model, test, device)
            run['final_state'] = state_signature(model, states)
            if initial is not None:
                run['initial_table_control'] = evaluate_initial_tables(model, states, initial, valid, device)
                del initial
            timed = run['records'][min(8,len(train)//4):]
            run['timing'] = dict(p50_ms=statistics.median(r['step_ms'] for r in timed),
                                 p95_ms=sorted(r['step_ms'] for r in timed)[math.ceil(.95*len(timed))-1],
                                 words_per_s=result['words_per_step']*1000/statistics.mean(r['step_ms'] for r in timed),
                                 update_p50_ms=statistics.median(r['update_ms'] for r in timed),
                                 peak_bytes=max(r['peak_bytes'] for r in timed))
            save()
            if args.trace_dir is not None:
                if dist.get_rank() == 0:
                    print(f'Profiling {mode}', flush=True)
                run['profile_samples_ms_by_rank'] = profile_updates(
                    model, states, opt, train, mode, args.trace_dir, pipe=args.pipe)
                save()
            del model, states, opt
            gc.collect()
            torch.npu.empty_cache()
    finally:
        dist.destroy_process_group()


if __name__ == '__main__':
    main()
