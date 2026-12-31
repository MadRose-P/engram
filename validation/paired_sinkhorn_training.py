"""Replay clipped training gradients through independent copies of the host optimizer."""
from time import perf_counter_ns
from types import SimpleNamespace
from unittest.mock import patch

import torch
import torch.distributed as dist
from fsdp_turbo.models.deepseek.deepseek_v41.engram import sinkhorn_optimizer
from fsdp_turbo.models.deepseek.deepseek_v41.engram.engram_optimizer import ActiveRowAdam
from fsdp_turbo.ops import registry


def attach_pairs(opt, adam_config=None):
    # Mirror table placement and state; never replace a live parameter or advance its step.
    backends = {"ds": "tilelang", "tr": "triton", "ac": "ascendc"}
    if adam_config is not None:
        backends = {"ds": "tilelang", "tr": "triton", "adam": None}
    copies, records = {}, []
    events = [torch.npu.Event(enable_timing=True) for _ in range(4)]
    original = sinkhorn_optimizer.sinkhorn_momentum

    def copy_model(optimizer, name):
        tables = []
        for table in optimizer.tables:
            w = table.weight
            weight = torch.empty_like(w, pin_memory=w.is_pinned()).copy_(w)
            tables.append(SimpleNamespace(weight=weight, mesh=table.mesh, embedding_dim=table.embedding_dim,
                                          logical_num_embeddings=table.logical_num_embeddings))
        lr = optimizer.param_groups[0]["lr"]
        if name == "adam":
            return ActiveRowAdam([t.weight for t in tables], lr=lr, betas=(
                adam_config["adam_beta1"], adam_config["adam_beta2"]), eps=float(adam_config["adam_epsilon"]))
        return type(optimizer)(tables, lr)

    def measure(name, gradients, lr, trace):
        replica = copies[name]
        replica.param_groups[0]["lr"] = lr
        cursor = iter(events)

        def timed(*args):
            next(cursor).record()
            mask = original(*args)
            next(cursor).record()
            return mask

        def run():
            torch.accelerator.synchronize()
            dist.barrier()
            torch.accelerator.synchronize()
            start = perf_counter_ns()
            replica.step(sparse_gradients=gradients)
            return (perf_counter_ns() - start) / 1.e6

        if name == "adam":
            return [run()]
        # Resolve only this op. All other model dispatch entries remain intact.
        fn = registry._BACKEND_REGISTRY["sinkhorn_momentum"][backends[name]]["npu"]
        with patch.dict(registry._CALLABLE_CACHE, {"sinkhorn_momentum": {"npu": fn}}), \
                patch.object(sinkhorn_optimizer, "sinkhorn_momentum", timed if trace else original):
            elapsed = run()
            assert registry._CALLABLE_CACHE["sinkhorn_momentum"]["npu"] is fn
            if not trace:
                return [elapsed]
            events[-1].synchronize()
            return [elapsed, events[0].elapsed_time(events[1]), events[2].elapsed_time(events[3])]

    @torch.no_grad()
    def compare(optimizer, args, kwargs):
        if not copies:
            for name in backends:
                copies[name] = copy_model(optimizer, name)
        gradients = kwargs["sparse_gradients"]
        lr = optimizer.param_groups[0]["lr"]
        i = len(records)
        names = list(backends)
        if i // 3 % 2:
            names.reverse()
        order = names[i % 3:] + names[:i % 3]
        # For each of the six orders, alternate instrumented and uninstrumented repeats.
        trace = adam_config is None or (i // 6 + i) % 2 == 0
        timings = {name: measure(name, gradients, lr, trace) for name in order}
        # Check outside both timing windows. The same rows and gradient values fed all copies.
        for j, grad in enumerate(gradients):
            rows = grad.indices()[0]
            ref = copies["ds"]
            w = ref.tables[j].weight
            values = w[rows].view(torch.int16)
            moments = ref.state[w]["momentum"][rows].view(torch.int32)
            for name in ("tr", "ac") if adam_config is None else ("tr",):
                other = copies[name]
                out = other.tables[j].weight
                assert torch.equal(values, out[rows].view(torch.int16))
                assert torch.equal(moments, other.state[out]["momentum"][rows].view(torch.int32))
        records.append(timings)

    opt.sparse_optimizer.register_step_pre_hook(compare)
    return records
