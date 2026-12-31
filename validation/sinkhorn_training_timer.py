"""Benchmark-only markers on real FSDPTurbo updates. Read events only after training."""
import ast
from importlib import import_module
import inspect
from textwrap import dedent
from time import perf_counter_ns, thread_time_ns

import torch
from fsdp_turbo.models.deepseek.deepseek_v41.engram import sinkhorn_optimizer as module
from fsdp_turbo.models.deepseek.deepseek_v41.engram.sinkhorn_optimizer import sinkhorn_momentum


# Keep the production statements verbatim. Only the _stamp calls are extra.
def _detailed(self, table, grad, lr):
    _stamp(self, "start")
    weight = table.weight
    device = torch.device(table.mesh.device_type)
    group = table.mesh.get_group()
    if grad is None:
        # Each benchmark table must receive a gradient.
        raise AssertionError("Missing table gradient")

    grad = grad.coalesce()
    rows = grad.indices()[0]
    self.initialize_state(weight)
    state = self.state[weight]
    host_w, host_m = self._buffers(len(rows), table)
    _stamp(self, "buffers")
    torch.index_select(weight.detach(), 0, rows, out=host_w)
    _stamp(self, "w_gather", "w_start")
    original = host_w.to(device, non_blocking=True)
    weights = original.to(torch.float8_e4m3fn)
    _stamp(self, "w_send", "w_end")
    torch.index_select(state["momentum"], 0, rows, out=host_m)
    _stamp(self, "m_gather", "mg_start")
    momentum = host_m.to(device, non_blocking=True)
    packed = grad.values().to(device=device, dtype=torch.bfloat16).contiguous()
    _stamp(self, "mg_send", "op_start")
    keep = sinkhorn_momentum(
        weights, momentum, packed, lr, table.logical_num_embeddings, group
    )
    _stamp(self, "op_submit", "op_end")
    host_m.copy_(momentum, non_blocking=True)
    host_w.copy_(torch.where(keep[:, None], weights.bfloat16(), original))
    _stamp(self, "return", "return_end")
    state["momentum"].index_copy_(0, rows, host_m)
    _stamp(self, "m_write")
    weight.index_copy_(0, rows, host_w)
    state["step"] += 1
    _stamp(self, "w_write")


def _check_body(method):
    # Compare the nonempty path independently of comments, whitespace and markers.
    def statements(fn):
        body = ast.parse(dedent(inspect.getsource(fn))).body[0].body
        return [ast.dump(x) for x in body if not (
            isinstance(x, ast.Expr) and isinstance(x.value, ast.Call) and
            isinstance(x.value.func, ast.Name) and x.value.func.id == "_stamp"
            or isinstance(x, ast.If) and ast.unparse(x.test) == "grad is None"
        )]
    if statements(method) != statements(_detailed):
        raise RuntimeError("Host update changed; review the measurement boundaries")


def _stamp(optimizer, host, event=None):
    timer = optimizer._bench_timer
    if host == "start":
        timer.next_table()
    if event:
        timer.current[event].record()
    timer.clock[host] = perf_counter_ns()


class _Launch:
    """Time host submission and the corresponding stream interval independently."""

    def __init__(self, timer, kernel, name):
        self.timer, self.kernel, self.name = timer, kernel, name

    def __getitem__(self, grid):
        launch = self.kernel[grid]

        def call(*args, **kwargs):
            timer, name = self.timer, self.name
            timer.current[name + "_in"].record()
            start = perf_counter_ns()
            cpu = thread_time_ns()
            result = launch(*args, **kwargs)
            timer.clock[name + "_cpu"] = (thread_time_ns() - cpu) / 1e6
            timer.clock[name + "_wall"] = (perf_counter_ns() - start) / 1e6
            timer.current[name + "_out"].record()
            return result
        return call


class TrainingTimer:
    def __init__(self, optimizer, mode, steps):
        self.mode = mode
        self.original = module.sinkhorn_momentum
        self.update = optimizer._update
        self.samples = []
        self.step = 0
        self.anchors = []
        self.calibration = []
        if mode == "parts":
            _check_body(optimizer._update)
            optimizer._bench_timer = self
        fields = ("op_start", "op_end")
        if mode == "parts":
            fields += ("w_start", "w_end", "mg_start", "return_end")
        if mode in ("collectives", "probe"):
            self.balance = import_module("fsdp_turbo.ops.sinkhorn_momentum._balance")
            self.reduce = self.balance._sum
            fields += tuple(f"{i}_{edge}" for i in range(6) for edge in ("in", "out"))
        if mode == "probe":
            self.backend = import_module("fsdp_turbo.ops.sinkhorn_momentum.sinkhorn_momentum_triton")
            self.probes = {k: _Launch(self, getattr(self.backend, "_" + k), k) for k in ("prepare", "writeback")}
            fields += tuple(f"{k}_{edge}" for k in self.probes for edge in ("in", "out"))
        # Allocate and initialize every event before the first warm-up step.
        self.slots = [{key: torch.npu.Event(enable_timing=True) for key in fields}
                      for _ in range(steps * len(optimizer.tables))]
        for slot in self.slots:
            for event in slot.values():
                event.record()
        self.available = iter(self.slots)
        self.hooks = [optimizer.register_step_pre_hook(self.begin),
                      optimizer.register_step_post_hook(self.end)]

    def begin(self, optimizer, args, kwargs):
        self.step += 1
        self.samples.append([])
        # Warmup ends at step 6 or 10. The measured cycle is plain, marked, marked, plain.
        if self.step % 4 in (0, 1):
            if self.mode != "parts":
                module.sinkhorn_momentum = self.marked
            else:
                optimizer._update = _detailed.__get__(optimizer)

    def next_table(self):
        self.clock, self.current = {}, next(self.available)
        self.samples[-1].append((self.clock, self.current))

    def marked(self, *args):
        self.next_table()
        if self.mode == "probe":
            for k, probe in self.probes.items():
                setattr(self.backend, "_" + k, probe)
        if self.mode in ("collectives", "probe"):
            self.round = 0
            self.balance._sum = self.measured_sum
        self.current["op_start"].record()
        try:
            result = self.original(*args)
        finally:
            if self.mode in ("collectives", "probe"):
                self.balance._sum = self.reduce
            if self.mode == "probe":
                for k, probe in self.probes.items():
                    setattr(self.backend, "_" + k, probe.kernel)
        self.current["op_end"].record()
        return result

    def measured_sum(self, value, group):
        i = self.round
        self.round += 1
        assert value.numel() == (1 if i == 0 else 256) and group is not None
        self.current[f"{i}_in"].record()
        self.clock[f"{i}_submit_ns"] = perf_counter_ns()
        result = self.reduce(value, group)
        self.current[f"{i}_out"].record()
        return result

    def anchor(self):
        """Map elapsed device time to the common monotonic host clock outside training."""
        samples = []
        torch.npu.synchronize()
        for _ in range(12):
            event = torch.npu.Event(enable_timing=True)
            before = perf_counter_ns()
            event.record()
            event.synchronize()
            after = perf_counter_ns()
            samples.append((after - before, (after + before) // 2, event))
        width, mid, event = min(samples, key=lambda x: x[0])
        self.anchors.append(event)
        self.calibration.append({"mid_ns": mid, "width_ns": width})

    def end(self, optimizer, args, kwargs):
        module.sinkhorn_momentum = self.original
        if self.mode == "parts":
            optimizer._update = self.update

    def close(self, optimizer):
        for hook in self.hooks:
            hook.remove()
        if self.mode == "parts":
            del optimizer._update, optimizer._bench_timer

    def results(self):
        if self.anchors:
            first, last = self.anchors
            low, high = [point["mid_ns"] for point in self.calibration]
            span = first.elapsed_time(last)
            assert span > 0 and high > low
            self.calibration[-1]["device_span_ms"] = span

            def host_ns(event):
                return low + round(first.elapsed_time(event) / span * (high - low))

        def values(host, events):
            def elapsed(first, last):
                return events[first].elapsed_time(events[last])
            data = {"operator": elapsed("op_start", "op_end")}
            if self.anchors:
                data["op_start_ns"] = host_ns(events["op_start"])
                data["op_end_ns"] = host_ns(events["op_end"])
            if self.mode in ("collectives", "probe"):
                data["reductions"] = [
                    dict(count=1 if i == 0 else 256, submit_ns=host[f"{i}_submit_ns"],
                         arrival_ns=host_ns(events[f"{i}_in"]), done_ns=host_ns(events[f"{i}_out"]),
                         interval_ms=elapsed(f"{i}_in", f"{i}_out")) for i in range(6)]
            if self.mode == "probe":
                for name, start, end in (("prepare", "op_start", "0_in"), ("writeback", "5_out", "op_end")):
                    data[name] = dict(before=elapsed(start, name + "_in"),
                                      stream=elapsed(name + "_in", name + "_out"),
                                      after=elapsed(name + "_out", end),
                                      submit=host[name + "_wall"], cpu=host[name + "_cpu"])
            if self.mode == "parts":
                data.update(w_h2d=elapsed("w_start", "w_end"), mg_h2d=elapsed("mg_start", "op_start"),
                            select_d2h=elapsed("op_end", "return_end"))
                data["host"] = {b: (host[b] - host[a]) / 1e6 for a, b in zip(host, list(host)[1:])}
            return data
        return [[values(h, e) for h, e in step] for step in self.samples]
