"""Check full V4.1-Flash A5 memory floors against local safetensors headers, without accelerators."""
import argparse
import hashlib
import json
from pathlib import Path

import yaml
from safetensors import safe_open


def _checkpoint_tables(checkpoint: Path, model: dict) -> dict:
    config = json.loads((checkpoint / "config.json").read_text())
    text = config["text_config"]
    for key, source in {
        "n_layers": "num_hidden_layers", "dim": "hidden_size", "moe_inter_dim": "moe_intermediate_size",
        "n_routed_experts": "n_routed_experts", "engram_layer_ids": "engram_layer_ids",
    }.items():
        if text[source] != model[key]:
            raise ValueError(f"Model and checkpoint disagree on {key}")
    index = json.loads((checkpoint / "model.safetensors.index.json").read_text())["weight_map"]
    files = sorted(set(index.values()))
    if any(Path(name).name != name or not (checkpoint / name).is_file() for name in files):
        raise ValueError("Missing or invalid checkpoint shard")
    tables = {}
    for layer, rows in zip(model["engram_layer_ids"], model["engram_num_embeddings"], strict=True):
        name = f"layers.{layer}.engram.embed.weight"
        with safe_open(checkpoint / index[name], framework="numpy") as shard:
            header = shard.get_slice(name)
            shape = header.get_shape()
            if shape != [rows, model["engram_head_dim"]]:
                raise ValueError(f"Unexpected shape: {name}: {shape}")
            tables[name] = dict(shape=shape, dtype=header.get_dtype())
    return dict(model_type=config["model_type"], expert_dtype=config["quantization_config"]["expert_dtype"],
                indexed_shards=len(files), tables=tables)


def _report(source: Path, checkpoint: Path, hbm_gib: int) -> dict:
    example = source / "examples/deepseek_v41"
    recipe = example / "config_A5.yaml"
    full = example / "model_config/config_full_bf16.json"
    cfg = yaml.safe_load(recipe.read_text())
    model = json.loads(full.read_text())
    mesh = cfg["distributed"]
    # This lower bound only applies to the unmodified A5 expert/VP layout.
    if not (cfg["model"]["torch_dtype"] == model["dtype"] == "bf16" and model["expert_dtype"] is None
            and cfg["model"]["engram_storage_backend"] == "elastic_buffer"
            and not mesh["fsdp_plan"].get("cpu_offload", False)
            and mesh["expert_parallel_size"] == mesh["fully_shard_parallel_size"] == mesh["vocab_parallel_size"] == 8
            and mesh["expert_fully_shard_parallel_size"] == mesh["tensor_parallel_size"] == 1
            and cfg["quantization"]["quantization_plan"] is None):
        raise ValueError("Expected upstream A5 BF16, FSDP8/EP8/VP8, without dense CPU offload")
    ranks = mesh["vocab_parallel_size"]
    local_experts, remainder = divmod(model["n_routed_experts"], mesh["expert_parallel_size"])
    if remainder:
        raise ValueError("Expected equal expert partitions")
    # gate_up_proj contains two projections; down_proj is the third.
    expert_params = model["n_layers"] * local_experts * 3 * model["dim"] * model["moe_inter_dim"]
    # HostOffloadEngram aligns before VP sharding, then rounds up per owner.
    aligned = [(n + 2047) // 2048 * 2048 for n in model["engram_num_embeddings"]]
    local_rows = [(n + ranks - 1) // ranks for n in aligned]
    elements = sum(local_rows) * model["engram_head_dim"]
    return dict(
        inputs_sha256={f.name: hashlib.sha256(f.read_bytes()).hexdigest() for f in [recipe, full]},
        checkpoint=_checkpoint_tables(checkpoint, model),
        n_layers=model["n_layers"], vision_layers=model["vision_n_layers"], experts_per_layer_per_rank=local_experts,
        active_experts_per_token=model["n_activated_experts"], vp=ranks, local_rows=local_rows,
        device_capacity_bytes=hbm_gib * 2**30,
        per_device_minimum_bytes=dict(routed_expert_weights_bf16=2 * expert_params,
                                      resident_engram_fp8_w_fp32_m=5 * elements),
        host_per_node_table_bytes=dict(bf16_weights=2 * elements * ranks,
                                       bf16_weights_and_two_fp32_adam_states=10 * elements * ranks),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--hbm-gib", type=int, required=True)
    args = parser.parse_args()
    print(json.dumps(_report(args.source, args.checkpoint, args.hbm_gib), indent=2))
