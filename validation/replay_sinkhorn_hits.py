"""CPU replay of PTB row IDs with FSDPTurbo's hash implementation. No optimizer."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from tokenizers import Tokenizer, models
from transformers import PreTrainedTokenizerFast

from fsdp_turbo.models.deepseek.deepseek_v41.engram.engram import (
    EngramLayout, NgramHashState, build_compressed_token_map,
)
from fsdp_turbo.models.deepseek.deepseek_v41.engram.host_offload_engram import TorchHostOffloadEngram

HERE = Path(__file__).parent


def replay(ids, tokenizer, compressed, buckets, rows, orders, heads, layers):
    cfg = SimpleNamespace(engram_layer_ids=layers, n_layers=max(layers)+1, engram_n_heads=heads,
                          engram_max_ngram_size=orders, engram_head_dim=256, engram_vocab_size=buckets,
                          engram_num_embeddings=rows, engram_slots_per_hash=1, engram_pad_id=2,
                          engram_compressed_vocab_size=compressed, max_batch_size=128, max_seq_len=129)
    layout = EngramLayout.from_args(cfg)
    state = NgramHashState(cfg, layout, tokenizer)
    hashes = torch.cat([state(block, 0) for block in ids.split(cfg.max_batch_size)])
    for j, layer in enumerate(layers):
        yield layer, hashes[:, :, j].reshape(256, -1).numpy()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--ptb", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    path = args.ptb / "ptb.train.txt"
    source = json.loads((HERE/"sinkhorn_ptb_results.json").read_text())
    if hashlib.sha256(path.read_bytes()).hexdigest() != source["data_sha256"]["train"]:
        raise ValueError("PTB training split differs from the original run")
    words = [w for line in path.read_text().splitlines() for w in (*line.split(), "<eos>")]
    vocab = {w: i for i, w in enumerate(sorted(set(words)))}
    tokenizer = PreTrainedTokenizerFast(tokenizer_object=Tokenizer(models.WordLevel(vocab, unk_token="<unk>")))
    _, compressed = build_compressed_token_map(tokenizer)
    ids = torch.tensor([vocab[w] for w in words]).unfold(0, 129, 128)[:256*16]
    with (HERE/"sinkhorn_ptb_active_rows.csv").open() as f:
        measured = {(int(r["layer"]), int(r["step"]), int(r["rank"])): int(r["touched"])
                    for r in csv.DictReader(f)}
    out = []
    for name, buckets, rows, orders, heads, layers in (
        ("ptb", 2_999_744, (12_000_000,)*2, 3, 2, (1, 4)),
        ("larger_buckets", 15_999_744, (64_000_000,)*2, 3, 2, (1, 4)),
        ("flash_layout", 16_000_000, (384_006_168, 384_016_682), 4, 8, (1, 14)),
    ):
        for layer, hashes in replay(ids, tokenizer, compressed, buckets, rows, orders, heads, layers):
            logical = rows[layers.index(layer)]
            denominator = 12_001_280 if name == "ptb" else logical
            if name == "ptb":
                for step, indices in enumerate(hashes, 1):
                    counts = np.bincount(np.unique(indices) // (denominator//4), minlength=4)
                    for rank, count in enumerate(counts):
                        if count != measured[layer, step, rank]:
                            raise ValueError((layer, step, rank, count, measured[layer, step, rank]))
            for group in (1, 4, 16, 64, 256):
                counts = [len(np.unique(chunk)) for chunk in hashes.reshape(256//group, -1)]
                out.append(dict(layout=name, layer=layer, rows=denominator, predictions=2048*group,
                                input_positions=2064*group, windows=len(counts), mean_hits=np.mean(counts),
                                min_hits=min(counts), max_hits=max(counts), mean_pct=np.mean(counts)*100/denominator))
    try:
        TorchHostOffloadEngram(2_880_000_000, 256, layer_id=1, num_max_tokens_per_rank=1)
    except ValueError as exc:
        print("2.88B rows:", exc)
    with args.output.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=out[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(out)


if __name__ == "__main__":
    main()
