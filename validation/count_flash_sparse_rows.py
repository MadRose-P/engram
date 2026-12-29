"""Measure V4.1 Flash hash traffic using actual tokenizer and VP ownership on CPU."""
import argparse
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import torch
from transformers import PreTrainedTokenizerFast

from fsdp_turbo.models.deepseek.deepseek_v41.engram.engram import EngramLayout, NgramHashState


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--ptb", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    cfg = json.loads((args.checkpoint / "config.json").read_text())["text_config"]
    params = SimpleNamespace(**cfg, n_layers=cfg["num_hidden_layers"], engram_pad_id=cfg["engram_pad_token_id"])
    layout = EngramLayout.from_args(params)
    tokenizer = PreTrainedTokenizerFast.from_pretrained(args.checkpoint, local_files_only=True)
    hasher = NgramHashState(params, layout, tokenizer)
    train = (args.ptb / "ptb.train.txt").read_bytes()
    tokens = torch.tensor(tokenizer.encode(train.decode(), add_special_tokens=False))
    cases = []
    for length, sequences in [(512, 8), (4096, 8), (4096, 16)]:
        stride = length * sequences
        windows = []
        for start in range(0, min(len(tokens) - stride + 1, stride * 12), stride):
            ids = tokens[start:start + stride].reshape(sequences, length)
            hashed = hasher(ids, start_pos=0)
            tables = []
            for layer, n in enumerate(layout.num_embeddings):
                shard = ((n + 2047) // 2048) * 2048 // 8
                rows = torch.unique(hashed[:, :, layer].flatten())
                assert 0 <= rows.min() and rows.max() < n
                tables.append(torch.bincount(rows // shard, minlength=8).tolist())
            windows.append(tables)
        cases.append(dict(length=length, sequences=sequences, rows=windows))
    report = dict(source_sha256=hashlib.sha256(train).hexdigest(), hash_fingerprint=hasher.hash_fingerprint,
                  layers=layout.layer_ids, embeddings=layout.num_embeddings, heads=layout.n_heads,
                  orders=list(range(2, layout.max_ngram_size + 1)), vp=8, cases=cases)
    args.output.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
