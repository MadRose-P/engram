"""Replay the mock image/text sample on CPU and compare its VP8 row counts with training."""
import argparse
import json
from pathlib import Path

from transformers import PreTrainedTokenizerFast

import fsdp_turbo
from fsdp_turbo.models.deepseek.deepseek_v41 import (
    DeepSeekV41Processor,
    build_deepseek_v41_model_args,
    prepare_deepseek_v41_tokenizer,
)
from fsdp_turbo.models.deepseek.deepseek_v41.engram.engram import EngramLayout, NgramHashState
from fsdp_turbo.training.dataloader import _render_multimodal_record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("reports", type=Path, nargs="+")
    args = parser.parse_args()
    root = Path(fsdp_turbo.__file__).resolve().parents[1]
    model = build_deepseek_v41_model_args(
        config_path=str(root / "examples/deepseek_v41/model_config/config_8p_A5.json"),
        model_name_or_path=args.checkpoint,
    )
    tokenizer = PreTrainedTokenizerFast.from_pretrained(args.checkpoint)
    prepare_deepseek_v41_tokenizer(tokenizer, model)
    processor = DeepSeekV41Processor(tokenizer, model)
    with args.dataset.open() as source:
        sample = json.loads(next(source))
        assert all(json.loads(line) == sample for line in source), "Expected repeated mock records"
    inputs = _render_multimodal_record(sample["messages"], sample["images"], processor, "images")
    batch = processor(**inputs, max_length=4096)
    ids = batch["input_ids"]
    mask = (batch["token_types"] < 0) & batch["attention_mask"].bool()
    hasher = NgramHashState(model, EngramLayout.from_args(model), tokenizer)
    hashed = hasher(ids, 0, mask)
    print("Positions:", ids.numel(), "valid text:", int(mask.sum()))
    print("Unique rows without mask:", hasher(ids, 0).unique().numel())
    print("Unique rows at text positions only:", hashed[mask].unique().numel())
    unique = hashed.unique()
    print("Unique rows for all positions after masking:", unique.numel())
    for path in args.reports:
        run = json.loads(path.read_text())
        ranks = run["ranks"]
        assert len(ranks) == 8 and len({rank["local_rows"] for rank in ranks}) == 1
        counts = (unique // ranks[0]["local_rows"]).bincount(minlength=8).tolist()
        assert len(counts) == len(ranks)
        assert all(rank["rows"] == [[count]] * run["steps"] for rank, count in zip(ranks, counts))
        print(path.name, "matched each step:", counts)


if __name__ == "__main__":
    main()
