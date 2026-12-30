"""Create a fixed text load for the existing two-image A5 template; no model weights required."""
import argparse
import json
from pathlib import Path
import random


def generate(template, corpus, output, samples):
    with template.open() as source:
        row = json.loads(next(source))
    assert len(row["images"]) == 2 and all(Path(f).is_file() for f in row["images"])
    prompt, reply = row["messages"]
    assert prompt["role"] == "user" and reply["role"] == "assistant"
    words = sorted({w for w in corpus.read_text().split() if w.isascii() and w.isalpha() and len(w) >= 3})
    assert len(words) > 1000
    rng = random.Random(1541)
    with output.open("x") as dst:
        for _ in range(samples):
            prompt["content"] = "<image>\n<image>\n" + " ".join(rng.choices(words, k=1100))
            reply["content"] = " ".join(rng.choices(words, k=3300))
            dst.write(json.dumps(row, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("template", "corpus", "output"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--samples", type=int, default=720)
    generate(**vars(parser.parse_args()))
