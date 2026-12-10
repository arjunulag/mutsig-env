"""Run a local model (through Ollama, on CPU) on a random sample of test tumors.

Each reply is saved to results/model_runs/<model>.jsonl as soon as it arrives, so the
run can be stopped and resumed. Then score it with scripts/summarize_models.py.

    python scripts/eval_ollama.py qwen3:1.7b 120
    python scripts/eval_ollama.py qwen3:4b 30 --max-tokens 400
"""

import argparse
import json
import time
import urllib.request
from pathlib import Path

import numpy as np

from mutsig_env import data
from mutsig_env.prompt import SYSTEM, build_prompt

OUT = Path(__file__).resolve().parent.parent / "results" / "model_runs"
OLLAMA = "http://localhost:11434/api/chat"


def sample_ids(test: data.Dataset, n: int, seed: int = 0) -> list[str]:
    ids = sorted(test.spectra.index)
    order = np.random.default_rng(seed).permutation(len(ids))
    return [ids[i] for i in order[:n]]


def ask(model: str, prompt: str, max_tokens: int) -> dict:
    body = {
        "model": model,
        "stream": False,
        "think": False,
        "options": {"temperature": 0, "num_ctx": 4096, "num_predict": max_tokens},
        "messages": [
            {"role": "system", "content": SYSTEM},
            {"role": "user", "content": prompt},
        ],
    }
    req = urllib.request.Request(
        OLLAMA, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"}
    )
    with urllib.request.urlopen(req, timeout=1800) as r:
        return json.load(r)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("n", type=int)
    ap.add_argument("--max-tokens", type=int, default=200)
    args = ap.parse_args()

    test = data.load(download=False).subset("test")
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / f"{args.model.replace(':', '_')}.jsonl"
    done = set()
    if path.exists():
        done = {json.loads(line)["tumor"] for line in path.read_text().splitlines() if line}
    for i, tumor in enumerate(sample_ids(test, args.n)):
        if tumor in done:
            continue
        prompt = build_prompt(test.spectra.loc[tumor], test.cancer_type[tumor])
        t0 = time.time()
        r = ask(args.model, prompt, args.max_tokens)
        row = {
            "tumor": tumor,
            "model": args.model,
            "reply": r["message"]["content"],
            "seconds": round(time.time() - t0, 1),
            "prompt_tokens": r.get("prompt_eval_count"),
            "output_tokens": r.get("eval_count"),
            "max_tokens": args.max_tokens,
        }
        with path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(row) + "\n")
        print(f"{i + 1}/{args.n} {tumor} {row['seconds']}s {row['reply'][:60]!r}", flush=True)


if __name__ == "__main__":
    main()
