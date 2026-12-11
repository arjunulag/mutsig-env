"""Score the saved model replies, next to the scripted policies on the same tumors.

Writes results/model_eval.json.
"""

import json
from pathlib import Path

import numpy as np

from mutsig_env import baselines, data
from mutsig_env.processes import NAMES
from mutsig_env.rewards import balanced, naive_f1, parse_answer

ROOT = Path(__file__).resolve().parent.parent
RUNS = ROOT / "results" / "model_runs"


def mean_scores(preds, truths, prev):
    return {
        "naive_f1": float(np.mean([naive_f1(p, t) for p, t in zip(preds, truths)])),
        "balanced": float(np.mean([balanced(p, t, prev) for p, t in zip(preds, truths)])),
    }


def main():
    ds = data.load(download=False)
    train, test = ds.subset("train"), ds.subset("test")
    prev = {k: float(train.labels[k].mean()) for k in NAMES}
    prior = baselines.fit_type_prior(train.labels, train.cancer_type, naive_f1)
    out = {}
    for path in sorted(RUNS.glob("*.jsonl")):
        rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]
        ids = [r["tumor"] for r in rows]
        sub = test.spectra.loc[ids]
        truths = baselines.truth_sets(test.labels.loc[ids])
        preds = [parse_answer(r["reply"]) for r in rows]
        answered = [p for p in preds if p is not None]
        model = mean_scores(preds, truths, prev)
        model.update(
            {
                "tumors": len(rows),
                "answered": len(answered),
                # Wall-clock per call. A few calls span times the laptop was paused or
                # asleep, so report the median and count calls over 5 minutes separately.
                "median_seconds": float(np.median([r["seconds"] for r in rows])),
                "calls_over_5_min": int(sum(r["seconds"] > 300 for r in rows)),
                "total_minutes_excluding_those": float(
                    sum(r["seconds"] for r in rows if r["seconds"] <= 300) / 60
                ),
                "max_tokens": rows[0]["max_tokens"],
                "mean_answer_size": float(np.mean([len(p) for p in answered])) if answered else None,
                "call_rate": {k: float(np.mean([k in p for p in answered])) if answered else None for k in NAMES},
                "true_rate": {k: float(np.mean([k in t for t in truths])) for k in NAMES},
            }
        )
        same = {
            "always CLOCK": mean_scores([{"CLOCK"}] * len(ids), truths, prev),
            "cancer-type prior": mean_scores(
                [set(prior.get(ct, prior["__fallback__"])) for ct in test.cancer_type.loc[ids]],
                truths, prev,
            ),
            "NNLS refit, plain": mean_scores(
                baselines.nnls_answers(sub, ds.signatures), truths, prev
            ),
        }
        out[rows[0]["model"]] = {"model": model, "same_tumors": same}
        print(rows[0]["model"], json.dumps(model, indent=None)[:400])
        for k, v in same.items():
            print("   ", k, v)
    (ROOT / "results" / "model_eval.json").write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
