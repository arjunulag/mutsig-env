"""Score scripted policies and a tiny RL learner under both rewards. No model needed.

Writes results/audit.json. Everything is fitted on the train split (70% of tumors)
and scored on the held-out test split (30%).
"""

import json
import time
from pathlib import Path

import numpy as np

from mutsig_env import baselines, data
from mutsig_env.processes import NAMES
from mutsig_env.rewards import balanced, naive_f1
from mutsig_env.rl import Featurizer, predict, train_grpo

OUT = Path(__file__).resolve().parent.parent / "results"
SEEDS = [0, 1, 2, 3, 4]


def per_process(preds, truths):
    out = {}
    for k in NAMES:
        y = np.array([k in t for t in truths])
        yhat = np.array([k in p for p in preds])
        out[k] = {
            "positives": int(y.sum()),
            "recall": float(yhat[y].mean()) if y.any() else None,
            "specificity": float((~yhat[~y]).mean()) if (~y).any() else None,
        }
    return out


def score(preds, truths, prev):
    nf = [naive_f1(p, t) for p, t in zip(preds, truths)]
    bal = [balanced(p, t, prev) for p, t in zip(preds, truths)]
    return {
        "naive_f1": float(np.mean(nf)),
        "balanced": float(np.mean(bal)),
        "per_process": per_process(preds, truths),
    }


def main():
    t0 = time.time()
    ds = data.load()
    train, test = ds.subset("train"), ds.subset("test")
    tr_truth = baselines.truth_sets(train.labels)
    te_truth = baselines.truth_sets(test.labels)
    prev = {k: float(train.labels[k].mean()) for k in NAMES}

    policies = {}
    const_f1, const_f1_train = baselines.best_constant(train.labels, naive_f1)
    policies["best constant answer (naive F1)"] = [set(const_f1)] * len(te_truth)
    policies["always CLOCK"] = [{"CLOCK"}] * len(te_truth)
    policies["everything"] = [set(NAMES)] * len(te_truth)
    policies["nothing"] = [set()] * len(te_truth)
    prior = baselines.fit_type_prior(train.labels, train.cancer_type, naive_f1)
    policies["cancer-type prior"] = [
        set(prior.get(ct, prior["__fallback__"])) for ct in test.cancer_type
    ]
    t_nnls = time.time()
    policies["NNLS refit, plain"] = baselines.nnls_answers(test.spectra, ds.signatures)
    policies["NNLS refit, pruned at 5%"] = baselines.nnls_answers(
        test.spectra, ds.signatures, prune=0.05
    )
    nnls_seconds = time.time() - t_nnls

    results = {name: score(p, te_truth, prev) for name, p in policies.items()}

    # Tiny RL learner trained on each reward, 5 seeds
    feat = Featurizer(sorted(train.cancer_type.unique())).fit(train.spectra, train.cancer_type)
    Xtr, Xte = feat(train.spectra, train.cancer_type), feat(test.spectra, test.cancer_type)
    rewards = {
        "naive_f1": naive_f1,
        "balanced": lambda p, t: balanced(p, t, prev),
    }
    rl = {}
    t_rl = time.time()
    for rname, rfn in rewards.items():
        runs = []
        for seed in SEEDS:
            W, b, log = train_grpo(Xtr, tr_truth, rfn, seed=seed)
            preds = predict(Xte, W, b)
            s = score(preds, te_truth, prev)
            s["mean_answer_size"] = float(np.mean([len(p) for p in preds]))
            s["train_reward_first20"] = float(np.mean(log.mean_reward[:20]))
            s["train_reward_last20"] = float(np.mean(log.mean_reward[-20:]))
            runs.append(s)
        rl[f"RL learner trained on {rname}"] = runs
    rl_seconds = time.time() - t_rl

    out = {
        "data": {
            "tumors": int(len(ds.spectra)),
            "cancer_types": int(ds.cancer_type.nunique()),
            "train": int(len(train.spectra)),
            "test": int(len(test.spectra)),
            "prevalence_train": prev,
            "active_per_tumor_test": {
                str(k): int(v) for k, v in test.labels.sum(axis=1).value_counts().sort_index().items()
            },
            "test_positives": {k: int(test.labels[k].sum()) for k in NAMES},
        },
        "best_constant_answer": sorted(const_f1),
        "best_constant_train_naive_f1": const_f1_train,
        "policies": results,
        "rl": rl,
        "rl_settings": {"steps": 400, "batch": 64, "group": 8, "lr": 0.05, "seeds": SEEDS},
        "timing_seconds": {
            "nnls_test_split": round(nnls_seconds, 1),
            "rl_all_runs": round(rl_seconds, 1),
            "total": round(time.time() - t0, 1),
        },
    }
    OUT.mkdir(exist_ok=True)
    (OUT / "audit.json").write_text(json.dumps(out, indent=2))
    for name, s in results.items():
        print(f"{name:40s} naive_f1={s['naive_f1']:.3f} balanced={s['balanced']:+.3f}")
    for name, runs in rl.items():
        nf = [r["naive_f1"] for r in runs]
        bl = [r["balanced"] for r in runs]
        hrd = [r["per_process"]["HRD"]["recall"] or 0.0 for r in runs]
        print(f"{name:40s} naive_f1={np.mean(nf):.3f}±{np.std(nf):.3f} "
              f"balanced={np.mean(bl):+.3f}±{np.std(bl):.3f} HRD recall={np.mean(hrd):.2f}")
    print(json.dumps(out["timing_seconds"]))


if __name__ == "__main__":
    main()
