"""A tiny RL learner, small enough for a laptop CPU.

The policy is one logistic regression head per process (yes/no), reading the
tumor's spectrum shares, its log mutation count and its cancer type. Training is
GRPO-style policy gradient: sample a group of answers per tumor, score each one with
the reward, and push up the answers that beat their group's average.

This is a stand-in for an LLM policy. It is here to show what each reward teaches,
not to be a good classifier.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

import numpy as np
import pandas as pd

from mutsig_env.processes import NAMES

Reward = Callable[[set[str], set[str]], float]


@dataclass
class Featurizer:
    cancer_types: list[str]
    mean: np.ndarray = field(default=None)  # type: ignore[assignment]
    std: np.ndarray = field(default=None)  # type: ignore[assignment]

    def raw(self, spectra: pd.DataFrame, cancer_type: pd.Series) -> np.ndarray:
        counts = spectra.values.astype(float)
        total = counts.sum(axis=1, keepdims=True)
        shares = counts / np.maximum(total, 1)
        logn = np.log10(total + 1)
        onehot = np.array([[ct == c for c in self.cancer_types] for ct in cancer_type], float)
        return np.hstack([shares, logn, onehot])

    def fit(self, spectra, cancer_type) -> "Featurizer":
        X = self.raw(spectra, cancer_type)
        self.mean, self.std = X.mean(axis=0), X.std(axis=0) + 1e-6
        return self

    def __call__(self, spectra, cancer_type) -> np.ndarray:
        return (self.raw(spectra, cancer_type) - self.mean) / self.std


def _sigmoid(z):
    return 1 / (1 + np.exp(-np.clip(z, -30, 30)))


@dataclass
class TrainLog:
    mean_reward: list[float]


def train_grpo(
    X: np.ndarray,
    truths: list[set[str]],
    reward: Reward,
    steps: int = 400,
    batch: int = 64,
    group: int = 8,
    lr: float = 0.05,
    seed: int = 0,
) -> tuple[np.ndarray, np.ndarray, TrainLog]:
    rng = np.random.default_rng(seed)
    n, f = X.shape
    k = len(NAMES)
    W, b = np.zeros((f, k)), np.zeros(k)
    # Adam state
    mW, vW, mb, vb = np.zeros_like(W), np.zeros_like(W), np.zeros_like(b), np.zeros_like(b)
    b1, b2, eps = 0.9, 0.999, 1e-8
    log = TrainLog([])
    for t in range(1, steps + 1):
        idx = rng.choice(n, size=batch, replace=False)
        P = _sigmoid(X[idx] @ W + b)  # batch x k
        A = rng.random((batch, group, k)) < P[:, None, :]  # sampled answers
        R = np.array(
            [[reward({NAMES[j] for j in np.flatnonzero(A[i, g])}, truths[idx[i]])
              for g in range(group)] for i in range(batch)]
        )
        log.mean_reward.append(float(R.mean()))
        adv = (R - R.mean(axis=1, keepdims=True)) / (R.std(axis=1, keepdims=True) + 1e-6)
        # d log pi / d logits = a - p, summed over the group with advantage weights
        G = ((A - P[:, None, :]) * adv[:, :, None]).mean(axis=1)  # batch x k
        gW, gb = -(X[idx].T @ G) / batch, -G.mean(axis=0)  # minimize -objective
        for param, g, m, v in ((W, gW, mW, vW), (b, gb, mb, vb)):
            m *= b1
            m += (1 - b1) * g
            v *= b2
            v += (1 - b2) * g * g
            param -= lr * (m / (1 - b1**t)) / (np.sqrt(v / (1 - b2**t)) + eps)
    return W, b, log


def predict(X: np.ndarray, W: np.ndarray, b: np.ndarray) -> list[set[str]]:
    P = _sigmoid(X @ W + b)
    return [{NAMES[j] for j in np.flatnonzero(row > 0.5)} for row in P]
