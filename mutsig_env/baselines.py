"""Scripted policies that need no language model.

- constant:   the same answer for every tumor (the best one is found on the train split)
- type_prior: the best fixed answer per cancer type (reads only the cancer type)
- nnls:       actually reads the spectrum: non-negative least squares refit onto the
              65 COSMIC signatures, then the same 10% rule per process. Optionally
              drops signatures under a cutoff and refits (a simple cleanup step).
"""

from __future__ import annotations

from itertools import combinations

import numpy as np
import pandas as pd
from scipy.optimize import nnls as _nnls

from mutsig_env.processes import NAMES, PROCESSES, THRESHOLD
from mutsig_env.rewards import naive_f1


def all_answers(max_size: int = len(NAMES)) -> list[frozenset[str]]:
    out = []
    for r in range(0, max_size + 1):
        out += [frozenset(c) for c in combinations(NAMES, r)]
    return out


def truth_sets(labels: pd.DataFrame) -> list[set[str]]:
    return [set(labels.columns[row]) for row in labels.values]


def best_constant(labels: pd.DataFrame, score=naive_f1) -> tuple[frozenset[str], float]:
    """The single answer that scores best on average over these tumors (all 512 tried)."""
    truths = truth_sets(labels)
    best, best_score = frozenset(), -np.inf
    for ans in all_answers():
        s = float(np.mean([score(set(ans), t) for t in truths]))
        if s > best_score:
            best, best_score = ans, s
    return best, best_score


def fit_type_prior(labels: pd.DataFrame, cancer_type: pd.Series, score=naive_f1) -> dict:
    """Best constant answer per cancer type, fitted on these tumors."""
    prior = {}
    for ct, idx in cancer_type.groupby(cancer_type).groups.items():
        prior[ct] = best_constant(labels.loc[idx], score)[0]
    prior["__fallback__"] = best_constant(labels, score)[0]
    return prior


def _fit_one(S: np.ndarray, counts: np.ndarray, prune: float) -> np.ndarray:
    act, _ = _nnls(S, counts)
    if prune <= 0 or act.sum() == 0:
        return act
    # Drop signatures under `prune` of the total, then refit with the rest.
    keep = act / act.sum() >= prune
    out = np.zeros_like(act)
    out[keep], _ = _nnls(S[:, keep], counts)
    return out


def nnls_shares(
    spectra: pd.DataFrame, signatures: pd.DataFrame, prune: float = 0.0
) -> pd.DataFrame:
    """Plain NNLS (prune=0), or NNLS, drop small signatures, refit (prune>0)."""
    S = signatures.values
    rows = [_fit_one(S, counts.astype(float), prune) for counts in spectra.values]
    act = pd.DataFrame(rows, index=spectra.index, columns=signatures.columns)
    total = act.sum(axis=1).replace(0, np.nan)
    out = {}
    for name in NAMES:
        sigs = [s for s in PROCESSES[name][0] if s in act.columns]
        out[name] = act[sigs].sum(axis=1) / total
    return pd.DataFrame(out).fillna(0.0)


def nnls_answers(
    spectra: pd.DataFrame, signatures: pd.DataFrame, prune: float = 0.0
) -> list[set[str]]:
    shares = nnls_shares(spectra, signatures, prune=prune)
    return truth_sets(shares >= THRESHOLD)
