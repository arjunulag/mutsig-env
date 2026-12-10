"""Parse an answer and score it. Two rewards:

naive_f1     set F1 between the processes named and the processes that are active.
             The obvious choice, and the one most environments would start with.

balanced     chance-corrected per process (informedness, also called Youden's J),
             averaged over processes. For each process k with prevalence p_k:

                 j_k = yhat*y / p_k + (1-yhat)*(1-y) / (1-p_k) - 1

             Its average over tumors is TPR + TNR - 1. Any answer that ignores the
             tumor (say "CLOCK" every time) averages exactly 0 on the data p_k was
             measured on. A perfect answer averages 1.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping

from mutsig_env.processes import NAMES

_ANSWER = re.compile(r"<answer>(.*?)</answer>", re.DOTALL | re.IGNORECASE)
_ALIASES = {"SBS17A": "SBS17", "SBS17B": "SBS17", "SBS3": "HRD", "SBS4": "TOBACCO", "SBS18": "ROS"}


def parse_answer(text: str | None) -> set[str] | None:
    """Return the set of process names in the last <answer>...</answer> block.

    None means no answer block at all (scored as 0 by both rewards). Unknown names are
    dropped. "NONE" or an empty block means "no process".
    """
    if not text:
        return None
    blocks = _ANSWER.findall(text)
    if not blocks:
        return None
    found: set[str] = set()
    for token in re.split(r"[,\s;/|]+", blocks[-1].upper()):
        token = token.strip(" .`'\"*[]()")
        token = _ALIASES.get(token, token)
        if token in NAMES:
            found.add(token)
    return found


def naive_f1(pred: set[str] | None, truth: Iterable[str]) -> float:
    if pred is None:
        return 0.0
    truth = set(truth)
    if not pred and not truth:
        return 1.0
    tp = len(pred & truth)
    if tp == 0:
        return 0.0
    precision, recall = tp / len(pred), tp / len(truth)
    return 2 * precision * recall / (precision + recall)


def informedness_terms(
    pred: set[str] | None, truth: Iterable[str], prevalence: Mapping[str, float]
) -> dict[str, float]:
    truth = set(truth)
    pred = pred or set()
    out = {}
    for k in NAMES:
        p = prevalence[k]
        y, yhat = k in truth, k in pred
        out[k] = (yhat and y) / p + ((not yhat) and (not y)) / (1 - p) - 1
    return out


def balanced(pred: set[str] | None, truth: Iterable[str], prevalence: Mapping[str, float]) -> float:
    if pred is None:
        return -1.0  # worse than any real answer; a real answer averages >= -1 too
    terms = informedness_terms(pred, truth, prevalence)
    return sum(terms.values()) / len(terms)
