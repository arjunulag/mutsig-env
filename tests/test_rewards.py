import itertools

import numpy as np
import pytest

from mutsig_env.processes import NAMES
from mutsig_env.rewards import balanced, informedness_terms, naive_f1, parse_answer


def test_parse_answer_basic():
    assert parse_answer("<answer>CLOCK, APOBEC</answer>") == {"CLOCK", "APOBEC"}


def test_parse_answer_uses_last_block_and_is_case_insensitive():
    text = "<answer>UV</answer> hmm, actually <ANSWER> clock ; hrd </ANSWER>"
    assert parse_answer(text) == {"CLOCK", "HRD"}


def test_parse_answer_none_and_unknown():
    assert parse_answer("<answer>NONE</answer>") == set()
    assert parse_answer("<answer>SBS99, banana</answer>") == set()
    assert parse_answer("CLOCK, APOBEC") is None
    assert parse_answer("") is None
    assert parse_answer(None) is None


def test_parse_answer_aliases():
    assert parse_answer("<answer>SBS3, SBS17b</answer>") == {"HRD", "SBS17"}


def test_naive_f1():
    assert naive_f1({"CLOCK"}, {"CLOCK"}) == 1.0
    assert naive_f1({"CLOCK"}, {"CLOCK", "APOBEC"}) == pytest.approx(2 / 3)
    assert naive_f1(set(), set()) == 1.0
    assert naive_f1(set(), {"CLOCK"}) == 0.0
    assert naive_f1(None, {"CLOCK"}) == 0.0


def _random_truths(n=500, seed=0):
    rng = np.random.default_rng(seed)
    probs = rng.uniform(0.05, 0.9, size=len(NAMES))
    truths = [{k for k, p in zip(NAMES, probs) if rng.random() < p} for _ in range(n)]
    prevalence = {k: np.mean([k in t for t in truths]) for k in NAMES}
    return truths, prevalence


def test_balanced_constant_answers_average_exactly_zero():
    truths, prev = _random_truths()
    for r in (0, 1, 3, len(NAMES)):
        for ans in itertools.islice(itertools.combinations(NAMES, r), 5):
            mean = np.mean([balanced(set(ans), t, prev) for t in truths])
            assert mean == pytest.approx(0.0, abs=1e-9)


def test_balanced_perfect_answer_averages_one():
    truths, prev = _random_truths()
    assert np.mean([balanced(t, t, prev) for t in truths]) == pytest.approx(1.0)


def test_balanced_no_answer_block_is_minus_one():
    _, prev = _random_truths()
    assert balanced(None, {"CLOCK"}, prev) == -1.0


def test_informedness_terms_values():
    prev = {k: 0.5 for k in NAMES}
    terms = informedness_terms({"CLOCK"}, {"CLOCK"}, prev)
    assert terms["CLOCK"] == pytest.approx(1.0)  # hit: 1/0.5 - 1
    assert terms["UV"] == pytest.approx(1.0)  # correct rejection: 1/0.5 - 1
    terms = informedness_terms({"UV"}, {"CLOCK"}, prev)
    assert terms["CLOCK"] == pytest.approx(-1.0) and terms["UV"] == pytest.approx(-1.0)
