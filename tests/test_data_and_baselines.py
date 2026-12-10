import numpy as np
import pandas as pd

from mutsig_env import baselines
from mutsig_env.data import CHANNELS, icams_to_cosmic, split_of
from mutsig_env.processes import NAMES, PROCESSES
from mutsig_env.prompt import build_prompt


def test_channels():
    assert len(CHANNELS) == 96 == len(set(CHANNELS))
    assert CHANNELS[0] == "A[C>A]A" and CHANNELS[-1] == "T[T>G]T"
    assert icams_to_cosmic("TCAT") == "T[C>T]A"


def test_processes_do_not_share_signatures():
    sigs = [s for name in NAMES for s in PROCESSES[name][0]]
    assert len(sigs) == len(set(sigs))


def test_split_is_stable_and_roughly_70_30():
    ids = [f"X::{i}" for i in range(5000)]
    a = [split_of(i) for i in ids]
    assert a == [split_of(i) for i in ids]
    assert 0.27 < a.count("test") / len(a) < 0.33


def test_real_data_shape(dataset):
    assert dataset.spectra.shape == (2780, 96)
    assert list(dataset.spectra.columns) == CHANNELS
    # published exposures account for every mutation in the spectrum
    np.testing.assert_allclose(dataset.exposures.sum(axis=1), dataset.spectra.sum(axis=1), rtol=1e-6)
    np.testing.assert_allclose(dataset.signatures.sum(axis=0), 1.0, atol=1e-3)


def test_nnls_recovers_a_pure_signature(dataset):
    sig = dataset.signatures
    fake = pd.DataFrame([sig["SBS7a"].values * 5000], columns=CHANNELS, index=["fake"])
    shares = baselines.nnls_shares(fake, sig)
    assert shares.loc["fake", "UV"] > 0.95


def test_best_constant_on_toy_labels():
    labels = pd.DataFrame({k: [k == "CLOCK"] * 10 for k in NAMES})
    ans, score = baselines.best_constant(labels)
    assert ans == {"CLOCK"} and score == 1.0


def test_prompt_contains_every_count(dataset):
    tumor = dataset.spectra.index[0]
    counts = dataset.spectra.loc[tumor]
    text = build_prompt(counts, "Biliary-AdenoCA")
    assert "Cancer type: Biliary-AdenoCA" in text
    assert text.count(",") >= 96
    for name in NAMES:
        assert f"- {name} (" in text
