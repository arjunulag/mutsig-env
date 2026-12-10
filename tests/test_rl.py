import numpy as np

from mutsig_env.processes import NAMES
from mutsig_env.rewards import naive_f1
from mutsig_env.rl import predict, train_grpo


def test_grpo_learns_a_feature_driven_label():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(400, 3))
    truths = [{"CLOCK"} | ({"UV"} if x[0] > 0 else set()) for x in X]
    W, b, log = train_grpo(X, truths, naive_f1, steps=300, batch=32, group=8, lr=0.1)
    preds = predict(X, W, b)
    acc = np.mean([("UV" in p) == ("UV" in t) for p, t in zip(preds, truths)])
    assert acc > 0.9
    assert np.mean(log.mean_reward[-20:]) > np.mean(log.mean_reward[:20])
    assert all("CLOCK" in p for p in preds)
    assert len(NAMES) == W.shape[1]
