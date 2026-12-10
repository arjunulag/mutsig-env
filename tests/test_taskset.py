import asyncio
from types import SimpleNamespace

from mutsig_env.processes import NAMES


def _task(truth, mode="balanced"):
    from mutsig_env.taskset import MutSigData, MutSigTask

    prev = {k: 0.5 for k in NAMES}
    return MutSigTask(MutSigData(id="t", prompt="p", truth=truth, prevalence=prev, reward_mode=mode))


def _trace(reply):
    return SimpleNamespace(last_reply=reply, num_turns=1)


def test_task_rewards_use_the_same_functions():
    t = _task(["CLOCK", "APOBEC"], mode="naive_f1")
    tr = _trace("<answer>CLOCK</answer>")
    assert abs(asyncio.run(t.score(tr)) - 2 / 3) < 1e-9
    assert abs(asyncio.run(t.naive_f1(tr)) - 2 / 3) < 1e-9
    assert asyncio.run(t.answered(tr)) == 1.0


def test_task_balanced_mode_and_missing_answer():
    t = _task(["CLOCK"])
    assert asyncio.run(t.score(_trace("CLOCK"))) == -1.0
    perfect = asyncio.run(t.score(_trace("<answer>CLOCK</answer>")))
    assert abs(perfect - 1.0) < 1e-9


def test_package_exports_the_taskset():
    import mutsig_env

    assert mutsig_env.MutSigTaskset.__name__ == "MutSigTaskset"


def test_taskset_loads_the_test_split(dataset):
    from mutsig_env.taskset import MutSigConfig, MutSigTaskset

    tasks = MutSigTaskset(MutSigConfig()).load()
    assert len(tasks) == len(dataset.subset("test").spectra)
    first = tasks[0].data
    assert first.prompt.startswith("Cancer type: ")
    assert set(first.truth) <= set(NAMES)
    assert abs(first.prevalence["CLOCK"] - 0.97) < 0.02
