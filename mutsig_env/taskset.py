"""mutsig-env: name the mutational processes in a real tumor genome (single turn).

Each task is one PCAWG whole genome: its 96-channel single-base mutation spectrum
and cancer type. The model lists which of eight processes (clock-like, APOBEC, HR
deficiency, tobacco, UV, mismatch repair, reactive oxygen, SBS17) explain at
least 10% of the mutations. Ground truth is the published PCAWG signature assignment.

The reward is pure Python on the final reply (no sandbox needed). The default is the
chance-corrected `balanced` reward; `naive_f1` is recorded as a metric. Pick which
one is the reward with `--env.taskset.reward naive_f1`.
"""

from __future__ import annotations

from typing import Literal

import verifiers.v1 as vf

from mutsig_env import data as mdata
from mutsig_env.processes import NAMES
from mutsig_env.prompt import SYSTEM, build_prompt
from mutsig_env.rewards import balanced, naive_f1, parse_answer


class MutSigData(vf.TaskData):
    truth: list[str]
    """Processes with >= 10% of the tumor's SBS mutations in the published assignment."""
    prevalence: dict[str, float]
    """Share of train-split tumors where each process is active (for `balanced`)."""
    reward_mode: str = "balanced"


class MutSigTask(vf.Task[MutSigData]):
    @vf.stop
    async def single_turn(self, trace: vf.Trace) -> bool:
        return trace.num_turns >= 1

    def _pred(self, trace: vf.Trace) -> set[str] | None:
        return parse_answer(trace.last_reply)

    @vf.reward(weight=1.0)
    async def score(self, trace: vf.Trace) -> float:
        pred = self._pred(trace)
        if self.data.reward_mode == "naive_f1":
            return naive_f1(pred, self.data.truth)
        return balanced(pred, self.data.truth, self.data.prevalence)

    @vf.metric
    async def naive_f1(self, trace: vf.Trace) -> float:
        return naive_f1(self._pred(trace), self.data.truth)

    @vf.metric
    async def balanced(self, trace: vf.Trace) -> float:
        return balanced(self._pred(trace), self.data.truth, self.data.prevalence)

    @vf.metric
    async def answered(self, trace: vf.Trace) -> float:
        return float(self._pred(trace) is not None)


class MutSigConfig(vf.TasksetConfig):
    split: Literal["train", "test"] = "test"
    reward: Literal["balanced", "naive_f1"] = "balanced"


def prevalence_from(ds: mdata.Dataset) -> dict[str, float]:
    labels = ds.subset("train").labels
    return {k: float(labels[k].mean()) for k in NAMES}


class MutSigTaskset(vf.Taskset[MutSigTask, MutSigConfig]):
    def load(self) -> list[MutSigTask]:
        ds = mdata.load()
        prevalence = prevalence_from(ds)
        part = ds.subset(self.config.split)
        labels = part.labels
        tasks = []
        for tumor in part.spectra.index:
            tasks.append(
                MutSigTask(
                    MutSigData(
                        id=tumor,
                        prompt=build_prompt(part.spectra.loc[tumor], part.cancer_type[tumor]),
                        system_prompt=SYSTEM,
                        truth=[k for k in NAMES if labels.loc[tumor, k]],
                        prevalence=prevalence,
                        reward_mode=self.config.reward,
                    ),
                    self.config.task,
                )
            )
        return tasks
