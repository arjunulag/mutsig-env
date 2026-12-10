"""Turn one tumor into a prompt."""

from __future__ import annotations

import pandas as pd

from mutsig_env.data import SUBSTITUTIONS
from mutsig_env.processes import PROCESSES, THRESHOLD

SYSTEM = (
    "You are a cancer genomics assistant. You read a tumor's single-base mutation "
    "spectrum and say which mutational processes are active. Answer with the process "
    "names, comma separated, inside <answer></answer>, for example "
    "<answer>CLOCK, APOBEC</answer>. Use <answer>NONE</answer> if none apply."
)


def process_menu() -> str:
    lines = []
    for name, (sigs, what, looks) in PROCESSES.items():
        lines.append(f"- {name} ({', '.join(sigs)}): {what}. Looks like: {looks}.")
    return "\n".join(lines)


def format_spectrum(counts: pd.Series) -> str:
    """96 counts as six lines, one per substitution class, contexts as 5'-ref-3'."""
    total = counts.sum()
    lines = []
    for sub in SUBSTITUTIONS:
        block = counts[[c for c in counts.index if f"[{sub}]" in c]]
        share = block.sum() / total if total else 0.0
        ref = sub[0]
        cells = ", ".join(f"{c[0]}{ref}{c[-1]} {int(v)}" for c, v in block.items())
        lines.append(f"{sub} ({share:.0%}): {cells}")
    return "\n".join(lines)


def build_prompt(counts: pd.Series, cancer_type: str) -> str:
    return (
        f"Cancer type: {cancer_type}\n"
        f"Total single-base substitutions: {int(counts.sum()):,}\n\n"
        "Counts by substitution class and trinucleotide context "
        "(e.g. 'TCA 52' under C>T means 52 TCA>TTA mutations):\n"
        f"{format_spectrum(counts)}\n\n"
        "Processes to choose from:\n"
        f"{process_menu()}\n\n"
        f"List every process that explains at least {THRESHOLD:.0%} of this tumor's "
        "mutations. Give only the answer block."
    )
