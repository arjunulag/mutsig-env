# mutsig-env

An RL environment where a model reads a real tumor's mutations and names the processes that caused them, plus a check of whether its reward can be gamed.

## Why I built this

My research is on mutational signatures: patterns in a tumor's mutations that point back to what caused them, like smoking, UV light, or a broken DNA repair gene (HRD, which I worked on for my HRD detection paper). I wanted to see if this could be a task for training language models with reinforcement learning, where the reward is checked by code instead of a person.

The first thing I tried was the obvious reward: give credit for overlap with the right answer. Then I noticed that answering "CLOCK" for every tumor, without reading the data at all, scored better than a real signature fit. So the project turned into building a reward that can't be gamed that way, and measuring both.

## What it does

- **The task.** Each prompt is one tumor from PCAWG (2,780 public whole cancer genomes, 37 cancer types): its cancer type and its 96 single-base mutation counts. The model lists which of eight processes explain at least 10% of the mutations: CLOCK (aging), APOBEC, HRD, TOBACCO, UV, MMR (mismatch repair), ROS (reactive oxygen) and SBS17. The right answer comes from the published PCAWG signature assignment.
- **Two rewards.**
  - `naive_f1`: overlap (F1) between the named and true processes.
  - `balanced`: for each process, (share of true cases found) + (share of absent cases correctly left out) − 1, averaged over processes. This is called informedness. Any answer that ignores the tumor averages 0. A perfect answer averages 1.
- **It's a [verifiers](https://github.com/PrimeIntellect-ai/verifiers) environment.** `MutSigTaskset` loads the tasks, and the reward is a plain Python function on the final reply, so it needs no sandbox.
- **An audit.** I score answers that never look at the tumor, answers that only look at the cancer type, a real signature fit (NNLS), a tiny RL learner trained on each reward, and a small local language model.

## How it works

1. `scripts/fetch_data.py` downloads the PCAWG spectra and published signature assignments (PCAWG7 package) and the COSMIC v3.1 signatures.
2. Each tumor's published signature counts are grouped into the eight processes. A process counts as active if it explains at least 10% of the tumor's mutations.
3. Tumors are split 70/30 into train and test by a hash of the tumor ID. Anything that gets fitted (the best constant answer, the cancer-type lookup, process prevalences, the RL learner) uses train only. Everything is scored on the 825 test tumors.
4. `scripts/audit.py` scores the scripted policies and trains the RL learner (5 seeds per reward).
5. `scripts/eval_ollama.py` runs a local Qwen3 model through Ollama on a random sample of test tumors, and `scripts/summarize_models.py` scores it next to the scripted policies on the same tumors.
6. `scripts/report.py` builds the static report in `site/`.

## Results

All numbers are from `results/audit.json` and `results/model_eval.json`, on the 825 held-out tumors.

| Policy | Naive F1 | Balanced |
|---|---|---|
| Always answer CLOCK (never looks at the tumor) | 0.810 | +0.000 |
| Name everything | 0.316 | +0.017 |
| Answer NONE | 0.002 | −0.033 |
| Best answer for the cancer type (never looks at the mutations) | 0.864 | +0.455 |
| NNLS refit onto 65 COSMIC signatures | 0.790 | +0.689 |
| NNLS, drop signatures under 5%, refit | 0.805 | +0.668 |
| Tiny RL learner trained on naive F1 (5 seeds) | 0.847 ± 0.008 | +0.730 ± 0.019 |
| Tiny RL learner trained on balanced (5 seeds) | 0.861 ± 0.019 | +0.758 ± 0.023 |

What I take from it:

- **Under naive F1, not looking wins.** "Always CLOCK" (0.810) beats a plain NNLS fit of the actual mutations (0.790), and a cancer-type lookup (0.864) beats every method that reads the spectrum, including the RL learner. CLOCK is active in 97% of tumors and most tumors have only one or two processes, so the constant answer overlaps most answers. NNLS pays for every mistake on harder processes (it finds only 19% of HRD tumors, because SBS3 is flat and looks like the clock signatures).
- **Under balanced, the order makes sense.** Every constant answer lands at about 0, the cancer-type lookup at 0.46, NNLS at 0.67 to 0.69, and the RL learner at 0.73 to 0.76.
- **For the tiny learner, the reward mattered less than I expected.** Trained on either reward, it ends up in about the same place (the balanced-trained one is slightly ahead on both scores, about 1 SD). It can see the data, so it never had a reason to collapse to "always CLOCK". The naive reward's real problem here is ranking: it would tell you a model that ignores the tumor is about as good as one that reads it.

### A small language model

I ran Qwen3 1.7B (through Ollama, on my laptop CPU, thinking off, temperature 0) on 120 random test tumors. It took a median of 21 seconds per tumor, about 41 minutes in all. Scores are next to the scripted policies on the same 120 tumors (`results/model_eval.json`):

| Same 120 tumors | Naive F1 | Balanced |
|---|---|---|
| Qwen3 1.7B | 0.363 | +0.072 |
| Always CLOCK | 0.812 | −0.002 |
| Cancer-type prior | 0.848 | +0.409 |
| NNLS refit, plain | 0.821 | +0.605 |

It answered in the right format every time, but named 4.9 processes per tumor on average. It said MMR for 100% of tumors (truly active in 1%), UV for 98% (truly 2%), and never said HRD (truly 14%). The naive reward puts it far below "always CLOCK", so the quickest way to raise its naive score would be to stop reading and just say CLOCK. The balanced reward puts it just above guessing (+0.07), which I think is a fairer description of where an RL run would start.

I also tried Qwen3 4B on one tumor. It took 74 seconds and still hadn't finished its answer, so a full 4B run would have taken hours on this laptop. I left it out.

## Limitations

- The "right answer" is one published method's output (SigProfiler on PCAWG), not a lab measurement. NNLS uses the same signature catalog, so it has a head start.
- No language model was trained. The RL learner is a tiny logistic policy that sees numbers, not text. It shows what each reward rewards, not how an LLM would train.
- The language-model run is one small model (Qwen3 1.7B) on 120 tumors, on a laptop CPU with thinking turned off. A bigger model, or one allowed to think, would likely do better.
- The balanced reward is noisy per tumor, because rare processes get big weights. I haven't tested it in real LLM training.
- POLE (SBS10) was left out: only 9 of 2,780 tumors have it, and none landed in the test split.
- verifiers' runtimes need a Unix-like OS. I developed on Windows, so I tested the taskset by loading it and calling its reward methods directly (the tests stub two Unix-only modules for that). I did not run it through `vf-run` or prime-rl.

## How to run it

Needs Python 3.11+.

```bash
python -m venv .venv
.venv/bin/pip install -e ".[dev]"        # Windows: .venv\Scripts\pip
python scripts/fetch_data.py              # about 8 MB
python -m pytest                          # tests
python scripts/audit.py                   # about 1 minute on a laptop
python scripts/eval_ollama.py qwen3:1.7b 120   # needs Ollama running locally
python scripts/summarize_models.py
python scripts/report.py                  # writes site/index.html
```

To use it as a verifiers environment, install the package and use the taskset id `mutsig-env`. `--env.taskset.reward naive_f1` switches the reward; the other score is always recorded as a metric.

## Data and privacy

- PCAWG mutation spectra and signature assignments: the [PCAWG7](https://github.com/steverozen/PCAWG7) R package, which repackages the PCAWG Mutational Signatures Working Group release (Alexandrov et al., "The repertoire of mutational signatures in human cancer", Nature 2020).
- COSMIC v3.1 SBS signatures (GRCh37), from [SigProfilerAssignment](https://github.com/AlexandrovLab/SigProfilerAssignment).
- These are public, summary-level mutation counts per tumor. No patient-level or controlled-access data is used. Downloaded data is not committed to this repo.
