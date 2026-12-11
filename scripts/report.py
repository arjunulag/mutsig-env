"""Build the static report (site/index.html) from results/*.json."""

import html
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "results"
SITE = ROOT / "site"

ORDER = [
    "always CLOCK",
    "everything",
    "nothing",
    "cancer-type prior",
    "NNLS refit, plain",
    "NNLS refit, pruned at 5%",
    "RL learner trained on naive_f1",
    "RL learner trained on balanced",
]
NOTE = {
    "always CLOCK": "same answer every time; never looks at the tumor",
    "everything": "names all eight processes every time",
    "nothing": "answers NONE every time",
    "cancer-type prior": "best fixed answer per cancer type; never looks at the mutations",
    "NNLS refit, plain": "fits the 96 counts to 65 COSMIC signatures",
    "NNLS refit, pruned at 5%": "same, then drops signatures under 5% and refits",
    "RL learner trained on naive_f1": "tiny logistic policy, GRPO-style, 5 seeds",
    "RL learner trained on balanced": "same learner, trained on the balanced reward",
}


def rows_from_audit(audit):
    rows = []
    for name in ORDER:
        if name in audit["policies"]:
            s = audit["policies"][name]
            rows.append((name, s["naive_f1"], s["balanced"], None))
        elif name in audit["rl"]:
            runs = audit["rl"][name]
            nf = [r["naive_f1"] for r in runs]
            bl = [r["balanced"] for r in runs]
            sd = (_sd(nf), _sd(bl))
            rows.append((name, sum(nf) / len(nf), sum(bl) / len(bl), sd))
    return rows


def _sd(xs):
    m = sum(xs) / len(xs)
    return (sum((x - m) ** 2 for x in xs) / len(xs)) ** 0.5


def chart(rows, bar_h=14, gap=12):
    """One SVG: row names, then two small-multiple panels (each its own zero-based scale)."""
    name_w, panel_w, pad = 230, 300, 40
    panels = [("Naive set F1", 1, 0.0, 1.0, (0, 0.5, 1)), ("Balanced (chance-corrected)", 2, -0.2, 1.0, (-0.2, 0, 0.5, 1))]
    top = 30
    h = top + len(rows) * (bar_h + gap) + 22
    W = name_w + len(panels) * (panel_w + pad)
    out = [f'<svg viewBox="0 0 {W} {h}" role="img" aria-label="Scores per policy, two panels: naive F1 and balanced">']
    for i, row in enumerate(rows):
        y = top + i * (bar_h + gap)
        out.append(f'<text x="0" y="{y + bar_h - 3}" class="name">{html.escape(row[0])}</text>')
    for p, (title, idx, lo, hi, ticks) in enumerate(panels):
        x_off = name_w + p * (panel_w + pad)
        scale = lambda v, lo=lo, hi=hi, x_off=x_off: x_off + (v - lo) / (hi - lo) * panel_w  # noqa: E731
        out.append(f'<text x="{x_off}" y="14" class="ptitle">{html.escape(title)}</text>')
        for t in ticks:
            x = scale(t)
            out.append(f'<line x1="{x:.1f}" x2="{x:.1f}" y1="{top - 6}" y2="{h - 18}" class="{"axis" if t == 0 else "grid"}"/>')
            out.append(f'<text x="{x:.1f}" y="{h - 4}" class="tick" text-anchor="middle">{t:g}</text>')
        for i, row in enumerate(rows):
            v = row[idx]
            y = top + i * (bar_h + gap)
            a, b = sorted((scale(0), scale(v)))
            w = max(b - a, 1.5)
            r = min(4, w / 2)
            tip = f"{row[0]}, {title}: {v:.3f}"
            out.append(
                f'<g class="bar"><title>{html.escape(tip)}</title>'
                f'<rect x="{a:.1f}" y="{y}" width="{w:.1f}" height="{bar_h}" rx="{r:.1f}" class="mark"/>'
                f'<rect x="{x_off}" y="{y - gap / 2}" width="{panel_w}" height="{bar_h + gap}" class="hit"/></g>'
            )
            tx, anchor = (b + 4, "start") if v >= 0 else (a - 4, "end")
            out.append(f'<text x="{tx:.1f}" y="{y + bar_h - 3}" class="val" text-anchor="{anchor}">{v:.2f}</text>')
    out.append("</svg>")
    return '<div class="chart">' + "\n".join(out) + "</div>"


def table(rows):
    body = []
    for name, nf, bl, sd in rows:
        nfs = f"{nf:.3f}" + (f" ± {sd[0]:.3f}" if sd else "")
        bls = f"{bl:+.3f}" + (f" ± {sd[1]:.3f}" if sd else "")
        body.append(
            f"<tr><td>{html.escape(name)}</td><td class='n'>{nfs}</td><td class='n'>{bls}</td>"
            f"<td class='muted'>{html.escape(NOTE.get(name, ''))}</td></tr>"
        )
    return (
        "<table><thead><tr><th>Policy</th><th>Naive F1</th><th>Balanced</th><th>What it does</th>"
        "</tr></thead><tbody>" + "".join(body) + "</tbody></table>"
    )


def model_section(models):
    if not models:
        return "<p class='muted'>No model runs saved yet.</p>"
    parts = []
    for name, m in models.items():
        mm, same = m["model"], m["same_tumors"]
        rows = [(name + " (local, CPU)", mm["naive_f1"], mm["balanced"])] + [
            (k, v["naive_f1"], v["balanced"]) for k, v in same.items()
        ]
        trs = "".join(
            f"<tr><td>{html.escape(r[0])}</td><td class='n'>{r[1]:.3f}</td><td class='n'>{r[2]:+.3f}</td></tr>"
            for r in rows
        )
        calls = ", ".join(
            f"{k} {mm['call_rate'][k]:.0%} (true {mm['true_rate'][k]:.0%})"
            for k in mm["call_rate"]
            if mm["call_rate"][k] is not None
        )
        parts.append(
            f"<h3>{html.escape(name)}: {mm['tumors']} test tumors</h3>"
            f"<p>Answered in the right format: {mm['answered']} of {mm['tumors']}. "
            f"Median {mm['median_seconds']:.0f} s per tumor on a laptop CPU "
            f"({mm['total_minutes_excluding_those']:.0f} min total, not counting {mm['calls_over_5_min']} calls that spanned the laptop being paused). "
            f"Up to {mm['max_tokens']} output tokens, thinking off.</p>"
            f"<table><thead><tr><th>Same tumors</th><th>Naive F1</th><th>Balanced</th></tr></thead><tbody>{trs}</tbody></table>"
            f"<p class='muted'>How often it named each process: {html.escape(calls)}.</p>"
        )
    return "\n".join(parts)


CSS = """
:root{--surface:#ffffff;--text:#191919;--muted:#666666;--series:#257de0;--grid:#e6e6e6;--line:#d9d9d9}
@media (prefers-color-scheme: dark){:root{--surface:#191919;--text:#efefef;--muted:#9c9c9c;--series:#338ced;--grid:#333333;--line:#444444}}
body{background:var(--surface);color:var(--text);font:16px/1.55 system-ui,-apple-system,Segoe UI,sans-serif;max-width:900px;margin:2rem auto;padding:0 1rem}
h1{font-size:1.6rem;margin-bottom:.2rem} h2{margin-top:2.2rem;font-size:1.2rem} h3{font-size:1.05rem}
.muted{color:var(--muted)} .lede{font-size:1.1rem}
table{border-collapse:collapse;width:100%;margin:.6rem 0;font-size:.92rem}
th,td{border-bottom:1px solid var(--line);padding:.35rem .5rem;text-align:left;vertical-align:top}
td.n{font-variant-numeric:tabular-nums;white-space:nowrap}
.chart svg{width:100%;height:auto}
.name{font-size:12px;fill:var(--text)} .axis{stroke:var(--muted);stroke-width:1}
.ptitle{font-size:13px;fill:var(--text);font-weight:600}
.tick{font-size:11px;fill:var(--muted)} .val{font-size:11px;fill:var(--text)}
.grid{stroke:var(--grid);stroke-width:1}
.mark{fill:var(--series)} .hit{fill:transparent} .bar:hover .mark{opacity:.8}
.headline{display:flex;gap:1rem;flex-wrap:wrap;margin:1rem 0}
.tile{border:1px solid var(--line);border-radius:8px;padding:.7rem 1rem;flex:1;min-width:200px}
.tile b{font-size:1.5rem;display:block}
code{font-size:.9em}
"""


def main():
    audit = json.loads((RES / "audit.json").read_text())
    models_path = RES / "model_eval.json"
    models = json.loads(models_path.read_text()) if models_path.exists() else {}
    rows = rows_from_audit(audit)
    d = audit["data"]
    pol = audit["policies"]
    clock, nnls = pol["always CLOCK"], pol["NNLS refit, plain"]
    page = f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>mutsig-env: a reward check on real tumor genomes</title><style>{CSS}</style></head><body>
<h1>mutsig-env</h1>
<p class="lede">An RL environment where a model reads a real tumor's mutations and names the processes that caused them. Before training anything on it, I checked whether its reward can be gamed.</p>
<p class="muted">Data: {d['tumors']:,} public PCAWG whole cancer genomes ({d['cancer_types']} cancer types). Fitted on {d['train']:,} tumors, scored on {d['test']:,} held-out tumors. All runs on a laptop CPU.</p>

<div class="headline">
<div class="tile"><b>{clock['naive_f1']:.2f}</b>naive F1 for answering "CLOCK" every time, without looking at the tumor</div>
<div class="tile"><b>{nnls['naive_f1']:.2f}</b>naive F1 for an NNLS fit that actually reads the 96 mutation counts</div>
<div class="tile"><b>{clock['balanced']:+.2f} vs {nnls['balanced']:+.2f}</b>the same two under the balanced reward</div>
</div>

<h2>The task</h2>
<p>Each prompt is one tumor: its cancer type and its 96 single-base mutation counts (each substitution in its three-letter DNA context). The model answers with the mutational processes that explain at least 10% of the mutations, out of eight: clock-like aging, APOBEC, HR deficiency (HRD), tobacco, UV, mismatch repair, reactive oxygen, and SBS17. The right answer is the published PCAWG signature assignment.</p>

<h2>Scores on the held-out tumors</h2>
{chart(rows)}
{table(rows)}
<p class="muted">Naive F1: overlap between the named and true processes. Balanced: for each process, (share of true cases found) + (share of absent cases correctly left out) − 1, averaged over processes. Any answer that ignores the tumor averages 0 on the tumors the prevalences come from; a perfect answer averages 1. RL rows: mean ± SD over 5 seeds.</p>

<h2>Why "always CLOCK" scores so well</h2>
<p>The clock-like process is active in {d['prevalence_train']['CLOCK']:.0%} of tumors, and most tumors have only one or two active processes. So naming CLOCK alone already overlaps most answers. A real fit pays for every mistake on the rarer, harder processes (like HRD, whose signature is flat and easy to confuse with the clock-like ones), while the constant answer never tries. The naive reward can't tell "didn't look" from "looked and got some wrong".</p>

<h2>A small language model on the same task</h2>
{model_section(models)}

<h2>A tiny RL learner</h2>
<p>To see what each reward teaches, I trained a tiny policy (one logistic yes/no per process, reading the spectrum, mutation count and cancer type) with GRPO-style policy gradient: {audit['rl_settings']['steps']} steps, batch {audit['rl_settings']['batch']}, {audit['rl_settings']['group']} samples per tumor. All 10 runs took {audit['timing_seconds']['rl_all_runs']:.0f} seconds on the CPU. It's a stand-in for an LLM policy, not a good classifier.</p>

<h2>Limitations</h2>
<ul>
<li>The "truth" is one published method's assignment (SigProfiler), not a lab measurement. NNLS uses the same signature catalog, so it has a head start.</li>
<li>No LLM was trained. The RL learner is tiny and sees numbers, not text.</li>
<li>Model runs are small samples on a laptop CPU, with thinking turned off.</li>
<li>The balanced reward is noisy per tumor: rare processes get big weights. I haven't tested it in real LLM training.</li>
<li>POLE (SBS10) was left out: 9 tumors in all of PCAWG, none in the test split.</li>
</ul>

<h2>Data</h2>
<p class="muted">PCAWG spectra and signature assignments from the PCAWG7 package (Alexandrov et al., Nature 2020, via github.com/steverozen/PCAWG7). COSMIC v3.1 SBS signatures from SigProfilerAssignment. Public, de-identified summary counts; no patient-level data is stored in this repo.</p>
</body></html>
"""
    SITE.mkdir(exist_ok=True)
    (SITE / "index.html").write_text(page, encoding="utf-8")
    print("wrote", SITE / "index.html")


if __name__ == "__main__":
    main()
