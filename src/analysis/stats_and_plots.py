"""Statistical validation and publication-grade tables/figures.

All numbers written to paper/tables, paper/figures, and paper/generated/numbers.tex
are computed from results artifacts. No metric is invented.
"""

from __future__ import annotations

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import stats

from src.utils.runtime import load_json, repo_root, save_json

OPT_ORDER = [
    "A-Lumina",
    "AdamW",
    "C-AdamW",
    "Lion",
    "C-Lion",
    "Adafactor",
    "SGD+Momentum",
]
BASELINES = [o for o in OPT_ORDER if o != "A-Lumina"]
ABLATION_ORDER = [
    "A-Lumina",
    "w/o-rms-gate",
    "w/o-agreement-mask",
    "w/o-cautious-wd",
    "Lumina-1",
]


def _finite(xs):
    return [float(x) for x in xs if x is not None and math.isfinite(float(x))]


def summarize(values: list[float]) -> dict:
    arr = np.asarray(_finite(values), dtype=float)
    n = int(arr.size)
    if n == 0:
        return {
            "n": 0,
            "mean": None,
            "std": None,
            "median": None,
            "iqr": None,
            "ci95_low": None,
            "ci95_high": None,
        }
    mean = float(arr.mean())
    std = float(arr.std(ddof=1)) if n > 1 else 0.0
    median = float(np.median(arr))
    q75, q25 = np.percentile(arr, [75, 25])
    iqr = float(q75 - q25)
    if n > 1:
        se = std / math.sqrt(n)
        tcrit = float(stats.t.ppf(0.975, n - 1))
        ci_low, ci_high = mean - tcrit * se, mean + tcrit * se
    else:
        ci_low = ci_high = mean
    return {
        "n": n,
        "mean": mean,
        "std": std,
        "median": median,
        "iqr": iqr,
        "ci95_low": float(ci_low),
        "ci95_high": float(ci_high),
    }


def holm_adjust(pvals: list[float | None]) -> list[float | None]:
    indexed = [(i, p) for i, p in enumerate(pvals) if p is not None and math.isfinite(p)]
    m = len(indexed)
    out: list[float | None] = [None] * len(pvals)
    if m == 0:
        return out
    indexed.sort(key=lambda t: t[1])
    adj = [0.0] * m
    running = 0.0
    for rank, (i, p) in enumerate(indexed, start=1):
        val = min(1.0, (m - rank + 1) * p)
        running = max(running, val)
        adj[rank - 1] = running
    # Holm step-down: enforce monotonicity from the largest p backward.
    for k in range(m - 2, -1, -1):
        adj[k] = min(adj[k], adj[k + 1]) if k + 1 < m else adj[k]
    # Recompute standard Holm from sorted p-values.
    holm = [0.0] * m
    prev = 0.0
    for rank, (_, p) in enumerate(indexed, start=1):
        val = min(1.0, (m - rank + 1) * float(p))
        prev = max(prev, val)
        holm[rank - 1] = prev
    for (i, _), hp in zip(indexed, holm):
        out[i] = float(hp)
    return out


def paired_compare(ref: list[float], base: list[float], higher_is_better: bool) -> dict:
    a = np.asarray(ref, dtype=float)
    b = np.asarray(base, dtype=float)
    n = int(min(a.size, b.size))
    a, b = a[:n], b[:n]
    wins = ties = losses = 0
    for x, y in zip(a, b):
        if higher_is_better:
            if x > y:
                wins += 1
            elif x < y:
                losses += 1
            else:
                ties += 1
        else:
            if x < y:
                wins += 1
            elif x > y:
                losses += 1
            else:
                ties += 1
    diff = a - b
    t_stat = t_p = w_stat = w_p = d = None
    if n >= 2 and np.std(diff, ddof=1) > 0:
        t_res = stats.ttest_rel(a, b)
        t_stat = float(t_res.statistic)
        t_p = float(t_res.pvalue)
        d = float(diff.mean() / diff.std(ddof=1))
    elif n >= 2:
        t_stat, t_p, d = 0.0, 1.0, 0.0
    if n >= 2 and np.any(diff != 0):
        try:
            w_res = stats.wilcoxon(a, b, zero_method="wilcox", alternative="two-sided")
            w_stat = float(w_res.statistic)
            w_p = float(w_res.pvalue)
        except ValueError:
            w_stat = w_p = None
    return {
        "n": n,
        "wins": wins,
        "ties": ties,
        "losses": losses,
        "t_stat": t_stat,
        "t_pvalue": t_p,
        "wilcoxon_stat": w_stat,
        "wilcoxon_pvalue": w_p,
        "cohens_d": d,
        "reference_values": [float(x) for x in a],
        "baseline_values": [float(x) for x in b],
    }


def _load_records(path: Path) -> list[dict]:
    if not path.exists():
        return []
    payload = load_json(path)
    if isinstance(payload, list):
        return payload
    return []


def _filter_profile(rows: list[dict], profile: str) -> list[dict]:
    matched = [r for r in rows if r.get("profile") == profile]
    return matched if matched else rows


def _group(rows, key_fields, metric):
    buckets = defaultdict(list)
    for r in rows:
        key = tuple(r.get(k) for k in key_fields)
        if metric in r and r[metric] is not None:
            buckets[key].append(float(r[metric]))
    return buckets


PROBLEM_LABELS = {
    "beale": "Beale",
    "rosenbrock": "Rosenbrock",
    "noisy_quadratic": "Noisy quadratic",
    "sparse_quadratic": "Sparse quadratic",
}
VARIANT_LABELS = {
    "A-Lumina": "A-Lumina",
    "w/o-rms-gate": "w/o RMS scale",
    "w/o-agreement-mask": "w/o agreement mask",
    "w/o-cautious-wd": "w/o cautious WD",
    "Lumina-1": "Lumina-1",
}
SETTING_LABELS = {
    "final_loss / problem=beale": "Beale final loss",
    "final_loss / problem=rosenbrock": "Rosenbrock final loss",
    "final_loss / problem=noisy_quadratic": "Noisy quadratic final loss",
    "final_loss / problem=sparse_quadratic": "Sparse quadratic final loss",
    "final_test_accuracy": "Vision test accuracy",
    "final_val_perplexity": "NLP validation perplexity",
    "final_test_accuracy / benchmark=finetune": "Fine-tune test accuracy",
}


def _fmt(x, digits=4):
    if x is None:
        return "---"
    if isinstance(x, str):
        return x
    return f"{float(x):.{digits}f}"


def _fmt_tex(x, digits=4):
    """Format a numeric table cell for LaTeX, using math scientific notation."""
    if x is None:
        return "---"
    if isinstance(x, str):
        return x
    val = float(x)
    ax = abs(val)
    if ax != 0.0 and (ax >= 1.0e4 or ax < 1.0e-3):
        mant, exp = f"{val:.{digits}e}".split("e")
        return f"${mant}\\times 10^{{{int(exp)}}}$"
    return f"{val:.{digits}f}"


def _fmt_lr_tex(lr) -> str:
    """Always render learning rates in scientific notation."""
    val = float(lr)
    mant, exp = f"{val:.1e}".split("e")
    return f"${mant}\\times 10^{{{int(exp)}}}$"


def _fmt_ci(low, high, digits=4, wrap: bool = False) -> str:
    left = _fmt_plain_or_sci(low, digits)
    right = _fmt_plain_or_sci(high, digits)
    if wrap:
        return f"\\shortstack[c]{{$[{left},$\\\\${right}]$}}"
    return f"$[{left},\\,{right}]$"


def _fmt_plain_or_sci(x, digits=4) -> str:
    if x is None:
        return "---"
    val = float(x)
    ax = abs(val)
    if ax != 0.0 and (ax >= 1.0e4 or ax < 1.0e-3):
        mant, exp = f"{val:.{digits}e}".split("e")
        return f"{mant}\\times 10^{{{int(exp)}}}"
    return f"{val:.{digits}f}"


def _tex_escape(s: str) -> str:
    return (
        str(s)
        .replace("\\", "\\textbackslash{}")
        .replace("_", "\\_")
        .replace("%", "\\%")
        .replace("#", "\\#")
        .replace("&", "\\&")
    )


def _tex_opt(name: str) -> str:
    """Escape optimizer names; keep the plus sign in SGD+Momentum readable."""
    if name == "SGD+Momentum":
        return "SGD+Momentum"
    return _tex_escape(name)


def write_table(
    path: Path,
    caption: str,
    label: str,
    header: list[str],
    rows: list[list[str]],
    colspec: str | None = None,
    landscape: bool = False,
    size: str = "small",
    group_breaks: bool = False,
    arraystretch: str | None = None,
) -> None:
    cols = colspec or ("l" + "c" * (len(header) - 1))
    lines = [
        "% Auto-generated from results/stats_summary.json. Do not edit by hand.",
    ]
    if landscape:
        lines.append("\\begin{landscape}")
    lines += [
        "\\begin{table}[H]",
        "\\centering",
        f"\\{size}",
    ]
    if arraystretch:
        lines.append(f"\\renewcommand{{\\arraystretch}}{{{arraystretch}}}")
    lines += [
        f"\\caption{{{caption}}}",
        f"\\label{{{label}}}",
        f"\\begin{{tabular}}{{{cols}}}",
        "\\toprule",
        " & ".join(header) + " \\\\",
        "\\midrule",
    ]
    prev_group = None
    for row in rows:
        if group_breaks and prev_group is not None and row[0] != prev_group:
            lines.append("\\midrule")
        lines.append(" & ".join(row) + " \\\\")
        prev_group = row[0]
    lines += ["\\bottomrule", "\\end{tabular}", "\\end{table}"]
    if landscape:
        lines.append("\\end{landscape}")
    lines.append("")
    path.write_text("\n".join(lines), encoding="utf-8")


def plot_curves(path_pdf: Path, path_png: Path, series: dict, xlabel: str, ylabel: str, title: str) -> None:
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    for name, pts in series.items():
        if not pts:
            continue
        xs = [p[0] for p in pts]
        ys = [p[1] for p in pts]
        ax.plot(xs, ys, label=name, linewidth=1.6)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8, ncol=2)
    fig.tight_layout()
    fig.savefig(path_pdf, bbox_inches="tight")
    fig.savefig(path_png, dpi=160, bbox_inches="tight")
    plt.close(fig)


def plot_bars(path_pdf, path_png, labels, values, ylabel, title):
    fig, ax = plt.subplots(figsize=(7.2, 4.4))
    ax.bar(range(len(labels)), values, color="#3b6ea5")
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=20, ha="right")
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.grid(True, axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(path_pdf, bbox_inches="tight")
    fig.savefig(path_png, dpi=160, bbox_inches="tight")
    plt.close(fig)


def _lr_tick(lr: float) -> str:
    exp = int(round(np.log10(lr)))
    mant = lr / (10 ** exp)
    if abs(mant - 1.0) < 1e-12:
        return rf"$10^{{{exp}}}$"
    return rf"${mant:.0f}\times10^{{{exp}}}$"


def plot_heatmap(path_pdf, path_png, grids: dict, title: str):
    names = list(grids.keys())
    fig, axes = plt.subplots(2, 3, figsize=(9.6, 6.4), squeeze=False)
    flat = list(axes.ravel())
    for ax, name in zip(flat, names):
        mat, lrs, betas = grids[name]
        im = ax.imshow(mat, aspect="auto", origin="lower", cmap="viridis")
        ax.set_xticks(range(len(betas)))
        ax.set_xticklabels([f"{b:.2f}" for b in betas])
        ax.set_yticks(range(len(lrs)))
        ax.set_yticklabels([_lr_tick(lr) for lr in lrs])
        ax.set_xlabel(r"$\beta$")
        ax.set_ylabel("Learning rate")
        ax.set_title(name, pad=8)
        cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        cbar.ax.tick_params(labelsize=8)
        ax.tick_params(axis="both", labelsize=8)
    for ax in flat[len(names) :]:
        ax.axis("off")
    fig.suptitle(title, y=0.98)
    fig.tight_layout()
    fig.savefig(path_pdf, bbox_inches="tight")
    fig.savefig(path_png, dpi=170, bbox_inches="tight")
    plt.close(fig)


def plot_pareto(path_pdf, path_png, points):
    fig, ax = plt.subplots(figsize=(7.6, 4.8))
    colors = {
        "A-Lumina": "#1f4e79",
        "AdamW": "#c46b2c",
        "C-AdamW": "#2e7d32",
        "Lion": "#6a1b9a",
        "C-Lion": "#00838f",
        "Adafactor": "#ad1457",
        "SGD+Momentum": "#5d4037",
    }
    markers = {
        "A-Lumina": "o",
        "AdamW": "s",
        "C-AdamW": "D",
        "Lion": "^",
        "C-Lion": "v",
        "Adafactor": "P",
        "SGD+Momentum": "X",
    }
    for name, mem, acc in points:
        ax.scatter(
            mem / 1024.0,
            acc,
            s=70,
            color=colors.get(name, "#333333"),
            marker=markers.get(name, "o"),
            label=name,
            zorder=3,
        )
    ax.set_xlabel("Optimizer state (KiB)")
    ax.set_ylabel("Vision test accuracy")
    ax.set_title("CPU-verified memory-accuracy Pareto view")
    ax.set_xlim(-20, 920)
    ymin = min(p[2] for p in points) - 0.025
    ymax = max(p[2] for p in points) + 0.025
    ax.set_ylim(ymin, ymax)
    ax.grid(True, alpha=0.3)
    ax.legend(
        loc="center left",
        bbox_to_anchor=(1.02, 0.5),
        frameon=False,
        fontsize=8,
        borderaxespad=0.0,
    )
    fig.tight_layout()
    fig.savefig(path_pdf, bbox_inches="tight")
    fig.savefig(path_png, dpi=170, bbox_inches="tight")
    plt.close(fig)


def plot_method(path_pdf, path_png):
    fig, ax = plt.subplots(figsize=(9.4, 2.55))
    ax.set_xlim(0, 12.2)
    ax.set_ylim(0.15, 2.35)
    ax.axis("off")
    boxes = [
        (0.25, 0.55, 2.35, 1.35, "Gradient $g_t$\n$\\gamma_t=\\mathrm{rms}(g_t)$"),
        (3.15, 0.55, 2.45, 1.35, "EMA momentum $m_t$\nsingle $O(d)$ state"),
        (6.15, 0.55, 2.55, 1.35, "RMS scale $s_t$\n+ agreement mask"),
        (9.25, 0.55, 2.55, 1.35, "Clip by $\\tau$\n+ cautious WD"),
    ]
    for x, y, w, h, text in boxes:
        ax.add_patch(
            plt.Rectangle((x, y), w, h, fill=True, facecolor="#d9e6f2", edgecolor="#1f4e79", lw=1.2)
        )
        ax.text(x + w / 2.0, y + h / 2.0, text, ha="center", va="center", fontsize=9)
    arrows = [(2.60, 3.15), (5.60, 6.15), (8.70, 9.25)]
    for x0, x1 in arrows:
        ax.annotate(
            "",
            xy=(x1, 1.22),
            xytext=(x0, 1.22),
            arrowprops=dict(arrowstyle="->", lw=1.4, color="#1f4e79"),
        )
    fig.tight_layout()
    fig.savefig(path_pdf, bbox_inches="tight")
    fig.savefig(path_png, dpi=170, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--profile", default="cpu-laptop")
    args = parser.parse_args()
    root = repo_root()
    results = root / "results"
    paper = root / "paper"
    tables = paper / "tables"
    figures = paper / "figures"
    generated = paper / "generated"
    for d in (tables, figures, generated):
        d.mkdir(parents=True, exist_ok=True)

    env = load_json(results / "env_manifest.json") if (results / "env_manifest.json").exists() else {}
    integrity = load_json(results / "integrity_report.json") if (results / "integrity_report.json").exists() else {}
    syn = _filter_profile(_load_records(results / "synthetic" / "summary.json"), args.profile)
    vis = _filter_profile(_load_records(results / "vision" / "summary.json"), args.profile)
    nlp = _filter_profile(_load_records(results / "nlp" / "summary.json"), args.profile)
    abl_syn = _filter_profile(_load_records(results / "ablations" / "synthetic_summary.json"), args.profile)
    abl_vis = _filter_profile(_load_records(results / "ablations" / "vision_summary.json"), args.profile)
    sens = _filter_profile(_load_records(results / "sensitivity" / "summary.json"), args.profile)
    finetune = _filter_profile(_load_records(results / "finetune" / "summary.json"), args.profile)

    summary: dict = {
        "profile": args.profile,
        "honesty_label": env.get("honesty_label", "CPU-Verified Local Benchmarks"),
        "env": env,
        "integrity": integrity,
        "synthetic": {},
        "vision": {},
        "nlp": {},
        "ablations": {"rosenbrock": {}, "vision_accuracy": {}},
        "sensitivity": {},
        "finetune": {},
        "comparisons": [],
        "win_tie_loss": {},
    }

    # Synthetic summaries
    syn_rows_tex = []
    for problem in sorted({r["problem"] for r in syn}):
        summary["synthetic"][problem] = {}
        for opt in OPT_ORDER:
            vals = [r["final_loss"] for r in syn if r["problem"] == problem and r["optimizer"] == opt]
            stats_d = summarize(vals)
            summary["synthetic"][problem][opt] = stats_d
            if stats_d["n"]:
                syn_rows_tex.append(
                    [
                        PROBLEM_LABELS.get(problem, _tex_escape(problem)),
                        _tex_opt(opt),
                        str(stats_d["n"]),
                        _fmt_tex(stats_d["mean"]),
                        _fmt_tex(stats_d["std"]),
                        _fmt_tex(stats_d["median"]),
                        _fmt_ci(stats_d["ci95_low"], stats_d["ci95_high"]),
                    ]
                )

    vis_rows_tex = []
    for opt in OPT_ORDER:
        acc = [r["final_test_accuracy"] for r in vis if r["optimizer"] == opt]
        loss = [r["final_test_loss"] for r in vis if r["optimizer"] == opt]
        mem = [r["optimizer_state_bytes"] for r in vis if r["optimizer"] == opt]
        step = [r["mean_step_time_sec"] for r in vis if r["optimizer"] == opt]
        summary["vision"][opt] = {
            "accuracy": summarize(acc),
            "loss": summarize(loss),
            "state_bytes": summarize(mem),
            "step_time": summarize(step),
        }
        if acc:
            vis_rows_tex.append(
                [
                    _tex_opt(opt),
                    str(len(acc)),
                    _fmt_tex(summary["vision"][opt]["accuracy"]["mean"]),
                    _fmt_tex(summary["vision"][opt]["accuracy"]["std"]),
                    str(int(round(summary["vision"][opt]["state_bytes"]["mean"]))),
                    _fmt_tex(summary["vision"][opt]["step_time"]["mean"], 5),
                ]
            )

    nlp_rows_tex = []
    for opt in OPT_ORDER:
        ppl = [r["final_val_perplexity"] for r in nlp if r["optimizer"] == opt]
        loss = [r["final_val_loss"] for r in nlp if r["optimizer"] == opt]
        summary["nlp"][opt] = {"perplexity": summarize(ppl), "loss": summarize(loss)}
        if ppl:
            nlp_rows_tex.append(
                [
                    _tex_opt(opt),
                    str(len(ppl)),
                    _fmt_tex(summary["nlp"][opt]["loss"]["mean"]),
                    _fmt_tex(summary["nlp"][opt]["perplexity"]["mean"]),
                    _fmt_tex(summary["nlp"][opt]["perplexity"]["std"]),
                ]
            )

    for variant in ABLATION_ORDER:
        summary["ablations"]["rosenbrock"][variant] = summarize(
            [r["final_loss"] for r in abl_syn if r.get("variant") == variant]
        )
        summary["ablations"]["vision_accuracy"][variant] = summarize(
            [r["final_test_accuracy"] for r in abl_vis if r.get("variant") == variant]
        )

    for opt in OPT_ORDER:
        acc = [r["final_test_accuracy"] for r in finetune if r["optimizer"] == opt]
        summary["finetune"][opt] = summarize(acc)

    # Paired comparisons
    comparisons = []
    families = []
    for problem in sorted({r["problem"] for r in syn}):
        families.append(("final_loss", {"problem": problem}, False, syn, "optimizer", "seed"))
    families.append(("final_test_accuracy", {}, True, vis, "optimizer", "seed"))
    families.append(("final_val_perplexity", {}, False, nlp, "optimizer", "seed"))
    if finetune:
        families.append(("final_test_accuracy", {"benchmark": "finetune"}, True, finetune, "optimizer", "seed"))

    pending_p = []
    for metric, filters, higher, rows, opt_key, seed_key in families:
        ref_map = {
            r[seed_key]: r[metric]
            for r in rows
            if r.get(opt_key) == "A-Lumina" and all(r.get(k) == v for k, v in filters.items())
        }
        for base in BASELINES:
            base_map = {
                r[seed_key]: r[metric]
                for r in rows
                if r.get(opt_key) == base and all(r.get(k) == v for k, v in filters.items())
            }
            seeds = sorted(set(ref_map) & set(base_map))
            cmp = paired_compare(
                [ref_map[s] for s in seeds],
                [base_map[s] for s in seeds],
                higher_is_better=higher,
            )
            cmp.update(
                {
                    "baseline": base,
                    "filters": filters,
                    "metric": metric,
                    "reference": "A-Lumina",
                    "seeds": seeds,
                    "setting": metric + ("" if not filters else " / " + ", ".join(f"{k}={v}" for k, v in filters.items())),
                }
            )
            comparisons.append(cmp)
            pending_p.append(cmp["t_pvalue"])

    holm = holm_adjust(pending_p)
    for cmp, hp in zip(comparisons, holm):
        cmp["t_pvalue_holm"] = hp
    summary["comparisons"] = comparisons

    # Aggregate W/T/L vs each baseline across primary metrics
    wtl = {}
    for base in BASELINES:
        wins = ties = losses = 0
        for cmp in comparisons:
            if cmp["baseline"] != base:
                continue
            wins += cmp["wins"]
            ties += cmp["ties"]
            losses += cmp["losses"]
        wtl[base] = {"wins": wins, "ties": ties, "losses": losses}
    summary["win_tie_loss"] = wtl

    # Sensitivity summary
    for name in sorted({r["optimizer"] for r in sens}):
        summary["sensitivity"][name] = []
        for r in sens:
            if r["optimizer"] == name:
                summary["sensitivity"][name].append(
                    {
                        "lr": r["lr"],
                        "beta": r["beta"],
                        "final_loss": r["final_loss"],
                        "final_test_accuracy": r["final_test_accuracy"],
                    }
                )

    save_json(results / "stats_summary.json", summary)
    if args.profile == "gpu-full":
        gpu_dir = results / "gpu_summary"
        gpu_dir.mkdir(parents=True, exist_ok=True)
        save_json(gpu_dir / "stats_summary.json", summary)

    write_table(
        tables / "tab_synthetic.tex",
        "CPU-verified synthetic final objective values (mean, std, median, 95\\% CI).",
        "tab:synthetic",
        ["Problem", "Optimizer", "$n$", "Mean", "Std", "Median", "95\\% CI"],
        syn_rows_tex,
        colspec="@{}llccccc@{}",
        size="footnotesize",
        landscape=True,
    )
    write_table(
        tables / "tab_vision.tex",
        "CPU-verified vision test accuracy, optimizer-state bytes, and mean step time.",
        "tab:vision",
        ["Optimizer", "$n$", "Acc. mean", "Acc. std", "State bytes", "Step time (s)"],
        vis_rows_tex,
    )
    write_table(
        tables / "tab_nlp.tex",
        "CPU-verified character-level language-model validation loss and perplexity.",
        "tab:nlp",
        ["Optimizer", "$n$", "Val. loss", "Perplexity", "PPL std"],
        nlp_rows_tex,
    )

    abl_tex = []
    for variant in ABLATION_ORDER:
        s = summary["ablations"]["rosenbrock"][variant]
        v = summary["ablations"]["vision_accuracy"][variant]
        if s["n"] or v["n"]:
            abl_tex.append(
                [
                    VARIANT_LABELS.get(variant, _tex_escape(variant)),
                    _fmt_tex(s["mean"]),
                    _fmt_tex(s["std"]),
                    _fmt_tex(v["mean"]),
                    _fmt_tex(v["std"]),
                    str(s["n"] or v["n"]),
                ]
            )
    write_table(
        tables / "tab_ablation.tex",
        "Ablation of A-Lumina components on Rosenbrock and the vision benchmark.",
        "tab:ablation",
        ["Variant", "Rosenbrock mean", "Std", "Vision acc. mean", "Std", "$n$"],
        abl_tex,
    )

    stats_tex = []
    for cmp in comparisons:
        stats_tex.append(
            [
                SETTING_LABELS.get(cmp["setting"], _tex_escape(cmp["setting"])),
                _tex_opt(cmp["baseline"]),
                str(cmp["n"]),
                _fmt_tex(cmp["t_pvalue"], 4) if cmp["t_pvalue"] is not None else "---",
                _fmt_tex(cmp["t_pvalue_holm"], 4) if cmp["t_pvalue_holm"] is not None else "---",
                _fmt_tex(cmp["wilcoxon_pvalue"], 4) if cmp["wilcoxon_pvalue"] is not None else "---",
                _fmt_tex(cmp["cohens_d"], 3) if cmp["cohens_d"] is not None else "---",
                f"{cmp['wins']}/{cmp['ties']}/{cmp['losses']}",
            ]
        )
    write_table(
        tables / "tab_stats.tex",
        "Paired comparisons of A-Lumina against each baseline. W/T/L counts seeds.",
        "tab:stats",
        ["Setting", "Baseline", "$n$", "$p_t$", "$p_{\\mathrm{Holm}}$", "$p_W$", "$d$", "W/T/L"],
        stats_tex,
        colspec="llcccccc",
        landscape=True,
        size="scriptsize",
        group_breaks=True,
        arraystretch="0.86",
    )

    sens_tex = []
    sens_order = ["A-Lumina", "AdamW", "C-AdamW", "Lion", "C-Lion"]
    for r in sorted(
        sens,
        key=lambda z: (
            sens_order.index(z["optimizer"]) if z["optimizer"] in sens_order else 99,
            z["lr"],
            z["beta"],
        ),
    ):
        sens_tex.append(
            [
                _tex_opt(r["optimizer"]),
                _fmt_lr_tex(r["lr"]),
                _fmt_tex(r["beta"], 2),
                _fmt_tex(r["final_loss"]),
                _fmt_tex(r["final_test_accuracy"]),
            ]
        )
    write_table(
        tables / "tab_sensitivity.tex",
        "Learning-rate and $\\beta$ sensitivity under equal grid cardinality.",
        "tab:sensitivity",
        ["Optimizer", "LR", "$\\beta$", "Rosenbrock loss", "Vision acc."],
        sens_tex,
        size="footnotesize",
        group_breaks=True,
    )

    ft_tex = []
    for opt in OPT_ORDER:
        s = summary["finetune"].get(opt, summarize([]))
        if s["n"]:
            ft_tex.append([_tex_opt(opt), str(s["n"]), _fmt_tex(s["mean"]), _fmt_tex(s["std"]), _fmt_tex(s["median"])])
    write_table(
        tables / "tab_finetune.tex",
        "Classifier-head fine-tuning case study after a shared AdamW pretrain.",
        "tab:finetune",
        ["Optimizer", "$n$", "Acc. mean", "Std", "Median"],
        ft_tex,
    )

    # Figures
    plot_method(figures / "fig_method.pdf", figures / "fig_method.png")

    syn_series = {}
    problem_for_curve = "rosenbrock" if any(r["problem"] == "rosenbrock" for r in syn) else (syn[0]["problem"] if syn else None)
    if problem_for_curve:
        for opt in OPT_ORDER:
            recs = [r for r in syn if r["problem"] == problem_for_curve and r["optimizer"] == opt and r.get("seed") == 0]
            if recs and recs[0].get("history"):
                syn_series[opt] = [(h["step"], h["loss"]) for h in recs[0]["history"]]
        plot_curves(
            figures / "fig_synthetic_loss.pdf",
            figures / "fig_synthetic_loss.png",
            syn_series,
            "Step",
            "Objective",
            f"CPU-verified {problem_for_curve} trajectories (seed 0)",
        )

    nlp_series = {}
    for opt in OPT_ORDER:
        recs = [r for r in nlp if r["optimizer"] == opt and r.get("seed") == 0]
        if recs and recs[0].get("history"):
            nlp_series[opt] = [(h["step"], h["train_loss"]) for h in recs[0]["history"]]
    if nlp_series:
        plot_curves(
            figures / "fig_nlp_loss.pdf",
            figures / "fig_nlp_loss.png",
            nlp_series,
            "Step",
            "Train loss",
            "CPU-verified character LM training loss (seed 0)",
        )

    vis_series = {}
    for opt in OPT_ORDER:
        recs = [r for r in vis if r["optimizer"] == opt and r.get("seed") == 0]
        if recs and recs[0].get("history"):
            pts = [(h["step"], h["test_accuracy"]) for h in recs[0]["history"] if "test_accuracy" in h]
            vis_series[opt] = pts
    if vis_series:
        plot_curves(
            figures / "fig_vision_acc.pdf",
            figures / "fig_vision_acc.png",
            vis_series,
            "Step",
            "Test accuracy",
            "CPU-verified vision test accuracy (seed 0)",
        )

    abl_labels = []
    abl_vals = []
    for variant in ABLATION_ORDER:
        s = summary["ablations"]["vision_accuracy"][variant]
        if s["n"]:
            abl_labels.append(VARIANT_LABELS.get(variant, variant))
            abl_vals.append(s["mean"])
    if abl_vals:
        plot_bars(
            figures / "fig_ablation_bars.pdf",
            figures / "fig_ablation_bars.png",
            abl_labels,
            abl_vals,
            "Vision test accuracy",
            "Ablation of A-Lumina components",
        )

    step_labels = []
    step_vals = []
    for opt in OPT_ORDER:
        s = summary["vision"].get(opt, {}).get("step_time", {})
        if s.get("n"):
            step_labels.append(opt)
            step_vals.append(s["mean"])
    if step_vals:
        plot_bars(
            figures / "fig_step_time.pdf",
            figures / "fig_step_time.png",
            step_labels,
            step_vals,
            "Mean step time (s)",
            "CPU-verified vision step time",
        )

    pareto_pts = []
    for opt in OPT_ORDER:
        v = summary["vision"].get(opt, {})
        if v.get("accuracy", {}).get("n") and v.get("state_bytes", {}).get("n"):
            pareto_pts.append((opt, v["state_bytes"]["mean"], v["accuracy"]["mean"]))
    if pareto_pts:
        plot_pareto(figures / "fig_pareto_memory_accuracy.pdf", figures / "fig_pareto_memory_accuracy.png", pareto_pts)

    grids = {}
    for name in ["A-Lumina", "AdamW", "C-AdamW", "Lion", "C-Lion"]:
        cells = [r for r in sens if r["optimizer"] == name]
        if not cells:
            continue
        lrs = sorted({r["lr"] for r in cells})
        betas = sorted({r["beta"] for r in cells})
        mat = np.full((len(lrs), len(betas)), np.nan)
        for r in cells:
            i = lrs.index(r["lr"])
            j = betas.index(r["beta"])
            mat[i, j] = r["final_test_accuracy"]
        grids[name] = (mat, lrs, betas)
    if grids:
        plot_heatmap(
            figures / "fig_sensitivity_heatmaps.pdf",
            figures / "fig_sensitivity_heatmaps.png",
            grids,
            "Vision accuracy sensitivity (equal grid cardinality)",
        )

    # numbers.tex macros for manuscript prose
    def gmean(block, opt, key=None):
        if key is None:
            return block.get(opt, {}).get("mean")
        return block.get(opt, {}).get(key, {}).get("mean")

    macros = {
        "IntegrityRatio": integrity.get("memory", {}).get("ratio"),
        "IntegrityAluminaBytes": integrity.get("memory", {}).get("alumina_state_bytes"),
        "IntegrityAdamWBytes": integrity.get("memory", {}).get("adamw_state_bytes"),
        "IntegrityParamBytes": integrity.get("memory", {}).get("param_bytes"),
        "CpuModel": env.get("cpu_model", "unknown"),
        "RamGB": env.get("ram_total_gb"),
        "TorchVersion": env.get("torch_version", "unknown"),
        "ThreadCount": env.get("thread_count"),
        "HonestyLabel": env.get("honesty_label", "CPU-Verified Local Benchmarks"),
        "AluminaVisionAcc": gmean(summary["vision"], "A-Lumina", "accuracy"),
        "AdamWVisionAcc": gmean(summary["vision"], "AdamW", "accuracy"),
        "CAdamWVisionAcc": gmean(summary["vision"], "C-AdamW", "accuracy"),
        "LionVisionAcc": gmean(summary["vision"], "Lion", "accuracy"),
        "CLionVisionAcc": gmean(summary["vision"], "C-Lion", "accuracy"),
        "AdafactorVisionAcc": gmean(summary["vision"], "Adafactor", "accuracy"),
        "SGDVisionAcc": gmean(summary["vision"], "SGD+Momentum", "accuracy"),
        "AluminaNLPPerp": gmean(summary["nlp"], "A-Lumina", "perplexity"),
        "AdamWNLPPerp": gmean(summary["nlp"], "AdamW", "perplexity"),
        "CAdamWNLPPerp": gmean(summary["nlp"], "C-AdamW", "perplexity"),
        "LionNLPPerp": gmean(summary["nlp"], "Lion", "perplexity"),
        "CLionNLPPerp": gmean(summary["nlp"], "C-Lion", "perplexity"),
        "AluminaRosen": summary["synthetic"].get("rosenbrock", {}).get("A-Lumina", {}).get("mean"),
        "AdamWRosen": summary["synthetic"].get("rosenbrock", {}).get("AdamW", {}).get("mean"),
        "CAdamWRosen": summary["synthetic"].get("rosenbrock", {}).get("C-AdamW", {}).get("mean"),
        "LionRosen": summary["synthetic"].get("rosenbrock", {}).get("Lion", {}).get("mean"),
        "CLionRosen": summary["synthetic"].get("rosenbrock", {}).get("C-Lion", {}).get("mean"),
        "AluminaVisionN": summary["vision"].get("A-Lumina", {}).get("accuracy", {}).get("n"),
        "AluminaVisionStd": summary["vision"].get("A-Lumina", {}).get("accuracy", {}).get("std"),
        "AdamWVisionStd": summary["vision"].get("AdamW", {}).get("accuracy", {}).get("std"),
        "AluminaStateBytes": summary["vision"].get("A-Lumina", {}).get("state_bytes", {}).get("mean"),
        "AdamWStateBytes": summary["vision"].get("AdamW", {}).get("state_bytes", {}).get("mean"),
        "AluminaNLPN": summary["nlp"].get("A-Lumina", {}).get("perplexity", {}).get("n"),
        "AluminaFinetuneAcc": summary["finetune"].get("A-Lumina", {}).get("mean"),
        "AdamWFinetuneAcc": summary["finetune"].get("AdamW", {}).get("mean"),
        "SparseAlumina": summary["synthetic"].get("sparse_quadratic", {}).get("A-Lumina", {}).get("mean"),
        "SparseAdamW": summary["synthetic"].get("sparse_quadratic", {}).get("AdamW", {}).get("mean"),
        "NoisyAlumina": summary["synthetic"].get("noisy_quadratic", {}).get("A-Lumina", {}).get("mean"),
        "NoisyAdamW": summary["synthetic"].get("noisy_quadratic", {}).get("AdamW", {}).get("mean"),
        "AblNoRMSVision": summary["ablations"]["vision_accuracy"].get("w/o-rms-gate", {}).get("mean"),
        "AblNoMaskVision": summary["ablations"]["vision_accuracy"].get("w/o-agreement-mask", {}).get("mean"),
        "AblNoCWDVision": summary["ablations"]["vision_accuracy"].get("w/o-cautious-wd", {}).get("mean"),
        "AblLuminaOneVision": summary["ablations"]["vision_accuracy"].get("Lumina-1", {}).get("mean"),
        "WinsVsAdamW": wtl.get("AdamW", {}).get("wins"),
        "TiesVsAdamW": wtl.get("AdamW", {}).get("ties"),
        "LossesVsAdamW": wtl.get("AdamW", {}).get("losses"),
        "WinsVsLion": wtl.get("Lion", {}).get("wins"),
        "TiesVsLion": wtl.get("Lion", {}).get("ties"),
        "LossesVsLion": wtl.get("Lion", {}).get("losses"),
        "WinsVsCAdamW": wtl.get("C-AdamW", {}).get("wins"),
        "TiesVsCAdamW": wtl.get("C-AdamW", {}).get("ties"),
        "LossesVsCAdamW": wtl.get("C-AdamW", {}).get("losses"),
        "WinsVsCLion": wtl.get("C-Lion", {}).get("wins"),
        "TiesVsCLion": wtl.get("C-Lion", {}).get("ties"),
        "LossesVsCLion": wtl.get("C-Lion", {}).get("losses"),
    }

    # Representative p-values
    def find_p(metric, baseline, problem=None):
        for cmp in comparisons:
            if cmp["metric"] == metric and cmp["baseline"] == baseline:
                if problem is None or cmp.get("filters", {}).get("problem") == problem:
                    return cmp.get("t_pvalue_holm"), cmp.get("t_pvalue"), cmp.get("wilcoxon_pvalue")
        return None, None, None

    for metric, base, problem, prefix in [
        ("final_test_accuracy", "AdamW", None, "PVisionAdamW"),
        ("final_test_accuracy", "C-AdamW", None, "PVisionCAdamW"),
        ("final_val_perplexity", "AdamW", None, "PNLPAdamW"),
        ("final_val_perplexity", "C-AdamW", None, "PNLPCAdamW"),
        ("final_loss", "AdamW", "rosenbrock", "PRosenAdamW"),
        ("final_loss", "C-AdamW", "rosenbrock", "PRosenCAdamW"),
    ]:
        holm_p, raw_p, wil_p = find_p(metric, base, problem)
        macros[prefix + "Holm"] = holm_p
        macros[prefix + "T"] = raw_p
        macros[prefix + "W"] = wil_p

    lines = ["% Auto-generated macros from results/stats_summary.json"]
    for k, v in macros.items():
        if v is None:
            continue
        if isinstance(v, str):
            lines.append(f"\\newcommand{{\\{k}}}{{{v}}}")
        elif isinstance(v, float):
            if abs(v - round(v)) < 1e-9 and abs(v) >= 1:
                lines.append(f"\\newcommand{{\\{k}}}{{{int(round(v))}}}")
            else:
                lines.append(f"\\newcommand{{\\{k}}}{{{_fmt(v, 6)}}}")
        else:
            lines.append(f"\\newcommand{{\\{k}}}{{{v}}}")
    (generated / "numbers.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Wrote {results / 'stats_summary.json'}")
    print(f"Wrote tables, figures, and {generated / 'numbers.tex'}")


if __name__ == "__main__":
    main()
