#!/usr/bin/env python3
"""Full statistical analysis for TwinEdgeRL.

Every pairwise comparison between methods is computed, and a single
Holm-Bonferroni ladder is applied over the whole declared family (C(k,2)
comparisons for k methods), not over a subset.

Points worth knowing when reading the output:

  * exact two-sided Wilcoxon signed-rank at n = 15 bottoms out at
    2/2^15 = 6.10e-5, so after Holm over m comparisons the smallest attainable
    adjusted p-value is m-dependent (e.g. 3.36e-3 for m = 55). Wilcoxon
    p-values that sit at this exact floor are flagged.
  * t = d*sqrt(n) holds exactly for paired t-tests, so t-statistics and effect
    sizes are mutually consistent by construction.
  * improvements use the ratio-of-means estimator, (mean_a - mean_b)/|mean_b|,
    which is the quantity a reader can reproduce from the reported means
    (mean-of-per-seed-ratios can differ noticeably).

Output: the seed x method matrix, every pairwise comparison with exact
statistics, per-method summaries with bootstrap CIs, and a Markdown report.

Usage:
  python -m src.statistics_suite [--root PATH] [--run scientific]
                                 [--out results/<run>/statistics]
"""
from __future__ import annotations

import argparse
import json
from itertools import combinations
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
from scipy import stats

BOOT = 5000
RNG_SEED = 2026


# ── estimators ─────────────────────────────────────────────────────────────
def improvement_pct(a: np.ndarray, b: np.ndarray) -> float:
    """Ratio-of-means improvement of `a` over `b`, in percent.

    Chosen over mean-of-ratios because it is what a reader reproduces from the
    means printed in the results table. Declared once and used everywhere.
    """
    mb = np.mean(b)
    if mb == 0:
        return float("nan")
    return float((np.mean(a) - mb) / abs(mb) * 100.0)


def paired_cohens_d(a: np.ndarray, b: np.ndarray) -> float:
    d = np.asarray(a) - np.asarray(b)
    sd = np.std(d, ddof=1)
    return 0.0 if sd == 0 else float(np.mean(d) / sd)


def holm(pvals: List[float]) -> List[float]:
    """Holm-Bonferroni step-down adjusted p-values over the whole family."""
    m = len(pvals)
    if m == 0:
        return []
    order = np.argsort(pvals)
    adj = np.zeros(m)
    running = 0.0
    for rank, idx in enumerate(order):
        running = max(running, pvals[idx] * (m - rank))
        adj[idx] = min(1.0, running)
    return adj.tolist()


def bootstrap_ci(fn, a: np.ndarray, b: np.ndarray,
                 n_boot: int = BOOT, alpha: float = 0.05) -> Dict[str, float]:
    rng = np.random.default_rng(RNG_SEED)
    idx = np.arange(len(a))
    vals = [fn(a[s], b[s]) for s in (rng.choice(idx, len(idx), replace=True)
                                     for _ in range(n_boot))]
    vals = np.asarray(vals, dtype=float)
    vals = vals[np.isfinite(vals)]
    if vals.size == 0:
        return {"ci_low": float("nan"), "ci_high": float("nan")}
    return {"ci_low": float(np.quantile(vals, alpha / 2)),
            "ci_high": float(np.quantile(vals, 1 - alpha / 2))}


def wilcoxon_exact_floor(n: int) -> float:
    """Smallest attainable two-sided exact signed-rank p at sample size n."""
    return 2.0 / (2.0 ** n) if n > 0 else float("nan")


# ── data ───────────────────────────────────────────────────────────────────
def load_seed_matrix(res: Path, metric: str = "mean_reward") -> pd.DataFrame:
    """seed x method matrix, folding in any separately-run baselines."""
    sl = pd.read_csv(res / "scientific_seed_level_metrics.csv")
    mat = sl.pivot_table(index="seed", columns="method", values=metric)

    for extra in sorted(res.glob("*_15seeds.json")):
        name = extra.stem.replace("_15seeds", "")
        if name in mat.columns:
            continue
        data = json.loads(extra.read_text())
        col = {}
        for seed_str, bundle in data.items():
            r = bundle.get(name, {})
            ep = r.get("episode_rewards", [])
            if ep:
                col[int(seed_str)] = float(np.mean(ep))
        if col:
            mat[name] = pd.Series(col)
    return mat.sort_index(axis=1)


# ── analysis ───────────────────────────────────────────────────────────────
def pairwise_ladder(mat: pd.DataFrame) -> pd.DataFrame:
    """Every pairwise comparison, with one Holm ladder over the whole family."""
    methods = list(mat.columns)
    rows = []
    for m1, m2 in combinations(methods, 2):
        sub = mat[[m1, m2]].dropna()
        a, b = sub[m1].to_numpy(), sub[m2].to_numpy()
        n = len(a)
        if n < 3:
            continue
        d = a - b
        t_stat, t_p = stats.ttest_rel(a, b)
        if np.allclose(d, 0.0):
            w_stat, w_p = 0.0, 1.0
        else:
            w_stat, w_p = stats.wilcoxon(d)
        rows.append({
            "method_a": m1, "method_b": m2, "n": n,
            "mean_a": float(np.mean(a)), "mean_b": float(np.mean(b)),
            "mean_diff": float(np.mean(d)),
            "sd_diff": float(np.std(d, ddof=1)),
            "improvement_pct_ratio_of_means": improvement_pct(a, b),
            "cohens_d_paired": paired_cohens_d(a, b),
            "t_stat": float(t_stat), "t_df": n - 1, "t_p_raw": float(t_p),
            "wilcoxon_stat": float(w_stat), "wilcoxon_p_raw": float(w_p),
            "wilcoxon_at_exact_floor": bool(
                np.isclose(w_p, wilcoxon_exact_floor(n), rtol=1e-6)),
        })

    df = pd.DataFrame(rows)
    if df.empty:
        import warnings
        warnings.warn(
            f"No pairwise comparison had at least 3 paired seeds "
            f"({len(methods)} methods, {len(mat)} seeds). The Holm ladder is "
            f"empty - the study needs more seeds before any claim can be tested.",
            RuntimeWarning, stacklevel=2)
        return df

    # ONE Holm ladder over the declared family of C(K,2) comparisons
    df["t_p_holm"] = holm(df["t_p_raw"].tolist())
    df["wilcoxon_p_holm"] = holm(df["wilcoxon_p_raw"].tolist())
    df["family_size"] = len(df)

    lo_md, hi_md, lo_d, hi_d = [], [], [], []
    for _, r in df.iterrows():
        sub = mat[[r["method_a"], r["method_b"]]].dropna()
        a, b = sub.iloc[:, 0].to_numpy(), sub.iloc[:, 1].to_numpy()
        c1 = bootstrap_ci(lambda x, y: float(np.mean(x - y)), a, b)
        c2 = bootstrap_ci(paired_cohens_d, a, b)
        lo_md.append(c1["ci_low"]); hi_md.append(c1["ci_high"])
        lo_d.append(c2["ci_low"]); hi_d.append(c2["ci_high"])
    df["mean_diff_ci_low"], df["mean_diff_ci_high"] = lo_md, hi_md
    df["cohens_d_ci_low"], df["cohens_d_ci_high"] = lo_d, hi_d

    df["significant_holm_t"] = df["t_p_holm"] < 0.05
    df["significant_holm_w"] = df["wilcoxon_p_holm"] < 0.05
    return df.sort_values("t_p_raw").reset_index(drop=True)


def method_summary(mat: pd.DataFrame) -> pd.DataFrame:
    rows = []
    rng = np.random.default_rng(RNG_SEED)
    for m in mat.columns:
        v = mat[m].dropna().to_numpy()
        if v.size == 0:
            continue
        boots = [float(np.mean(rng.choice(v, len(v), replace=True))) for _ in range(BOOT)]
        rows.append({
            "method": m, "n_seeds": len(v),
            "mean": float(np.mean(v)),
            "sd": float(np.std(v, ddof=1)) if len(v) > 1 else 0.0,
            "cv": float(np.std(v, ddof=1) / abs(np.mean(v))) if len(v) > 1 and np.mean(v) else np.nan,
            "min": float(np.min(v)), "max": float(np.max(v)),
            "ci_low": float(np.quantile(boots, 0.025)),
            "ci_high": float(np.quantile(boots, 0.975)),
        })
    return pd.DataFrame(rows).sort_values("mean", ascending=False).reset_index(drop=True)


def write_report(mat, ladder, summary, out: Path, focus: str = "twin_full") -> None:
    n = int(mat.notna().sum().max())
    floor = wilcoxon_exact_floor(n)
    fam = len(ladder)

    L = ["# Statistical Analysis (revised)", "",
         f"- Methods: {len(mat.columns)}  |  Seeds: {n}  |  "
         f"Family: all C({len(mat.columns)},2) = {fam} pairwise comparisons", 
         f"- Correction: Holm-Bonferroni over the full family of {fam}",
         "- Improvement estimator: ratio-of-means, "
         "(mean_a - mean_b)/|mean_b|, used throughout",
         f"- Exact two-sided Wilcoxon floor at n={n}: {floor:.3e}; "
         f"after Holm over {fam}: {floor*fam:.3e}",
         "",
         "## Attainable significance",
         "",
         f"No Wilcoxon p-value in this design can fall below {floor*fam:.2e} once "
         f"Holm is applied over {fam} comparisons. Reporting `p < 0.001` for the "
         "Wilcoxon column is therefore impossible at this family size and must be "
         f"replaced by the exact value ({floor*fam:.2e}) or by the t-test column.",
         "", "## Method ranking", ""]
    L.append("| Rank | Method | Mean | SD | CV | 95% CI |")
    L.append("|---:|---|---:|---:|---:|---|")
    for i, r in summary.iterrows():
        L.append(f"| {i+1} | {r['method']} | {r['mean']:,.0f} | {r['sd']:,.0f} | "
                 f"{r['cv']:.4f} | [{r['ci_low']:,.0f}; {r['ci_high']:,.0f}] |")

    if focus in mat.columns and not ladder.empty:
        L += ["", f"## {focus} versus every other method", "",
              "| Comparison | Δ mean | 95% CI | Impr. (%) | d | t | p_t (Holm) | p_W (Holm) | Sig. |",
              "|---|---:|---|---:|---:|---:|---:|---:|:--:|"]
        sub = ladder[(ladder.method_a == focus) | (ladder.method_b == focus)]
        for _, r in sub.iterrows():
            flip = r["method_b"] == focus
            other = r["method_a"] if flip else r["method_b"]
            md = -r["mean_diff"] if flip else r["mean_diff"]
            d = -r["cohens_d_paired"] if flip else r["cohens_d_paired"]
            tstat = -r["t_stat"] if flip else r["t_stat"]
            imp = (improvement_pct(mat[focus].dropna().to_numpy(),
                                   mat[other].dropna().to_numpy()))
            lo, hi = ((-r["mean_diff_ci_high"], -r["mean_diff_ci_low"]) if flip
                      else (r["mean_diff_ci_low"], r["mean_diff_ci_high"]))
            sig = "yes" if r["significant_holm_t"] else "no"
            L.append(f"| vs {other} | {md:+,.0f} | [{lo:+,.0f}; {hi:+,.0f}] | {imp:+.2f} | "
                     f"{d:+.2f} | {tstat:+.2f} | {r['t_p_holm']:.3g} | "
                     f"{r['wilcoxon_p_holm']:.3g} | {sig} |")

    L += ["", "## Files", "",
          "- `stats_seed_matrix.csv` — the seed x method reward matrix",
          f"- `stats_pairwise_full.csv` — all {fam} comparisons with exact statistics",
          "- `stats_method_summary.csv` — per-method means, SD, CV, bootstrap CIs"]
    (out / "STATISTICS_REPORT.md").write_text("\n".join(L), encoding="utf-8")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default=".")
    ap.add_argument("--run", default="scientific")
    ap.add_argument("--out", default=None)
    ap.add_argument("--focus", default="twin_full")
    args = ap.parse_args()

    root = Path(args.root).resolve()
    res = root / "results" / args.run
    out = Path(args.out) if args.out else res / "statistics"
    out.mkdir(parents=True, exist_ok=True)

    mat = load_seed_matrix(res)
    ladder = pairwise_ladder(mat)
    summary = method_summary(mat)

    mat.to_csv(out / "stats_seed_matrix.csv")
    ladder.to_csv(out / "stats_pairwise_full.csv", index=False)
    summary.to_csv(out / "stats_method_summary.csv", index=False)
    write_report(mat, ladder, summary, out, focus=args.focus)

    n = int(mat.notna().sum().max())
    print(f"Methods {len(mat.columns)}  Seeds {n}  Family {len(ladder)} comparisons")
    print(f"Wilcoxon exact floor {wilcoxon_exact_floor(n):.3e} -> "
          f"after Holm x{len(ladder)}: {wilcoxon_exact_floor(n)*len(ladder):.3e}")
    print(f"[OK] {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
