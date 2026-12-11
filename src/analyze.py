"""Decision analysis: paper Sec. III-D (scores, regret, selection error, crossover) and Sec. IV-B.

Decision unit = (fold, seed). For each unit and budget n:
  R(m,n)   = mean BA over label draws at the real target t (benchmark "Real")
  S_b(m,n) = mean BA over held-out units of benchmark b and label draws
  m_hat_b  = argmax_m S_b, m_star = argmax_m R, regret = R(m_star) - R(m_hat_b)
The fixed rule always picks Fine-tune. Reported over the 12 (fold, seed) units:
regret averaged over folds per training run, then mean ± std over the 3 runs (DomainBed §5.1),
E = share of units with regret > delta (delta = 0.5, 1, 2), top-1 match rate, mean Kendall tau.
Crossover n*: smallest n with max(Local NCM, Local Head) > Global, per fold on seed-averaged scores.
Usage: python src/analyze.py results/fedisic  -> writes results/fedisic/summary.md and decisions.csv
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import kendalltau

METHODS = ["Global", "Fine-tune", "Global+kNN", "Local NCM", "Local Head"]
LOCAL = ["Local NCM", "Local Head"]
DELTAS = [0.5, 1.0, 2.0]


REPORTED = ("Real",)  # plus every Dirichlet_*


def load(res: Path) -> pd.DataFrame:
    files = sorted(res.glob("*/*.csv"))
    df = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    keep = df["benchmark"].isin(REPORTED) | df["benchmark"].str.startswith("Dirichlet")
    return df[keep].reset_index(drop=True)


def score_tables(df):
    """Mean BA per (fold, seed, benchmark, n, method)."""
    return df.groupby(["fold", "seed", "benchmark", "n", "method"])["BA"].mean().unstack("method")


def decisions(tab):
    rows = []
    real = tab.xs("Real", level="benchmark")
    benches = [b for b in tab.index.get_level_values("benchmark").unique() if b != "Real"] + ["FixedRule"]
    for (fold, seed, n), r in real.iterrows():
        if n == 0:
            continue
        r = r[METHODS]
        m_star = r.idxmax()
        for b in benches:
            if b == "FixedRule":
                m_hat, tau = "Fine-tune", np.nan
            else:
                key = (fold, seed, b, n)
                if key not in tab.index:
                    continue
                s = tab.loc[key][METHODS]
                if s.isna().any():
                    continue
                m_hat = s.idxmax()
                tau = kendalltau(s.values, r.values).statistic
            rows.append(dict(fold=fold, seed=seed, benchmark=b, n=n, m_star=m_star, m_hat=m_hat,
                             regret=r[m_star] - r[m_hat], match=m_hat == m_star, tau=tau))
    return pd.DataFrame(rows)


def crossover(tab):
    rows = []
    mean = tab.groupby(["fold", "benchmark", "n"]).mean()
    for (fold, b), g in mean.groupby(level=["fold", "benchmark"]):
        g = g.droplevel(["fold", "benchmark"]).drop(index=0, errors="ignore")
        hit = g.index[(g[LOCAL].max(axis=1) > g["Global"]).to_numpy()]
        rows.append(dict(fold=fold, benchmark=b, n_star=int(hit.min()) if len(hit) else np.inf))
    cx = pd.DataFrame(rows).pivot(index="benchmark", columns="fold", values="n_star")
    return cx


def fmt_n(v):
    return ">512" if np.isinf(v) else str(int(v))


def main():
    res = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parent.parent / "results" / "fedisic"
    df = load(res)
    tab = score_tables(df)
    dec = decisions(tab)
    dec.to_csv(res / "decisions.csv", index=False)

    lines = ["# Decision results", "",
             f"Folds: {sorted(df['fold'].unique())}; seeds: {sorted(int(s) for s in df['seed'].unique())}; "
             f"draws: {df['draw'].max() + 1}; rows: {len(df)}", ""]
    lines += ["## Regret (BA points): mean over folds, then mean ± std over 3 training runs (DomainBed); E, top-1 over the 12 results", "",
              "| benchmark | n | regret | E(δ=0.5) | E(δ=1) | E(δ=2) | top-1 match | Kendall τ | units |",
              "|---|---|---|---|---|---|---|---|---|"]
    for (b, n), d in dec.groupby(["benchmark", "n"]):
        e = [f"{(d['regret'] > x).mean():.2f}" for x in DELTAS]
        tau = "" if d["tau"].isna().all() else f"{d['tau'].mean():.2f}"
        per_run = d.groupby("seed")["regret"].mean()  # DomainBed: average over test domains (folds) first
        lines.append(f"| {b} | {n} | {per_run.mean():.2f} ± {per_run.std(ddof=1):.2f} | {' | '.join(e)} | "
                     f"{d['match'].mean():.2f} | {tau} | {len(d)} |")

    cx = crossover(tab)
    lines += ["", "## Crossover n* (smallest n where a local strategy beats Global), seed-averaged", "",
              "| benchmark | " + " | ".join(cx.columns) + " |", "|---" * (len(cx.columns) + 1) + "|"]
    for b, r in cx.iterrows():
        lines.append(f"| {b} | " + " | ".join(fmt_n(v) for v in r) + " |")

    real = tab.xs("Real", level="benchmark").groupby(["fold", "n"]).mean()
    lines += ["", "## Real target scores R(m, n), seed-averaged BA", "", real.round(1).to_markdown()]
    (res / "summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
