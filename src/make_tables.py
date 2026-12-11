"""Paper tables (Tables III-V) and Fig. 3 (benchmark score against real score) from a results directory.

Run src/analyze.py first: this script reads <results_dir>/decisions.csv and summary.md.
Usage: python src/make_tables.py results/fedisic results/fedisic/paper
Writes <out_dir>/tables.tex (tab:main, tab:crossover) and <out_dir>/scatter_sb_r.pdf/.png.
Regret: mean over folds per training run, then mean ± std over runs (DomainBed). E, top-1: proportions over the
12 results (4 folds x 3 runs). tau: mean over the 12 results.
"""
import re
import sys
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

res, out = Path(sys.argv[1]), Path(sys.argv[2])
out.mkdir(parents=True, exist_ok=True)
dec = pd.read_csv(res / "decisions.csv")
BUDGETS = [8, 16, 32, 64, 128, 256, 512]
FOLDS = ["Barcelona", "Vienna", "Queensland", "New_York"]


def sel(b, n):
    return dec[(dec.benchmark == b) & (dec.n == n)]


def ms(d):
    r = d.groupby("seed")["regret"].mean()
    return f"{r.mean():.2f} $\\pm$ {r.std(ddof=1):.2f}"


def bold_if(txt, cond):
    return f"\\textbf{{{txt}}}" if cond else txt


def run_mean(d):
    return d.groupby("seed")["regret"].mean().mean()


rows, abl = [], []
for n in BUDGETS:
    a, f = sel("Dirichlet_1", n), sel("FixedRule", n)
    ra, rf = round(run_mean(a), 2), round(run_mean(f), 2)
    ea, ef = round((a.regret > 1).mean(), 2), round((f.regret > 1).mean(), 2)
    rows.append(f"{n} & {bold_if(ms(a), ra <= rf)} & {ea:.2f} & {a.match.mean():.2f} & "
                f"{a.tau.mean():.2f} & {bold_if(ms(f), rf <= ra)} & {ef:.2f} \\\\")
    vals = [round(run_mean(sel(f"Dirichlet_{x}", n)), 2) for x in ("0.1", "0.5", "1", "100")]
    best = min(vals)
    al = [bold_if(f"{v:.2f}", v == best) for v in vals]
    e = [f"{(a.regret > x).mean():.2f}" for x in (0.5, 1, 2)]
    abl.append(f"{n} & {' & '.join(al)} & {' & '.join(e)} \\\\")

main = r"""\begin{table}[!htb]
\caption{Selection results per label budget $n$. $\rho$: regret in balanced-accuracy points, averaged over the
four folds, mean $\pm$ standard deviation over three training runs. $E$: share of the 12 results with $\rho > 1$.
Top-1: share with $\hat m_b(n) = m^\star(n)$. $\tau$: mean Kendall rank correlation. Bold: lower regret of the two
rules.}
\label{tab:main}
\centering
\footnotesize
\setlength{\tabcolsep}{2.5pt}
\begin{tabular}{r cccc cc}
\toprule
 & \multicolumn{4}{c}{Dirichlet ($\alpha = 1.0$)} & \multicolumn{2}{c}{Fixed rule} \\
\cmidrule(lr){2-5}\cmidrule(lr){6-7}
$n$ & $\rho$ & $E$ & top-1 & $\tau$ & $\rho$ & $E$ \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}
\end{table}
"""

ablation = r"""\begin{table}[!htb]
\caption{Ablation. Left: mean regret $\rho$ of the Dirichlet benchmark for each $\alpha$. Right: selection error
$E_\delta$ (share of the 12 results with $\rho > \delta$) of the Dirichlet benchmark with $\alpha = 1.0$. Bold: lowest
regret per row.}
\label{tab:ablation}
\centering
\footnotesize
\setlength{\tabcolsep}{3.5pt}
\begin{tabular}{r cccc ccc}
\toprule
 & \multicolumn{4}{c}{$\rho$ for $\alpha =$} & \multicolumn{3}{c}{$E_\delta$ for $\delta =$} \\
\cmidrule(lr){2-5}\cmidrule(lr){6-8}
$n$ & 0.1 & 0.5 & 1.0 & 100 & 0.5 & 1 & 2 \\
\midrule
""" + "\n".join(abl) + r"""
\bottomrule
\end{tabular}
\end{table}
"""

# crossover per fold (seed-averaged scores), from summary.md, plus regret at n = 512 per fold
cx = {}
for line in (res / "summary.md").read_text().split("\n"):
    m = re.match(r"\| (Dirichlet_[\d.]+|Real) \| (.+) \|$", line)
    if m:
        vals = [v.strip() for v in m.group(2).split("|")]
        if len(vals) == 4:
            cx[m.group(1)] = dict(zip(["Barcelona", "New_York", "Queensland", "Vienna"], vals))
name = {"Dirichlet_1": r"$\alpha=1.0$", "Dirichlet_0.1": r"$\alpha=0.1$",
        "Dirichlet_0.5": r"$\alpha=0.5$", "Dirichlet_100": r"$\alpha=100$",
        "Real": r"Target ($n^\star_R$)"}
fx = lambda s: s.replace(">512", "$>512$")  # noqa: E731
lines = []
for k in ["Dirichlet_1", "Dirichlet_0.1", "Dirichlet_0.5", "Dirichlet_100", "Real"]:
    if k == "Real":
        lines.append(r"\midrule")
    lines.append(name[k] + " & " + " & ".join(fx(cx[k][f]) for f in FOLDS) + r" \\")
r512 = sel("Dirichlet_1", 512).groupby("fold")["regret"].mean()
lines.append(r"\midrule")
lines.append(r"$\rho$ at $n = 512$, $\alpha=1.0$ & " + " & ".join(f"{r512[f]:.2f}" for f in FOLDS) + r" \\")
cross = r"""\begin{table}[!htb]
\caption{Crossover budget per target institution: the smallest $n$ at which a local strategy beats Global on the
Dirichlet benchmark (rows $\alpha$) and at the target ($n^\star_R$), averaged over training runs. Last row: regret
of the Dirichlet benchmark at $n = 512$.}
\label{tab:crossover}
\centering
\footnotesize
\setlength{\tabcolsep}{4pt}
\setlength{\tabcolsep}{3pt}
\begin{tabular}{lcccc}
\toprule
 & Barcelona & Vienna & Queensland & New York \\
\midrule
""" + "\n".join(lines) + r"""
\bottomrule
\end{tabular}
\end{table}
"""
(out / "tables.tex").write_text(main + "\n" + cross + "\n" + ablation)

# scatter S_b vs R (Dirichlet alpha=1), seed-averaged per fold, n, strategy
df = pd.concat([pd.read_csv(f) for f in sorted(res.glob("*/*.csv"))])
df = df[df.n > 0]
S = df[df.benchmark == "Dirichlet_1"].groupby(["fold", "n", "method"])["BA"].mean()
R = df[df.benchmark == "Real"].groupby(["fold", "n", "method"])["BA"].mean()
j = pd.concat([S.rename("S"), R.rename("R")], axis=1).dropna().reset_index()
plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
                     "font.size": 8, "axes.linewidth": 0.6, "mathtext.fontset": "stix"})
cols = {"Global": "#3A5DAE", "Fine-tune": "#C0692B", "Global+kNN": "#4A8A3C", "Local NCM": "#7A3FA3",
        "Local Head": "#1F7A80"}
lab = {"Local Head": "Local head", "Global+kNN": "Global + kNN"}
fig, ax = plt.subplots(figsize=(3.45, 3.0))
for m, c in cols.items():
    x = j[j.method == m]
    ax.scatter(x.S, x.R, s=10 + np.log2(x.n) * 3, c=c, alpha=0.85, edgecolors="white", linewidths=0.3,
               label=lab.get(m, m))
lo, hi = 10, 70
ax.plot([lo, hi], [lo, hi], "k--", lw=0.7)
ax.set_xlim(lo, hi)
ax.set_ylim(lo, hi)
ax.set_xlabel(r"Benchmark score $S_b(m,n)$ (BA, %)")
ax.set_ylabel(r"Real score $R(m,n)$ (BA, %)")
ax.legend(frameon=False, fontsize=6.5, loc="upper left", handletextpad=0.2, borderaxespad=0.2)
fig.tight_layout()
fig.savefig(out / "scatter_sb_r.pdf", metadata={"CreationDate": None})  # no timestamp: identical file on re-run
fig.savefig(out / "scatter_sb_r.png", dpi=200)
gap = {m: round((j[j.method == m].S - j[j.method == m].R).mean(), 1) for m in cols}
print("mean S-R per strategy:", gap)
print("regret at 512 per fold:", r512.round(2).to_dict())
