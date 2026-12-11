"""Check that the FedAvg linear head is not underfit before trusting any regret number (paper Sec. IV-A).

For each target institution, the FedAvg head is compared with a centralized logistic-regression probe on the same
frozen features, on two test sets: the target institution (head trained on the real source clients) and a held-out
Dirichlet client (head trained on the other 9 clients, K = 10, alpha = 1). Five FedAvg settings are tried, from the
first exploration setting (25 rounds, lr 0.05) to 200 rounds x 5 local epochs. Class weights are the engine's
per-client weights, as in the exploration notebook. The run used 100 rounds, lr chosen from {0.05, 0.5, 2.0}, 2 local
epochs (configs/fedisic.yaml), which is close to the 200-round plateau.

Usage: python scripts/diagnose_fedavg.py   (a few minutes on a laptop CPU; needs cache/features.npz)
Output: results/fedisic/diagnosis/fedavg_diagnosis.md (balanced accuracy, %)
"""
import sys
import time
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
import engine as E  # noqa: E402

INST = {0: "Barcelona", 1: "Vienna", 2: "Vienna", 3: "Queensland", 4: "New_York", 5: "Vienna"}
FOLDS = ["Barcelona", "Vienna", "Queensland", "New_York"]
SETTINGS = [(25, 0.05, 2), (25, 0.5, 2), (100, 0.5, 2), (100, 2.0, 2), (200, 2.0, 5)]  # rounds, lr, local epochs


def ba(W, b, X, y):
    return 100 * balanced_accuracy_score(y, (X @ W.T + b).argmax(1))


def probe(X, y):
    return LogisticRegression(max_iter=3000, class_weight="balanced").fit(X, y)


def main():
    F = np.load(ROOT / "cache" / "features.npz")
    Xtr, ytr, ctr = F["X_train"], F["y_train"], F["c_train"]
    Xte, yte, cte = F["X_test"], F["y_test"], F["c_test"]
    itr = np.array([INST[c] for c in ctr])
    ite = np.array([INST[c] for c in cte])

    lr_all = probe(Xtr, ytr)
    central = 100 * balanced_accuracy_score(yte, lr_all.predict(Xte))
    print(f"centralized LR, all train -> all test: {central:.1f}", flush=True)

    head = "| fold | central LR | " + " | ".join(f"{r} rounds, lr {lr}, {ep} ep" for r, lr, ep in SETTINGS) + " |"
    rows = []
    for t in FOLDS:
        ms = itr != t
        Xs, ys = Xtr[ms], ytr[ms]
        Xt, yt = Xte[ite == t], yte[ite == t]
        real = [(Xtr[ctr == c], ytr[ctr == c]) for c in sorted(c for c in INST if INST[c] != t)]
        br = E.partition_dirichlet_k_branches(ys, K=10, alpha=1.0, min_branch_size=650, seed=42)
        _, _, Xq, yq = E.safe_stratified_split_80_20(Xs[br[0]], ys[br[0]], seed=1)
        dir9 = [(Xs[br[k]], ys[br[k]]) for k in range(1, 10)]
        p_t = probe(Xs, ys)
        p_d = probe(np.vstack([a for a, _ in dir9]), np.concatenate([b for _, b in dir9]))
        cells = [f"{ba(p_t.coef_, p_t.intercept_, Xt, yt):.1f} / {ba(p_d.coef_, p_d.intercept_, Xq, yq):.1f}"]
        for rounds, lr, ep in SETTINGS:
            t0 = time.time()
            Wr, brr = E.train_fedavg_linear_head(real, rounds=rounds, lr=lr, local_epochs=ep)
            Wd, bd = E.train_fedavg_linear_head(dir9, rounds=rounds, lr=lr, local_epochs=ep)
            cells.append(f"{ba(Wr, brr, Xt, yt):.1f} / {ba(Wd, bd, Xq, yq):.1f}")
            print(f"[{t}] rounds={rounds} lr={lr} ep={ep}: {cells[-1]} ({time.time() - t0:.0f}s)", flush=True)
        rows.append(f"| {t} | " + " | ".join(cells) + " |")

    out = ROOT / "results" / "fedisic" / "diagnosis"
    out.mkdir(parents=True, exist_ok=True)
    text = "\n".join([
        "# FedAvg head diagnosis",
        "",
        "Balanced accuracy (%) as `target institution / held-out Dirichlet client` (K = 10, alpha = 1).",
        f"Centralized logistic regression, all train -> all test: {central:.1f}.",
        "",
        head,
        "|---" * (len(SETTINGS) + 2) + "|",
        *rows,
        "",
    ])
    (out / "fedavg_diagnosis.md").write_text(text)
    print(text)


if __name__ == "__main__":
    main()
