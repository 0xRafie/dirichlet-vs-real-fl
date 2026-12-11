"""Run the experiment for one target institution (fold): paper Sec. III-B and IV-A.

For target t, the other institutions are the source. Two paths are scored with the same five strategies:
- Real: a FedAvg head trained on the real source clients, adapted and tested at t -> R(m, n).
- Dirichlet benchmark: the pooled source data cut into K synthetic clients ~ Dir(alpha); each client is held out once,
  FedAvg on the others, adapted and tested on the held-out client -> S_b(m, n).
Every strategy is scored at every label budget n, for every label draw and training seed.

Usage:
    python src/run_experiment.py --config configs/fedisic.yaml --fold New_York
    python src/run_experiment.py --config configs/smoke.yaml --fold New_York --seeds 42 --draws 2
Output: <results>/<fold>/<seed>_<benchmark>.csv (one file per finished chunk; existing files are skipped, so an
interrupted run resumes) and <results>/<fold>/lr.txt (the FedAvg learning rate chosen for this fold).
"""
import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml

import engine as E

ROOT = Path(__file__).resolve().parent.parent
METHODS = E.CFG["methods"]


def seed_of(*parts) -> int:
    """Deterministic 31-bit seed from a tuple of ints/strings."""
    ints = [p if isinstance(p, int) else sum(ord(ch) * (i + 1) for i, ch in enumerate(str(p))) for p in parts]
    return int(np.random.SeedSequence(ints).generate_state(1)[0] % (2**31 - 1))


def eval_unit(W, b, Xp, yp, Xt, yt, budgets, draws, base, meta):
    """Score the five strategies on one (label pool, test set) pair. Returns a list of row dicts."""
    rows = []
    met_g = E.evaluate_predictions(yt, E.predict_global(W, b, Xt))
    for n in budgets:
        if n > len(yp):
            continue
        if n == 0:
            rows.append({**meta, "n": 0, "draw": 0, "method": "Global", **met_g, "pool": len(yp)})
            continue
        for d in range(draws):
            s = seed_of(base, n, d)
            Xn, yn = E.sample_n_from_pool(Xp, yp, n, seed=s)
            res = {
                "Global": met_g,
                "Fine-tune": E.evaluate_predictions(yt, E.predict_finetune(W, b, Xn, yn, Xt, seed=s)),
                "Global+kNN": E.evaluate_predictions(yt, E.predict_global_knn(W, b, Xn, yn, Xt)),
                "Local NCM": E.evaluate_predictions(yt, E.predict_local_ncm(Xn, yn, Xt)),
                "Local Head": E.evaluate_predictions(yt, E.predict_local_head(Xn, yn, Xt, seed=s)),
            }
            for m in METHODS:
                rows.append({**meta, "n": n, "draw": d, "method": m, **res[m], "pool": len(yp)})
    return rows


def flamby_weights(clients):
    """FLamby App. H.5 (Fed-ISIC2019): class weights = inverse class proportions over the pooled training data, the
    same vector for every client. Normalized to mean 1 over the classes present."""
    y = np.concatenate([c[1] for c in clients])
    cnt = np.bincount(y, minlength=8).astype(np.float64)
    w = np.zeros(8)
    w[cnt > 0] = cnt.sum() / cnt[cnt > 0]
    w[cnt > 0] /= w[cnt > 0].mean()
    return torch.tensor(w, dtype=torch.float32)


def fedavg(clients, seed, lr, cfg):
    """FedAvg linear head with FLamby class weights (replaces the per-client weights inside the engine)."""
    w = flamby_weights(clients)
    orig = E.compute_class_weights
    E.compute_class_weights = lambda y, num_classes=8: w
    try:
        return E.train_fedavg_linear_head(clients, seed=seed, rounds=cfg["fedavg"]["rounds"], lr=lr,
                                          local_epochs=cfg["fedavg"]["local_epochs"])
    finally:
        E.compute_class_weights = orig


def select_lr(Xs, ys, t, cfg):
    """Choose the FedAvg learning rate on source data only: Dirichlet(K, alpha = 1) partition, train on K - 1 clients,
    balanced accuracy on the 20% split of the remaining client. No target image is used."""
    dc = cfg["dirichlet"]
    K = dc["clients"]
    br = E.partition_dirichlet_k_branches(ys, K=K, alpha=1.0, min_branch_size=dc["min_client_size"],
                                          seed=seed_of("lrsel", t))
    Xp, yp, Xq, yq = E.safe_stratified_split_80_20(Xs[br[0]], ys[br[0]], seed=seed_of("lrsel_split", t))
    clients = [(Xs[br[k]], ys[br[k]]) for k in range(1, K)]
    scores = {}
    for lr in cfg["fedavg"]["lr_grid"]:
        W, b = fedavg(clients, 0, lr, cfg)
        scores[lr] = E.evaluate_predictions(yq, E.predict_global(W, b, Xq))["BA"]
    best = max(scores, key=scores.get)
    print(f"[{t}] lr selection on source data: {scores} -> {best}", flush=True)
    return best


def run_fold(cfg, t, seeds, draws):
    c2i = {int(k): v for k, v in cfg["center_to_institution"].items()}
    budgets = cfg["budgets"]
    dc = cfg["dirichlet"]
    K = dc["clients"]

    F = np.load(ROOT / cfg["features"])
    Xtr, ytr, ctr = F["X_train"], F["y_train"], F["c_train"]
    Xte, yte, cte = F["X_test"], F["y_test"], F["c_test"]
    inst_tr = np.array([c2i[c] for c in ctr])
    inst_te = np.array([c2i[c] for c in cte])
    out_dir = ROOT / cfg["results"] / t
    out_dir.mkdir(parents=True, exist_ok=True)

    src_centers = sorted(c for c, i in c2i.items() if i != t)
    m_src = inst_tr != t
    Xs, ys = Xtr[m_src], ytr[m_src]
    Xp_t, yp_t = Xtr[inst_tr == t], ytr[inst_tr == t]
    Xt_t, yt_t = Xte[inst_te == t], yte[inst_te == t]
    lr = select_lr(Xs, ys, t, cfg)
    (out_dir / "lr.txt").write_text(str(lr))

    def chunk(seed, name, fn):
        path = out_dir / f"{seed}_{name}.csv"
        if path.exists():
            print(f"[{t}] skip {path.name}", flush=True)
            return
        t0 = time.time()
        rows = fn()
        pd.DataFrame(rows).to_csv(path, index=False)
        print(f"[{t}] {path.name}: {len(rows)} rows, {time.time() - t0:.0f}s", flush=True)

    for seed in seeds:
        torch.manual_seed(seed)

        # Real path: FedAvg on the real source clients, scored at the target institution t.
        def real():
            W, b = fedavg([(Xtr[ctr == c], ytr[ctr == c]) for c in src_centers], seed, lr, cfg)
            meta = dict(fold=t, seed=seed, benchmark="Real", alpha=np.nan, unit=t)
            return eval_unit(W, b, Xp_t, yp_t, Xt_t, yt_t, budgets, draws, seed_of(seed, "real", t), meta)
        chunk(seed, "Real", real)

        # Benchmark path: Dirichlet(K, alpha) clients from the source data, each held out once.
        for a in dc["alphas"]:
            a = float(a)

            def dirichlet(a=a):
                br = E.partition_dirichlet_k_branches(ys, K=K, alpha=a, min_branch_size=dc["min_client_size"],
                                                      seed=seed_of(seed, "dir", t, int(a * 100)))
                rows = []
                for f in range(dc["heldout_clients"]):
                    W, b = fedavg([(Xs[br[k]], ys[br[k]]) for k in range(K) if k != f], seed_of(seed, f), lr, cfg)
                    Xp, yp, Xq, yq = E.safe_stratified_split_80_20(Xs[br[f]], ys[br[f]],
                                                                    seed=seed_of(seed, "split", f))
                    meta = dict(fold=t, seed=seed, benchmark=f"Dirichlet_{a:g}", alpha=a, unit=f)
                    rows += eval_unit(W, b, Xp, yp, Xq, yq, budgets, draws, seed_of(seed, "dir", a, f), meta)
                return rows
            chunk(seed, f"Dirichlet_{a:g}", dirichlet)

    (out_dir / "DONE").write_text(time.strftime("%Y-%m-%d %H:%M:%S"))
    print(f"[{t}] DONE", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--config", default="configs/fedisic.yaml")
    ap.add_argument("--fold", required=True, help="target institution, e.g. New_York")
    ap.add_argument("--seeds", type=int, nargs="+", help="override the seeds in the config")
    ap.add_argument("--draws", type=int, help="override the number of label draws in the config")
    ap.add_argument("--threads", type=int, default=1, help="torch CPU threads (the paper run used 1 per fold)")
    a = ap.parse_args()
    cfg = yaml.safe_load((ROOT / a.config).read_text())
    if a.fold not in cfg["institutions"]:
        ap.error(f"--fold must be one of {cfg['institutions']}")
    torch.set_num_threads(a.threads)
    run_fold(cfg, a.fold, a.seeds or cfg["seeds"], a.draws or cfg["draws"])
