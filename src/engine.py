"""Core functions: Dirichlet partition, FedAvg linear head, the five adaptation strategies and the metrics.

Written by Fadhel Iqbal Hidayatullah in the exploration notebook. run_experiment.py calls these functions unchanged;
evaluate_5_methods_on_budget is kept for reference and is not used by the experiment."""
from typing import Any, Dict, List, Tuple
import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import f1_score

CFG = {"methods": ["Global", "Fine-tune", "Global+kNN", "Local NCM", "Local Head"]}

# ==============================================================================
# BAGIAN 4: PARTISI DIRICHLET K=10 CABANG & SAFE STRATIFIED 80:20 SPLIT
# ==============================================================================
def partition_dirichlet_k_branches(
    y: np.ndarray,
    K: int = 10,
    alpha: float = 1.0,
    min_branch_size: int = 635,
    seed: int = 42,
) -> List[np.ndarray]:
    """
    Memecah gabungan data 3 institusi sumber I_s menjadi K=10 cabang sintetis
    menggunakan distribusi Dirichlet(alpha), dengan batas ukuran minimal per cabang
    agar setelah split 80:20, Train Pool (80%) selalu cukup untuk n <= 500.
    """
    rng = np.random.default_rng(seed)
    N = len(y)
    effective_min = min(min_branch_size, max(20, int((N / K) * 0.76)))

    classes = np.unique(y)
    class_indices = {c: rng.permutation(np.where(y == c)[0]) for c in classes}

    # Sampling matriks proporsi Dirichlet(alpha) berukuran (num_present_classes, K)
    proportions = rng.dirichlet(np.full(K, alpha), size=len(classes))

    branch_lists: List[List[int]] = [[] for _ in range(K)]
    for c_idx, c in enumerate(classes):
        idx_c = class_indices[c]
        n_c = len(idx_c)
        if n_c == 0:
            continue
        p = proportions[c_idx]
        counts = np.floor(p * n_c).astype(int)
        rem = n_c - counts.sum()
        if rem > 0:
            frac = (p * n_c) - counts
            top_k = np.argsort(frac)[::-1][:rem]
            counts[top_k] += 1
        start = 0
        for k in range(K):
            cnt = counts[k]
            if cnt > 0:
                branch_lists[k].extend(idx_c[start : start + cnt].tolist())
                start += cnt

    branch_arrays = [np.array(b, dtype=int) for b in branch_lists]
    for k in range(K):
        rng.shuffle(branch_arrays[k])

    # Penyeimbangan kuota minimum jika ada cabang yang terlalu kecil (terutama pada alpha=0.1)
    while True:
        sizes = [len(b) for b in branch_arrays]
        min_k = int(np.argmin(sizes))
        if sizes[min_k] >= effective_min:
            break
        max_k = int(np.argmax(sizes))
        if sizes[max_k] <= effective_min + 1:
            break
        need = min(
            effective_min - sizes[min_k],
            sizes[max_k] - effective_min,
        )
        if need <= 0:
            break
        donated = branch_arrays[max_k][:need]
        branch_arrays[max_k] = branch_arrays[max_k][need:]
        branch_arrays[min_k] = np.concatenate([branch_arrays[min_k], donated])

    for k in range(K):
        rng.shuffle(branch_arrays[k])
    return branch_arrays


def safe_stratified_split_80_20(
    X: np.ndarray,
    y: np.ndarray,
    test_ratio: float = 0.20,
    seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Membagi data cabang yang diasingkan menjadi 80% Train Pool dan 20% Test Set
    secara stratified per kelas. Aman terhadap kelas langka yang hanya memiliki 1 sampel.
    """
    rng = np.random.default_rng(seed)
    train_idx_list = []
    test_idx_list = []

    for c in np.unique(y):
        idx_c = rng.permutation(np.where(y == c)[0])
        n_c = len(idx_c)
        if n_c == 1:
            train_idx_list.append(idx_c)
        else:
            n_test = max(1, int(round(n_c * test_ratio)))
            n_test = min(n_test, n_c - 1)
            test_idx_list.append(idx_c[:n_test])
            train_idx_list.append(idx_c[n_test:])

    train_idx = rng.permutation(np.concatenate(train_idx_list))
    if len(test_idx_list) > 0:
        test_idx = rng.permutation(np.concatenate(test_idx_list))
    else:
        n_test = max(1, int(round(len(y) * test_ratio)))
        test_idx = train_idx[:n_test]
        train_idx = train_idx[n_test:]

    return X[train_idx], y[train_idx], X[test_idx], y[test_idx]


def sample_n_from_pool(
    X_pool: np.ndarray,
    y_pool: np.ndarray,
    n: int,
    seed: int,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Mengambil n sampel latih secara acak (komposisi alami) dari Train Pool (80%).
    """
    rng = np.random.default_rng(seed)
    n_eff = min(int(n), len(X_pool))
    chosen = rng.choice(len(X_pool), size=n_eff, replace=False)
    return X_pool[chosen], y_pool[chosen]


# ==============================================================================
# BAGIAN 5: PELATIHAN FEDAVG (g_b & g_s) DAN 5 METODE ADAPTASI
# ==============================================================================
def compute_class_weights(y: np.ndarray, num_classes: int = 8) -> torch.Tensor:
    counts = np.bincount(y, minlength=num_classes).astype(np.float64)
    present = counts > 0
    weights = np.ones(num_classes, dtype=np.float32)
    if present.sum() > 0:
        inv = np.zeros(num_classes, dtype=np.float64)
        inv[present] = 1.0 / np.sqrt(counts[present])
        inv[present] = inv[present] / inv[present].mean()
        weights = inv.astype(np.float32)
    return torch.tensor(weights, dtype=torch.float32)


def train_fedavg_linear_head(
    client_datasets: List[Tuple[np.ndarray, np.ndarray]],
    num_classes: int = 8,
    feat_dim: int = 384,
    rounds: int = 25,
    local_epochs: int = 2,
    batch_size: int = 128,
    lr: float = 0.05,
    weight_decay: float = 1e-4,
    seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Melatih kepala linear global dengan FedAvg:
      • Pada Jalur A: dilatih di atas 9 cabang sumber Dirichlet -> menghasilkan g_b
      • Pada Jalur B: dilatih di atas 3 institusi sumber nyata I_s -> menghasilkan g_s
    """
    torch.manual_seed(seed)
    np.random.seed(seed)

    global_model = nn.Linear(feat_dim, num_classes)
    nn.init.zeros_(global_model.weight)
    nn.init.zeros_(global_model.bias)

    client_sizes = np.array([len(ds[1]) for ds in client_datasets], dtype=np.float64)
    client_weights = client_sizes / client_sizes.sum()

    client_tensors = []
    for X_c, y_c in client_datasets:
        Xt = torch.tensor(X_c, dtype=torch.float32)
        yt = torch.tensor(y_c, dtype=torch.long)
        cw = compute_class_weights(y_c, num_classes)
        client_tensors.append((Xt, yt, cw))

    for r in range(rounds):
        global_w = global_model.weight.data.clone()
        global_b = global_model.bias.data.clone()

        agg_w = torch.zeros_like(global_w)
        agg_b = torch.zeros_like(global_b)

        for idx, (Xt, yt, cw) in enumerate(client_tensors):
            local_model = nn.Linear(feat_dim, num_classes)
            local_model.weight.data.copy_(global_w)
            local_model.bias.data.copy_(global_b)

            optimizer = torch.optim.SGD(
                local_model.parameters(),
                lr=lr * (0.96 ** r),
                momentum=0.9,
                weight_decay=weight_decay,
            )
            criterion = nn.CrossEntropyLoss(weight=cw)

            n_samples = len(yt)
            for _ in range(local_epochs):
                perm = torch.randperm(n_samples)
                for start in range(0, n_samples, batch_size):
                    b_idx = perm[start : start + batch_size]
                    optimizer.zero_grad()
                    logits = local_model(Xt[b_idx])
                    loss = criterion(logits, yt[b_idx])
                    loss.backward()
                    optimizer.step()

            w_k = float(client_weights[idx])
            agg_w += w_k * local_model.weight.data
            agg_b += w_k * local_model.bias.data

        global_model.weight.data.copy_(agg_w)
        global_model.bias.data.copy_(agg_b)

    W = global_model.weight.detach().numpy().copy()
    b = global_model.bias.detach().numpy().copy()
    return W, b


def softmax_np(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits, axis=1, keepdims=True)
    exp_l = np.exp(shifted)
    return exp_l / np.sum(exp_l, axis=1, keepdims=True)


def compute_ece(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 15) -> float:
    confidences = np.max(y_prob, axis=1)
    predictions = np.argmax(y_prob, axis=1)
    accuracies = (predictions == y_true).astype(np.float64)

    bin_boundaries = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        in_bin = (confidences > bin_boundaries[i]) & (confidences <= bin_boundaries[i + 1])
        prop_in_bin = np.mean(in_bin)
        if prop_in_bin > 0:
            acc_in_bin = np.mean(accuracies[in_bin])
            conf_in_bin = np.mean(confidences[in_bin])
            ece += np.abs(acc_in_bin - conf_in_bin) * prop_in_bin
    return float(ece * 100.0)


def evaluate_predictions(y_true: np.ndarray, y_prob: np.ndarray) -> Dict[str, float]:
    y_pred = np.argmax(y_prob, axis=1)
    present_classes = np.unique(y_true)
    recalls = [np.mean(y_pred[y_true == c] == c) for c in present_classes]
    ba = float(np.mean(recalls) * 100.0)
    macro_f1 = float(
        f1_score(y_true, y_pred, labels=present_classes, average="macro", zero_division=0) * 100.0
    )
    ece = compute_ece(y_true, y_prob)
    return {"BA": ba, "Macro_F1": macro_f1, "ECE": ece}


# --- 1. GLOBAL ---
def predict_global(W_g: np.ndarray, b_g: np.ndarray, X_test: np.ndarray) -> np.ndarray:
    return softmax_np(X_test @ W_g.T + b_g)


# --- 2. FINE-TUNE ---
def predict_finetune(
    W_g: np.ndarray,
    b_g: np.ndarray,
    X_train_n: np.ndarray,
    y_train_n: np.ndarray,
    X_test: np.ndarray,
    num_classes: int = 8,
    seed: int = 42,
) -> np.ndarray:
    torch.manual_seed(seed)
    feat_dim = X_train_n.shape[1]
    Xt = torch.tensor(X_train_n, dtype=torch.float32)
    yt = torch.tensor(y_train_n, dtype=torch.long)
    cw = compute_class_weights(y_train_n, num_classes)

    W0 = torch.tensor(W_g, dtype=torch.float32)
    b0 = torch.tensor(b_g, dtype=torch.float32)

    n_samples = len(y_train_n)
    mu_grid = [0.01, 0.1, 0.5]
    lr_ft = 0.02
    steps = 60

    best_mu = 0.1
    if n_samples >= 10 and len(np.unique(y_train_n)) >= 2:
        rng = np.random.default_rng(seed)
        perm = rng.permutation(n_samples)
        n_val = max(2, int(round(0.2 * n_samples)))
        val_idx = perm[:n_val]
        tr_idx = perm[n_val:]
        if len(tr_idx) >= 2:
            best_score = -1.0
            for mu in mu_grid:
                model = nn.Linear(feat_dim, num_classes)
                model.weight.data.copy_(W0)
                model.bias.data.copy_(b0)
                opt = torch.optim.AdamW(model.parameters(), lr=lr_ft, weight_decay=1e-4)
                crit = nn.CrossEntropyLoss(weight=cw)
                for _ in range(40):
                    opt.zero_grad()
                    out = model(Xt[tr_idx])
                    prox = 0.5 * mu * ((model.weight - W0).pow(2).sum() + (model.bias - b0).pow(2).sum())
                    loss = crit(out, yt[tr_idx]) + prox
                    loss.backward()
                    opt.step()
                with torch.no_grad():
                    val_pred = model(Xt[val_idx]).argmax(dim=1).numpy()
                    val_true = y_train_n[val_idx]
                    score = float(np.mean([np.mean(val_pred[val_true == c] == c) for c in np.unique(val_true)]))
                    if score > best_score:
                        best_score = score
                        best_mu = mu

    model = nn.Linear(feat_dim, num_classes)
    model.weight.data.copy_(W0)
    model.bias.data.copy_(b0)
    opt = torch.optim.AdamW(model.parameters(), lr=lr_ft, weight_decay=1e-4)
    crit = nn.CrossEntropyLoss(weight=cw)

    for _ in range(steps):
        opt.zero_grad()
        out = model(Xt)
        prox = 0.5 * best_mu * ((model.weight - W0).pow(2).sum() + (model.bias - b0).pow(2).sum())
        loss = crit(out, yt) + prox
        loss.backward()
        opt.step()

    W_ft = model.weight.detach().numpy()
    b_ft = model.bias.detach().numpy()
    return softmax_np(X_test @ W_ft.T + b_ft)


# --- 3. GLOBAL + kNN (LOOCV Honest Tuning) ---
def predict_global_knn(
    W_g: np.ndarray,
    b_g: np.ndarray,
    X_train_n: np.ndarray,
    y_train_n: np.ndarray,
    X_test: np.ndarray,
    num_classes: int = 8,
) -> np.ndarray:
    p_global_test = predict_global(W_g, b_g, X_test)
    p_global_train = predict_global(W_g, b_g, X_train_n)

    n_samples = len(y_train_n)
    X_tr_norm = X_train_n / (np.linalg.norm(X_train_n, axis=1, keepdims=True) + 1e-8)
    X_te_norm = X_test / (np.linalg.norm(X_test, axis=1, keepdims=True) + 1e-8)

    Y_onehot = np.eye(num_classes, dtype=np.float32)[y_train_n]

    sim_tr = X_tr_norm @ X_tr_norm.T
    np.fill_diagonal(sim_tr, -np.inf)
    order_tr = np.argsort(sim_tr, axis=1)[:, ::-1]

    k_candidates = [k for k in [1, 3, 5, 7, 11, 15] if k < n_samples]
    if not k_candidates:
        k_candidates = [1]
    lambda_candidates = [0.1, 0.25, 0.5, 0.75, 0.9]

    best_k = k_candidates[0]
    best_lam = 0.25
    best_ba = -1.0
    present_tr = np.unique(y_train_n)

    for k in k_candidates:
        nbr_idx = order_tr[:, :k]
        nbr_sim = np.take_along_axis(sim_tr, nbr_idx, axis=1)
        weights = np.exp(5.0 * nbr_sim)
        weights /= np.sum(weights, axis=1, keepdims=True) + 1e-8
        p_knn_loo = np.einsum("nk,nkc->nc", weights, Y_onehot[nbr_idx])

        for lam in lambda_candidates:
            p_mix = (1.0 - lam) * p_global_train + lam * p_knn_loo
            preds = np.argmax(p_mix, axis=1)
            ba_loo = float(np.mean([np.mean(preds[y_train_n == c] == c) for c in present_tr]))
            if ba_loo > best_ba:
                best_ba = ba_loo
                best_k = k
                best_lam = lam

    sim_te = X_te_norm @ X_tr_norm.T
    order_te = np.argsort(sim_te, axis=1)[:, ::-1][:, :best_k]
    nbr_sim_te = np.take_along_axis(sim_te, order_te, axis=1)
    w_te = np.exp(5.0 * nbr_sim_te)
    w_te /= np.sum(w_te, axis=1, keepdims=True) + 1e-8
    p_knn_test = np.einsum("nk,nkc->nc", w_te, Y_onehot[order_te])

    return (1.0 - best_lam) * p_global_test + best_lam * p_knn_test


# --- 4. LOCAL NCM (Nearest Class Mean) ---
def predict_local_ncm(
    X_train_n: np.ndarray,
    y_train_n: np.ndarray,
    X_test: np.ndarray,
    num_classes: int = 8,
) -> np.ndarray:
    X_tr_norm = X_train_n / (np.linalg.norm(X_train_n, axis=1, keepdims=True) + 1e-8)
    X_te_norm = X_test / (np.linalg.norm(X_test, axis=1, keepdims=True) + 1e-8)

    logits = np.full((len(X_test), num_classes), -1e9, dtype=np.float32)
    for c in np.unique(y_train_n):
        centroid = X_tr_norm[y_train_n == c].mean(axis=0)
        centroid /= np.linalg.norm(centroid) + 1e-8
        logits[:, c] = 10.0 * (X_te_norm @ centroid)
    return softmax_np(logits)


# --- 5. LOCAL HEAD (Latih dari Nol) ---
def predict_local_head(
    X_train_n: np.ndarray,
    y_train_n: np.ndarray,
    X_test: np.ndarray,
    num_classes: int = 8,
    seed: int = 42,
) -> np.ndarray:
    torch.manual_seed(seed)
    feat_dim = X_train_n.shape[1]
    Xt = torch.tensor(X_train_n, dtype=torch.float32)
    yt = torch.tensor(y_train_n, dtype=torch.long)
    cw = compute_class_weights(y_train_n, num_classes)

    model = nn.Linear(feat_dim, num_classes)
    nn.init.zeros_(model.weight)
    nn.init.zeros_(model.bias)

    opt = torch.optim.AdamW(model.parameters(), lr=0.03, weight_decay=1e-2)
    crit = nn.CrossEntropyLoss(weight=cw)

    for _ in range(70):
        opt.zero_grad()
        loss = crit(model(Xt), yt)
        loss.backward()
        opt.step()

    W_loc = model.weight.detach().numpy()
    b_loc = model.bias.detach().numpy()
    logits = X_test @ W_loc.T + b_loc
    unseen_classes = [c for c in range(num_classes) if c not in np.unique(y_train_n)]
    for c in unseen_classes:
        logits[:, c] = -1e9
    return softmax_np(logits)


def evaluate_5_methods_on_budget(
    W_global: np.ndarray,
    b_global: np.ndarray,
    X_pool: np.ndarray,
    y_pool: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    n_budget: int,
    n_draws: int = 5,
    base_seed: int = 42,
) -> Dict[str, Dict[str, float]]:
    """
    Menjalankan ke-5 metode adaptasi pada satu nilai anggaran n_budget.
    Saat n_budget == 0, hanya Global yang dievaluasi; saat n_budget >= 10,
    kelima metode dievaluasi pada n_draws undian acak dari Train Pool (80%).
    """
    methods = CFG["methods"]
    raw = {m: {"BA": [], "Macro_F1": [], "ECE": []} for m in methods}

    prob_g = predict_global(W_global, b_global, X_test)
    met_g = evaluate_predictions(y_test, prob_g)

    if n_budget == 0:
        for k in ["BA", "Macro_F1", "ECE"]:
            raw["Global"][k].append(met_g[k])
            for m in methods[1:]:
                raw[m][k].append(np.nan)
    else:
        for d in range(n_draws):
            draw_seed = base_seed * 10000 + int(n_budget) * 31 + d
            X_n, y_n = sample_n_from_pool(X_pool, y_pool, n_budget, seed=draw_seed)

            for k in ["BA", "Macro_F1", "ECE"]:
                raw["Global"][k].append(met_g[k])

            met_ft = evaluate_predictions(
                y_test, predict_finetune(W_global, b_global, X_n, y_n, X_test, seed=draw_seed)
            )
            met_knn = evaluate_predictions(
                y_test, predict_global_knn(W_global, b_global, X_n, y_n, X_test)
            )
            met_ncm = evaluate_predictions(
                y_test, predict_local_ncm(X_n, y_n, X_test)
            )
            met_lh = evaluate_predictions(
                y_test, predict_local_head(X_n, y_n, X_test, seed=draw_seed)
            )

            for m_name, m_res in [
                ("Fine-tune", met_ft),
                ("Global+kNN", met_knn),
                ("Local NCM", met_ncm),
                ("Local Head", met_lh),
            ]:
                for k in ["BA", "Macro_F1", "ECE"]:
                    raw[m_name][k].append(m_res[k])

    out = {}
    for m in methods:
        vals_ba = raw[m]["BA"]
        valid = not np.all(np.isnan(vals_ba))
        out[m] = {
            "BA": float(np.nanmean(vals_ba)) if valid else np.nan,
            "BA_std": float(np.nanstd(vals_ba)) if valid else np.nan,
            "Macro_F1": float(np.nanmean(raw[m]["Macro_F1"])) if valid else np.nan,
            "ECE": float(np.nanmean(raw[m]["ECE"])) if valid else np.nan,
        }
    return out
