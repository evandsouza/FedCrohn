"""
severity_xai.py — which genes drive SEVERITY, as distinct from diagnosis.

The existing FedExplainer ranks genes by GAT attention. That attention sits
UPSTREAM of the split into two heads, so it answers "which genes does the
shared representation attend to" — it cannot separate the two tasks.

This module uses gradient attribution on each head separately, then contrasts
them. A gene that moves the severity output but not the diagnosis output is
severity-specific, and that is the clinically interesting set: genes that say
"how bad is it" rather than "is it Crohn's".

Usage:
    from severity_xai import severity_gene_importance, save_gene_report

    imp = severity_gene_importance(model, X, Y, geneList, DEVICE)
    save_gene_report(imp, "/kaggle/working/results")
"""

import numpy as np
import pandas as pd
import torch


def _grad_attribution(model, X_t, head, device, batch_size=8, E_t=None):
    """
    |d(output) / d(input)| * |input|, averaged over samples.

    Gradient alone says how sensitive the output is; multiplying by the input
    value gives the actual contribution of that gene in that patient. Summed
    over the feature dims to get one number per gene.
    """
    model.to(device).eval()
    n_genes = X_t.shape[1]
    total   = torch.zeros(n_genes, device=device)
    count   = 0

    for s in range(0, X_t.size(0), batch_size):
        xb = X_t[s:s + batch_size].clone().requires_grad_(True)
        eb = None if E_t is None else E_t[s:s + batch_size]
        diag, sev = model(xb, eb)

        if head == "diagnosis":
            target = diag.sum()
        elif head == "severity":
            # sum of cumulative logits — total movement along the severity scale
            target = sev.sum()
        else:
            raise ValueError("head must be 'diagnosis' or 'severity'")

        model.zero_grad()
        if xb.grad is not None:
            xb.grad = None
        target.backward()

        contrib = (xb.grad * xb).abs().sum(dim=2).sum(dim=0)   # [n_genes]
        total  += contrib.detach()
        count  += xb.size(0)

    return (total / max(count, 1)).cpu().numpy()


def severity_gene_importance(model, X, Y, geneList, device,
                             cd_only=True, batch_size=8, E=None):
    """
    Returns a DataFrame ranking genes by severity-specific importance.

    cd_only=True restricts attribution to CD patients with a severity label.
    That matters: on a UC or healthy patient the severity head is unsupervised,
    so its gradients are meaningless. Attributing over them would dilute the
    signal with noise from patients the head was never trained on.

    Columns:
      sev_importance   attribution on the severity head
      diag_importance  attribution on the diagnosis head
      contrast         sev - diag, both z-scored  <- the interesting column
    """
    X = np.asarray(X, dtype=np.float32)

    if cd_only:
        keep = [i for i, y in enumerate(Y) if y[2] > 0]
        if len(keep) < 5:
            raise ValueError(f"only {len(keep)} severity-labelled samples")
        X = X[keep]
        if E is not None:
            E = np.asarray(E, dtype=np.float32)[keep]

    X_t = torch.FloatTensor(X).to(device)
    E_t = None if E is None else torch.FloatTensor(np.asarray(E, dtype=np.float32)).to(device)

    sev  = _grad_attribution(model, X_t, "severity",  device, batch_size, E_t)
    diag = _grad_attribution(model, X_t, "diagnosis", device, batch_size, E_t)

    def z(a):
        sd = a.std()
        return (a - a.mean()) / (sd if sd > 1e-12 else 1.0)

    df = pd.DataFrame({
        "gene": geneList,
        "sev_importance":  sev,
        "diag_importance": diag,
        "contrast":        z(sev) - z(diag),
    })
    df["sev_rank"]  = df.sev_importance.rank(ascending=False).astype(int)
    df["diag_rank"] = df.diag_importance.rank(ascending=False).astype(int)
    return df.sort_values("sev_importance", ascending=False).reset_index(drop=True)


def pooling_gene_weights(model, X, Y, geneList, device, batch_size=8):
    """
    If the model uses attention pooling, its learned per-gene pooling weights
    are a second, independent importance signal. Returns None otherwise.
    """
    if not (getattr(model, "pool_genes", False)
            and getattr(model, "pool_mode", "") == "attention"):
        return None

    X = np.asarray(X, dtype=np.float32)
    keep = [i for i, y in enumerate(Y) if y[2] > 0]
    X_t = torch.FloatTensor(X[keep]).to(device)

    model.to(device).eval()
    acc, n = np.zeros(len(geneList)), 0
    with torch.no_grad():
        for s in range(0, X_t.size(0), batch_size):
            model(X_t[s:s + batch_size])   # pooling ablation is gene-only
            w = model.pool_weights.cpu().numpy()
            acc += w.sum(axis=0); n += w.shape[0]
    return pd.DataFrame({"gene": geneList,
                         "pool_weight": acc / max(n, 1)}
                        ).sort_values("pool_weight", ascending=False)


def save_gene_report(df, out_dir="/kaggle/working/results",
                     tag="severity", top_n=50, verbose=True):
    import os
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, f"{tag}_gene_importance.csv")
    df.to_csv(path, index=False)

    if verbose:
        print(f"=== TOP {top_n} GENES BY SEVERITY IMPORTANCE ===")
        print(df.head(top_n)[["gene", "sev_importance", "diag_rank",
                              "contrast"]].round(4).to_string(index=False))

        print(f"\n=== MOST SEVERITY-SPECIFIC (high severity, low diagnosis) ===")
        spec = df.sort_values("contrast", ascending=False).head(20)
        print(spec[["gene", "sev_rank", "diag_rank",
                    "contrast"]].to_string(index=False))

        print(f"\n=== MOST DIAGNOSIS-SPECIFIC ===")
        dspec = df.sort_values("contrast").head(20)
        print(dspec[["gene", "sev_rank", "diag_rank",
                     "contrast"]].to_string(index=False))

    print(f"\nsaved -> {path}")
    return path


def stability_across_seeds(dfs, top_n=50):
    """
    How consistent is the gene ranking across seeds?

    With 118 severity labels the ranking is not guaranteed stable, and a gene
    list that changes every run is not a finding. Report the overlap alongside
    the list; genes appearing in the top N for every seed are the ones worth
    naming in the paper.
    """
    tops = [set(d.head(top_n).gene) for d in dfs]
    common = set.intersection(*tops)
    pair = [len(a & b) / top_n for i, a in enumerate(tops) for b in tops[i+1:]]
    return {
        "n_seeds": len(dfs),
        "top_n": top_n,
        "in_all_seeds": sorted(common),
        "n_in_all": len(common),
        "mean_pairwise_overlap": float(np.mean(pair)) if pair else 1.0,
    }


# ═════════════════════════════════════════════════════════════════════════════
# Environmental-factor attribution
# ═════════════════════════════════════════════════════════════════════════════
def _group_exposures(names):
    """Pair each exposure with its '_missing' indicator, if it has one."""
    groups = {}
    for j, n in enumerate(names):
        base = n[:-len("_missing")] if n.endswith("_missing") else n
        groups.setdefault(base, []).append(j)
    return groups


def env_permutation_importance(fold_models, model_cls, wrapper_cls, data, env,
                               device, n_repeats=20, seed=0, n_levels=4):
    """
    Held-out permutation importance for each exposure, per head.

    For every fold's best global model: shuffle one exposure (and its
    missing-indicator, together) across that fold's TEST patients, and
    measure how much diagnosis AUC and severity Spearman drop. Pooled over
    folds and repeats.

    Preferred over the prototype's |first-layer weight|: weight size depends
    on input scale and says nothing about whether the model actually uses the
    feature on unseen patients. A drop near 0 (or negative) means the model
    does not rely on it.

    fold_models: the list filled by run_federated_severity(keep_models=[]).
    """
    from sklearn.metrics import roc_auc_score
    from scipy.stats import spearmanr
    import warnings

    rng = np.random.default_rng(seed)
    Y = data["Y"]
    yd = np.array([y[0] for y in Y]); ys = np.array([max(y[1], 0) for y in Y])
    sm = np.array([y[2] for y in Y]).astype(bool)
    groups = _group_exposures(env["names"])

    def score(w, Xte, Ete, te):
        prob, lvl, logit = w.predict(Xte, batch_size=8, E=Ete)
        auc = roc_auc_score(yd[te], prob) if len(np.unique(yd[te])) > 1 else np.nan
        m = sm[te]
        # continuous severity score (sum of cumulative logits) is less noisy
        # than integer levels on ~20 labelled test patients
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            rho = spearmanr(logit[m].sum(axis=1), ys[te][m]).correlation \
                if m.sum() > 3 else np.nan
        return auc, rho

    drops = {g: {"diag": [], "sev": []} for g in groups}
    for fm in fold_models:
        te = fm["te_idx"]
        net = model_cls(fm["genesize"], fm["numGenes"], fm["adj"],
                        fm["geneList"]).to(device)
        sd = dict(zip(net.state_dict().keys(),
                      [torch.from_numpy(np.copy(p)) for p in fm["params"]]))
        net.load_state_dict(sd, strict=True)
        w = wrapper_cls(net)
        Xte = [fm["X"][i] for i in te]
        Ete = fm["E"][te]
        base_auc, base_rho = score(w, Xte, Ete, te)

        for g, cols in groups.items():
            for _ in range(n_repeats):
                Ep = Ete.copy()
                perm = rng.permutation(len(te))
                Ep[:, cols] = Ete[perm][:, cols]
                auc, rho = score(w, Xte, Ep, te)
                drops[g]["diag"].append(base_auc - auc)
                drops[g]["sev"].append(base_rho - rho)
        del net, w

    rows = []
    for g, d in drops.items():
        rows.append({"exposure": g,
                     "diag_auc_drop": np.nanmean(d["diag"]),
                     "diag_auc_drop_std": np.nanstd(d["diag"]),
                     "sev_rho_drop": np.nanmean(d["sev"]),
                     "sev_rho_drop_std": np.nanstd(d["sev"])})
    return (pd.DataFrame(rows)
              .sort_values("sev_rho_drop", ascending=False)
              .reset_index(drop=True))


def env_grad_importance(model, X, E, Y, names, device, batch_size=8):
    """
    |d(head)/d(env)| * |env| per exposure, per head — the env analogue of
    severity_gene_importance(). Severity is attributed over severity-labelled
    CD patients only; diagnosis over everyone. Cheaper than permutation but
    in-sample, so treat as a sanity check, not the headline.
    """
    X = np.asarray(X, dtype=np.float32); E = np.asarray(E, dtype=np.float32)
    model.to(device).eval()

    def attr(idx, head):
        tot = np.zeros(E.shape[1]); n = 0
        for s in range(0, len(idx), batch_size):
            b  = idx[s:s + batch_size]
            xb = torch.FloatTensor(X[b]).to(device)
            eb = torch.FloatTensor(E[b]).to(device).requires_grad_(True)
            diag, sev = model(xb, eb)
            target = diag.sum() if head == "diagnosis" else sev.sum()
            model.zero_grad(); target.backward()
            tot += (eb.grad * eb).abs().sum(dim=0).detach().cpu().numpy()
            n += len(b)
        return tot / max(n, 1)

    all_idx = np.arange(len(X))
    sev_idx = np.array([i for i, y in enumerate(Y) if y[2] > 0])
    d = attr(all_idx, "diagnosis"); s = attr(sev_idx, "severity")

    # fold indicator columns into their exposure
    groups = _group_exposures(names)
    rows = [{"exposure": g, "diag_importance": d[c].sum(),
             "sev_importance": s[c].sum()} for g, c in groups.items()]
    return (pd.DataFrame(rows).sort_values("sev_importance", ascending=False)
              .reset_index(drop=True))
