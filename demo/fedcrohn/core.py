"""
core.py — one entry point for the demo app.

Wraps the project modules (hmp2_loader, env_features, severity_model,
run_severity_fl, sources/GATmodel) so the app can:
  * load the HMP2 cohort, gene graph and environmental features,
  * build the final model (GAT + environmental branch + diagnosis/CORAL heads),
  * run federated training step by step (a generator, so the UI can stream it),
  * predict and explain single patients.
"""
import os, sys, pickle
import numpy as np
import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from sources.GATmodel import GATLayer, GATCrohnModel          # noqa: E402
from sources.GraphConv import NNwrapper                        # noqa: E402
from hmp2_loader import build_hmp2_dataset, make_node_features  # noqa: E402
from env_features import build_env_features, fit_env_transform  # noqa: E402
from severity_model import (attach_severity_heads, patch_wrapper_multitask,  # noqa: E402
                            fedavg_multitask, set_severity_prior,
                            diagnosis_metrics, severity_metrics, compute_epsilon)
from run_severity_fl import participant_folds, _get_params, _set_params  # noqa: E402

DEVICE = torch.device("cpu")
N_LEVELS = 4
LAM = 0.5
SEV_NAMES = ["Remission", "Mild", "Moderate", "Severe"]
SEV_RANGES = ["SES-CD 0–2", "SES-CD 3–6", "SES-CD 7–15", "SES-CD ≥16"]


# ── memory-efficient GAT attention (same as notebook Cell 5) ────────────────
def _efficient_gat_forward(self, x, adj):
    B, N, _ = x.shape
    h = self.W(x).view(B, N, self.num_heads, self.out_features)
    outs, last = [], None
    for k in range(self.num_heads):
        hk = h[:, :, k, :]
        e = self.leakyrelu(torch.cat([
            hk.unsqueeze(2).expand(B, N, N, self.out_features),
            hk.unsqueeze(1).expand(B, N, N, self.out_features)], -1
        ).matmul(self.a[k]))
        alpha = F.softmax(e.masked_fill((adj == 0).unsqueeze(0), float("-inf")), 2)
        alpha = self.dropout(alpha)
        outs.append(torch.bmm(alpha, hk)); last = alpha.detach()
        del e, alpha
    self.attention_weights = last
    return torch.stack(outs, 0).mean(0), last


GATLayer.forward = _efficient_gat_forward
torch.set_num_threads(max(1, os.cpu_count() or 1))


def _load_pkl(p):
    with open(p, "rb") as f:
        return pickle.loads(f.read().replace(b"\r\n", b"\n"), encoding="latin1")


class FinalModel(GATCrohnModel):
    """GAT encoder + environmental branch + diagnosis head + CORAL severity head."""


_PATCHED = {"done": False}


def load_all(data_dir):
    """Load graph, cohort, labels and environmental features. Returns a dict."""
    from sources.buildGeneGraph import build_adj_from_string
    geneList = sorted(_load_pkl(os.path.join(data_dir, "marshalledP3/totGeneSet.m.min0")))
    adj = build_adj_from_string(geneList, string_links_path="x", string_info_path="x",
                                threshold=700,
                                cache_path=os.path.join(data_dir, "marshalledP3/adj_cache.pkl"))
    meta = os.path.join(data_dir, "hmp2_metadata_2018-08-20.csv")
    counts = os.path.join(data_dir, "host_tx_counts.tsv")
    if not os.path.exists(counts):
        counts += ".gz"                       # compressed copy for GitHub / Streamlit Cloud
    data = build_hmp2_dataset(meta, counts,
                              geneList, n_levels=N_LEVELS, verbose=False)
    env = build_env_features(meta, data["labels"], verbose=False)
    if not _PATCHED["done"]:
        attach_severity_heads(FinalModel, n_sev_levels=N_LEVELS, env_dim=env["dim"])
        patch_wrapper_multitask(NNwrapper, DEVICE, dp_sigma=0.0)
        _PATCHED["done"] = True
    data["labels"] = data["labels"].reset_index(drop=True)
    return {"geneList": geneList, "adj": adj, "data": data, "env": env}


def demo_split(bundle, seed=42, fold=2):
    """Hold out one participant-level fold as unseen test patients.
    Default: seed 42, fold 3 of 5 — the fold whose Kaggle results (AUC 0.61, QWK 0.29)
    are closest to the 15-fold average, so the demo is typical rather than best-case."""
    tr, te = participant_folds(bundle["data"]["labels"], 5, seed)[fold]
    return np.asarray(tr), np.asarray(te)


def features_for(bundle, tr_idx, gene_idx=None):
    """Node features and env matrix, all statistics fitted on training rows only."""
    d = bundle["data"]
    raw = d["raw_counts"] if gene_idx is None else d["raw_counts"][:, gene_idx]
    X = make_node_features(raw, train_idx=tr_idx, region=d.get("region"), region_zscore=True)
    E = fit_env_transform(bundle["env"]["E_raw"], tr_idx)
    return X.astype(np.float32), E.astype(np.float32)


def new_model(n_genes, adj, gl, genesize=3):
    return FinalModel(genesize, n_genes, adj, gl).to(DEVICE)


def federated_training(bundle, tr_idx, te_idx, rounds=3, epochs=3, gene_idx=None,
                       seed=42, batch_size=4, dp_sigma=0.0, clip=1.0, centralized=False):
    """
    Generator: yields one event per client update and per aggregation round,
    so a UI can show the federation live. Final event carries the trained params.

    dp_sigma > 0  -> DP-SGD at every client (per-example clipping + Gaussian noise).
    centralized   -> one "client" holding all training patients (the non-private
                     baseline FL is compared against); rounds x epochs unchanged.
    """
    patch_wrapper_multitask(NNwrapper, DEVICE, dp_sigma=dp_sigma, dp_per_example=True)
    try:
        yield from _train(bundle, tr_idx, te_idx, rounds, epochs, gene_idx, seed,
                          batch_size, dp_sigma, clip, centralized)
    finally:
        patch_wrapper_multitask(NNwrapper, DEVICE, dp_sigma=0.0)


def _train(bundle, tr_idx, te_idx, rounds, epochs, gene_idx, seed, batch_size,
           dp_sigma, clip, centralized):
    torch.manual_seed(seed); np.random.seed(seed)
    d = bundle["data"]
    gl = bundle["geneList"] if gene_idx is None else [bundle["geneList"][i] for i in gene_idx]
    adj = bundle["adj"] if gene_idx is None else bundle["adj"][np.ix_(gene_idx, gene_idx)]
    X, E = features_for(bundle, tr_idx, gene_idx)
    Y = d["Y"]
    y_diag = np.array([y[0] for y in Y]); y_sev = np.array([max(y[1], 0) for y in Y])
    s_mask = np.array([y[2] for y in Y])

    parts, sizes, sevc, names = [], [], [], []
    groups = {"All hospitals (pooled)": tr_idx} if centralized else d["clients"]
    for site, idx in groups.items():
        ci = np.intersect1d(idx, tr_idx)
        if len(ci) >= batch_size:
            parts.append(ci); sizes.append(len(ci)); sevc.append(int(s_mask[ci].sum())); names.append(site)
    eps = compute_epsilon(min(sizes), batch_size, epochs, rounds, dp_sigma) if dp_sigma > 0 else None

    g = new_model(len(gl), adj, gl, X.shape[2])
    set_severity_prior(g, y_sev[tr_idx], s_mask[tr_idx], N_LEVELS)
    gparams = _get_params(g); keys = list(g.state_dict().keys())
    yield {"type": "start", "clients": dict(zip(names, sizes)), "sev": dict(zip(names, sevc)),
           "n_params": sum(p.numel() for p in g.parameters()), "n_genes": len(gl),
           "epsilon": eps, "dp_sigma": dp_sigma, "centralized": centralized}

    for r in range(1, rounds + 1):
        plist = []
        for name, ci in zip(names, parts):
            c = new_model(len(gl), adj, gl, X.shape[2]); _set_params(c, gparams)
            w = NNwrapper(c)
            w.fit([X[i] for i in ci], [Y[i] for i in ci], epochs=epochs, batch_size=batch_size,
                  weight_decay=1e-4, learning_rate=1e-3, silent=True, lam=LAM, E=E[ci], clip=clip)
            p = _get_params(c); plist.append(p)
            yield {"type": "client", "round": r, "client": name, "n": len(ci),
                   "tensors": len(p), "values": int(sum(a.size for a in p)),
                   "mb": float(sum(a.nbytes for a in p)) / 1e6}
            del c, w
        gparams = fedavg_multitask(plist, sizes, sevc, keys)
        _set_params(g, gparams)
        prob, lvl, _ = NNwrapper(g).predict([X[i] for i in te_idx], batch_size=8, E=E[te_idx])
        dm = diagnosis_metrics(prob, y_diag[te_idx])
        sm = severity_metrics(lvl, y_sev[te_idx], s_mask[te_idx], N_LEVELS)
        yield {"type": "round", "round": r, "auc": dm["auc"], "mcc": dm["mcc"],
               "spearman": sm.get("spearman", float("nan")), "qwk": sm.get("qwk", float("nan")),
               "mae": sm.get("mae_levels", float("nan"))}

    yield {"type": "done", "params": gparams, "keys": keys}


def model_from_params(bundle, params, gene_idx=None):
    gl = bundle["geneList"] if gene_idx is None else [bundle["geneList"][i] for i in gene_idx]
    adj = bundle["adj"] if gene_idx is None else bundle["adj"][np.ix_(gene_idx, gene_idx)]
    m = new_model(len(gl), adj, gl)
    _set_params(m, params)
    return m.eval()


@torch.no_grad()
def predict(model, X, E, batch=4):
    """Batched: GAT attention is patients x genes x genes, so whole-cohort batches
    would need gigabytes of memory."""
    model.eval(); ds, ss = [], []
    for i in range(0, len(X), batch):
        d, s = model(torch.from_numpy(X[i:i + batch]), torch.from_numpy(E[i:i + batch]))
        ds.append(d); ss.append(s)
    d, s = torch.cat(ds), torch.cat(ss)
    p = torch.sigmoid(d).squeeze(-1).numpy()
    cum = torch.sigmoid(s).numpy()                     # P(level > k), k = 0..K-2
    lvl = (cum > 0.5).sum(axis=1)
    probs = np.concatenate([1 - cum[:, :1], cum[:, :-1] - cum[:, 1:], cum[:, -1:]], axis=1).clip(0, 1)
    return p, lvl, probs


def patient_gene_attribution(model, x, e, head="severity", top=15, geneList=None):
    """|gradient × input| per gene for one patient and one head."""
    model.eval()
    xb = torch.from_numpy(x[None]).requires_grad_(True)
    d, s = model(xb, torch.from_numpy(e[None]))
    (d.sum() if head == "diagnosis" else s.sum()).backward()
    a = (xb.grad * xb).abs().sum(-1).squeeze(0).detach().numpy()
    idx = np.argsort(-a)[:top]
    return [(geneList[i], float(a[i])) for i in idx]


def top_gene_idx(bundle, tr_idx, k=100):
    """Indices of the k most severity-correlated genes, ranked on TRAINING patients only."""
    from run_severity_fl import select_top_genes
    d = bundle["data"]
    _, gl_k, _ = select_top_genes(d["raw_counts"], d["labels"], tr_idx,
                                  bundle["geneList"], bundle["adj"], k)
    pos = {g: i for i, g in enumerate(bundle["geneList"])}
    return np.array(sorted(pos[g] for g in gl_k))


@torch.no_grad()
def mean_attention(model, X, E, idx, batch=4):
    """Mean GAT attention (second layer) over the given patients: [N, N], row i = how
    much gene i attends to each PPI neighbour j."""
    model.eval(); acc = None; n = 0
    for s in range(0, len(idx), batch):
        b = idx[s:s + batch]
        model(torch.from_numpy(X[b]), torch.from_numpy(E[b]))
        a = model.attention_weights.sum(0).numpy()
        acc = a if acc is None else acc + a; n += len(b)
    return acc / max(n, 1)
