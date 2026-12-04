"""Smoke test for the env-aware merge: REAL HMP2 metadata, FAKE expression, tiny GAT.
   python severity/smoke_test_env.py path/to/hmp2_metadata.csv   (~5 min on CPU)
   Metrics are meaningless (random genes); it checks the plumbing only."""
import os, sys, numpy as np, torch as t
REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, REPO); sys.path.insert(0, REPO + "/severity")
from sources.GATmodel import GATCrohnModel
from sources.GraphConv import NNwrapper
from hmp2_loader import load_hmp2_labels, partition_by_site
from env_features import build_env_features, env_only_baseline
from severity_model import attach_severity_heads, patch_wrapper_multitask
from run_severity_fl import (run_federated_severity, run_centralized_baseline,
                             compare_runs, participant_folds)
from severity_xai import (env_permutation_importance, env_grad_importance,
                          severity_gene_importance)

META = sys.argv[1] if len(sys.argv) > 1 else "hmp2_metadata_2018-08-20.csv"; DEV = t.device("cpu")
rng = np.random.default_rng(0); t.manual_seed(0)
G = 30
geneList = [f"G{i}" for i in range(G)]
adj = (rng.random((G, G)) > 0.85).astype(np.float32); adj = np.maximum(adj, adj.T); np.fill_diagonal(adj, 1)

labels = load_hmp2_labels(META, verbose=False)
raw = rng.negative_binomial(5, 0.3, size=(len(labels), G)).astype(np.float32)
data = {"labels": labels, "raw_counts": raw,
        "Y": list(zip(labels.y_diag.values, labels.y_sev.values, labels.sev_mask.values)),
        "clients": partition_by_site(labels), "geneList": geneList,
        "n_sev_levels": 4, "region": labels["region"].values}
env = build_env_features(META, labels, verbose=True)

class GATNoEnv(GATCrohnModel): pass
class GATEnv(GATCrohnModel): pass
attach_severity_heads(GATNoEnv, n_sev_levels=4)
attach_severity_heads(GATEnv, n_sev_levels=4, env_dim=env["dim"])
patch_wrapper_multitask(NNwrapper, DEV, dp_sigma=0.0)

m = GATEnv(3, G, adj, geneList)
print("env params:", sum(p.numel() for n, p in m.named_parameters() if "env" in n))
try:
    m(t.randn(2, G, 3)); print("FAIL: no error without env")
except ValueError as e: print("OK raises without env:", e)

KW = dict(n_folds=3, num_rounds=2, epochs_per_client=3, lam=0.5, seed=42,
          region_zscore=True, verbose=False, torch_seed=42)
r0, s0 = run_federated_severity(data, GATNoEnv, NNwrapper, adj, geneList, DEV, **KW)
fm = []
r1, s1 = run_federated_severity(data, GATEnv, NNwrapper, adj, geneList, DEV, env=env, keep_models=fm, **KW)
print("\n-- compare"); compare_runs(r0, r1)
print("\n-- per-site (env)\n", s1.round(3).to_string(index=False))

# reproducibility: same torch_seed -> same result
r1b, _ = run_federated_severity(data, GATEnv, NNwrapper, adj, geneList, DEV, env=env, **KW)
print("\nreproducible:", all(abs(a["mcc"] - b["mcc"]) < 1e-9 for a, b in zip(r1, r1b)))

print("\n-- permutation importance")
pi = env_permutation_importance(fm, GATEnv, NNwrapper, data, env, DEV, n_repeats=3)
print(pi.round(4).head(8).to_string(index=False))

print("\n-- grad importance / gene XAI with env")
f0 = fm[0]; net = GATEnv(f0["genesize"], G, adj, geneList)
gi = env_grad_importance(net, f0["X"], f0["E"], data["Y"], env["names"], DEV)
print(gi.head(4).round(4).to_string(index=False))
print(severity_gene_importance(net, f0["X"], data["Y"], geneList, DEV, E=f0["E"]).head(3))

print("\n-- centralized with env")
rc = run_centralized_baseline(data, GATEnv, NNwrapper, adj, geneList, DEV,
     n_folds=3, epochs=5, lam=0.5, region_zscore=True, env=env, verbose=False, torch_seed=42)
print("central mcc:", np.round([f["mcc"] for f in rc], 3))

print("\n-- env only baseline")
env_only_baseline(env, data, participant_folds(labels, 5, 42))

print("\n-- DP path with env")
patch_wrapper_multitask(NNwrapper, DEV, dp_sigma=1.0, dp_per_example=True)
w = NNwrapper(GATEnv(3, G, adj, geneList))
idx = np.arange(12); from env_features import fit_env_transform
from hmp2_loader import make_node_features
X = make_node_features(raw, train_idx=idx)
w.fit([X[i] for i in idx], [data["Y"][i] for i in idx], epochs=1, batch_size=4, E=fit_env_transform(env["E_raw"], idx)[idx])
print("DP fit ok; any NaN params:", any(t.isnan(p).any().item() for p in w.model.parameters()))
