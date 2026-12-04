"""Precompute cohort-level severity gene attribution for the saved final model (tab 5)."""
import sys, os, pickle
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT + "/fedcrohn")
import numpy as np, pandas as pd, torch, core
b = core.load_all(ROOT + "/data")
ck = pickle.load(open(ROOT + "/models/final_full.pkl", "rb"))
assert not ck.get("placeholder"), "still the placeholder checkpoint"
m = core.model_from_params(b, ck["params"]); X, E = core.features_for(b, ck["train_idx"])
s_mask = np.array([y[2] for y in b["data"]["Y"]])
gl = b["geneList"]; tot = np.zeros(len(gl)); totd = np.zeros(len(gl))
idx = [i for i in ck["test_idx"] if s_mask[i] > 0]
for i in idx:
    for head, acc in (("severity", tot), ("diagnosis", totd)):
        xb = torch.from_numpy(X[i][None]).requires_grad_(True)
        d, s = m(xb, torch.from_numpy(E[i][None]))
        (d.sum() if head == "diagnosis" else s.sum()).backward()
        acc += (xb.grad * xb).abs().sum(-1).squeeze(0).detach().numpy()
tot /= len(idx); totd /= len(idx)
df = pd.DataFrame({"gene": gl, "severity": tot, "diagnosis": totd})
df["severity_rank"] = df.severity.rank(ascending=False).astype(int)
df["diagnosis_rank"] = df.diagnosis.rank(ascending=False).astype(int)
df.sort_values("severity", ascending=False).to_csv(ROOT + "/assets/gene_attribution.csv", index=False)
P, L, _ = core.predict(m, X[ck["test_idx"]], E[ck["test_idx"]])
from sklearn.metrics import roc_auc_score
from scipy.stats import spearmanr
yd = np.array([y[0] for y in b["data"]["Y"]])[ck["test_idx"]]; ys = np.array([y[1] for y in b["data"]["Y"]])[ck["test_idx"]]
mm = s_mask[ck["test_idx"]] > 0
print("test AUC", round(roc_auc_score(yd, P), 3), "| sev rho", round(spearmanr(L[mm], ys[mm]).correlation, 3),
      "| pred levels", np.bincount(L, minlength=4), "| top sev genes", df.sort_values("severity", ascending=False).gene.head(8).tolist())

# Mean second-layer GAT attention over held-out patients (tab 2)
A = core.mean_attention(m, X, E, ck["test_idx"])
np.save(ROOT + "/assets/gat_attention.npy", A.astype(np.float32))
print("attention saved", A.shape)
