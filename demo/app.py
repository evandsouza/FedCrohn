"""
FedCrohn — live demonstration app.

Run:  streamlit run app.py
"""
import os, sys, pickle, time
import numpy as np
import pandas as pd
import streamlit as st
import plotly.graph_objects as go
import plotly.express as px

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(ROOT, "fedcrohn"))
import core  # noqa: E402

DATA = os.path.join(ROOT, "data")
ASSETS = os.path.join(ROOT, "assets")
MODELS = os.path.join(ROOT, "models")

st.set_page_config(page_title="FedCrohn Demo", page_icon="🧬", layout="wide")

SITE_ORDER = ["Cincinnati", "Cedars-Sinai", "MGH", "MGH Pediatrics"]
SEV_COLORS = ["#4C9F70", "#E3B23C", "#E07A3F", "#B23A48"]
FFQ_TEXT = {0: "Not in last 7 days", 1: "4–7 days ago", 2: "2–3 days ago",
            3: "Yesterday, 1–2×", 4: "Yesterday, 3+×"}
PRETTY = {
    "diet_red_meat": "Red meat", "diet_processed_meat": "Processed meat", "diet_fish": "Fish",
    "diet_vegetables": "Vegetables", "diet_fruits": "Fruits", "diet_whole_grains": "Whole grains",
    "diet_sweets": "Sweets", "diet_sugary_drinks": "Sugary drinks", "diet_dairy": "Dairy",
    "diet_yogurt": "Yogurt / fermented", "diet_probiotic": "Probiotic", "diet_alcohol": "Alcohol",
    "abx_current": "Antibiotics (current)", "ever_smoked": "Ever smoked",
    "childhood_smoke": "Smoke exposure as a child", "abx_before_age1": "Antibiotics before age 1",
    "abx_past_6mo": "Antibiotics, past 6 months",
}


# ════════════════════════════════════════════════════════════════════════════
# Loading (cached)
# ════════════════════════════════════════════════════════════════════════════
@st.cache_resource(show_spinner="Loading HMP2 cohort, STRING graph and environmental data…")
def load_bundle():
    b = core.load_all(DATA)
    tr, te = core.demo_split(b)
    b["tr"], b["te"] = tr, te
    return b


@st.cache_resource(show_spinner="Loading trained final model…")
def load_saved_model(_b):
    path = os.path.join(MODELS, "final_full.pkl")
    if not os.path.exists(path):
        return None
    with open(path, "rb") as f:
        ck = pickle.load(f)
    m = core.model_from_params(_b, ck["params"])
    X, E = core.features_for(_b, ck["train_idx"])
    return {"model": m, "X": X, "E": E, "ck": ck, "gene_idx": None}


@st.cache_resource(show_spinner="Scoring all unseen patients…")
def saved_batch_predictions(te):
    s = load_saved_model(load_bundle())
    P, L, _ = core.predict(s["model"], s["X"][te], s["E"][te])
    return P, L


@st.cache_resource
def load_attention():
    p = os.path.join(ASSETS, "gat_attention.npy")
    return np.load(p) if os.path.exists(p) else None


@st.cache_data
def load_results():
    r = {}
    for s in [42, 7, 123]:
        for tag in ["noenv", "env_core"]:
            r[(tag, s)] = pd.read_csv(os.path.join(ASSETS, f"{tag}_seed{s}_fold_results.csv"))
            r[(tag, s, "site")] = pd.read_csv(os.path.join(ASSETS, f"{tag}_seed{s}_per_site.csv"))
    r["envonly"] = pd.read_csv(os.path.join(ASSETS, "env_only_baseline.csv"))
    r["perm"] = pd.read_csv(os.path.join(ASSETS, "env_permutation_importance.csv"))
    return r


@st.cache_data(show_spinner="Computing severity gene attribution on held-out patients…")
def cohort_gene_attribution(_saved, te, sev_mask):
    pre = os.path.join(ASSETS, "gene_attribution.csv")
    if os.path.exists(pre):
        return pd.read_csv(pre)
    m, X, E = _saved["model"], _saved["X"], _saved["E"]
    gl = load_bundle()["geneList"]
    tot = np.zeros(len(gl)); totd = np.zeros(len(gl))
    idx = [i for i in te if sev_mask[i] > 0]
    import torch
    for i in idx:
        for head, acc in (("severity", tot), ("diagnosis", totd)):
            xb = torch.from_numpy(X[i][None]).requires_grad_(True)
            d, s = m(xb, torch.from_numpy(E[i][None]))
            (d.sum() if head == "diagnosis" else s.sum()).backward()
            acc += (xb.grad * xb).abs().sum(-1).squeeze(0).detach().numpy()
    tot /= max(len(idx), 1); totd /= max(len(idx), 1)
    df = pd.DataFrame({"gene": gl, "severity": tot, "diagnosis": totd})
    df["severity_rank"] = df.severity.rank(ascending=False).astype(int)
    df["diagnosis_rank"] = df.diagnosis.rank(ascending=False).astype(int)
    return df.sort_values("severity", ascending=False).reset_index(drop=True)


b = load_bundle()
d, env = b["data"], b["env"]
labels = d["labels"]
Y = d["Y"]
y_diag = np.array([y[0] for y in Y]); y_sev = np.array([y[1] for y in Y]); s_mask = np.array([y[2] for y in Y])
saved = load_saved_model(b)
res = load_results()

# ════════════════════════════════════════════════════════════════════════════
# Header + module integration
# ════════════════════════════════════════════════════════════════════════════
st.title("FedCrohn")
st.markdown("**Federated, severity-aware Graph Attention Network for Crohn's disease, with environmental factors**  \n"
            "4 hospitals train one model together — patient data never leaves the hospital.")

with st.expander("How the modules fit together (module integration)", expanded=False):
    st.graphviz_chart("""
    digraph G { rankdir=LR; node [shape=box, style="rounded,filled", fillcolor="#F4F6F8", fontname="Helvetica", fontsize=11];
      data [label="① Data module\\nHMP2 RNA-seq + metadata\\nlabels, sites, folds"];
      ggraph [label="② Gene graph module\\nSTRING v12 PPI\\n691 genes"];
      envm [label="③ Environment module\\n17 exposures → 21-d vector"];
      gat [label="④ GAT encoder\\nattention over PPI neighbours"];
      fuse [label="⑤ Fusion + heads\\ndiagnosis + CORAL severity"];
      fl [label="⑥ Federated module\\n4 hospital clients + FedAvg\\n(optional DP)", fillcolor="#E8F1FB"];
      xai [label="⑦ XAI module\\ngene + env attribution"];
      out [label="Prediction\\nCrohn's? Severity level?", fillcolor="#EAF6EE"];
      data -> gat; ggraph -> gat; data -> envm; gat -> fuse; envm -> fuse; fuse -> fl; fl -> fuse [style=dashed, label="global weights"];
      fuse -> out; fuse -> xai; }
    """)

tabs = st.tabs(["① Data", "② Gene graph", "③ Federated training (live)",
                "④ Predict a patient", "⑤ Explainability", "⑥ Results"])

# ════════════════════════════════════════════════════════════════════════════
# ① DATA
# ════════════════════════════════════════════════════════════════════════════
with tabs[0]:
    st.subheader("Data module: HMP2 cohort across 4 hospitals")
    c = st.columns(5)
    c[0].metric("Biopsy samples", len(labels))
    c[1].metric("Patients", labels["Participant ID"].nunique())
    c[2].metric("Hospitals (FL clients)", labels.site.nunique())
    c[3].metric("Severity-labelled (SES-CD)", int(s_mask.sum()))
    c[4].metric("Genes per sample", len(b["geneList"]))

    left, right = st.columns(2)
    with left:
        st.markdown("**Diagnosis by hospital**")
        dx = labels.assign(dx=np.where(y_diag == 1, "Crohn's", "Not Crohn's (UC / control)"))
        tab = dx.groupby(["site", "dx"]).size().reset_index(name="n")
        fig = px.bar(tab, x="site", y="n", color="dx", barmode="stack",
                     category_orders={"site": SITE_ORDER},
                     color_discrete_sequence=["#3B6EA8", "#B8C4D6"])
        fig.update_layout(height=340, legend_title=None, xaxis_title=None, yaxis_title="samples",
                          margin=dict(t=10, b=10))
        st.plotly_chart(fig, width="stretch")
    with right:
        st.markdown("**Severity mix differs by hospital (Non-IID)**")
        sv = labels[s_mask > 0].assign(level=[core.SEV_NAMES[int(v)] for v in y_sev[s_mask > 0]])
        tab = sv.groupby(["site", "level"]).size().reset_index(name="n")
        tab["share"] = tab.n / tab.groupby("site").n.transform("sum") * 100
        fig = px.bar(tab, x="site", y="share", color="level", barmode="stack",
                     category_orders={"site": SITE_ORDER, "level": core.SEV_NAMES},
                     color_discrete_sequence=SEV_COLORS)
        fig.update_layout(height=340, legend_title=None, xaxis_title=None, yaxis_title="% of labelled CD samples",
                          margin=dict(t=10, b=10))
        st.plotly_chart(fig, width="stretch")
    st.caption("Each hospital has a different patient mix, so federated averaging must reconcile different "
               "distributions — the Non-IID setting.")

    st.markdown("**Environmental features (from HMP2 questionnaires)**")
    n_exp = env["n_exposures"]
    cov = 1 - np.isnan(env["E_raw"][:, :n_exp]).mean(0)
    st.dataframe(pd.DataFrame({
        "Exposure": [PRETTY.get(n, n) for n in env["names"][:n_exp]],
        "Source": ["Stool visit nearest the biopsy (≤3 weeks)" if (n.startswith("diet") or n == "abx_current")
                   else "Baseline questionnaire" for n in env["names"][:n_exp]],
        "Coverage": [f"{100*v:.0f}%" for v in cov]}), hide_index=True, width="stretch", height=300)

# ════════════════════════════════════════════════════════════════════════════
# ② GENE GRAPH
# ════════════════════════════════════════════════════════════════════════════
with tabs[1]:
    st.subheader("Gene graph module: STRING v12 protein–protein interactions")
    import networkx as nx
    A = b["adj"].copy(); np.fill_diagonal(A, 0)
    G = nx.from_numpy_array((A > 0).astype(int))
    G = nx.relabel_nodes(G, dict(enumerate(b["geneList"])))
    c = st.columns(4)
    c[0].metric("Genes (nodes)", G.number_of_nodes())
    c[1].metric("Interactions (edges)", G.number_of_edges())
    c[2].metric("Density", f"{nx.density(G)*100:.1f}%")
    c[3].metric("Edge threshold", "STRING score ≥ 700")

    mode = st.radio("Show", ["Neighbourhood of a gene + GAT attention", "Most connected genes"], horizontal=True)
    if mode == "Most connected genes":
        k = st.slider("Number of genes", 15, 60, 35)
        nodes = [n for n, _ in sorted(G.degree, key=lambda x: -x[1])[:k]]
    else:
        default = b["geneList"].index("NOD2") if "NOD2" in b["geneList"] else 0
        g0 = st.selectbox("Gene", b["geneList"], index=default)
        nodes = [g0] + list(G.neighbors(g0))
    H = G.subgraph(nodes)
    pos = nx.spring_layout(H, seed=3, k=0.6)
    ex, ey = [], []
    for u, v in H.edges():
        ex += [pos[u][0], pos[v][0], None]; ey += [pos[u][1], pos[v][1], None]
    deg = dict(G.degree)
    attn = load_attention()
    if mode != "Most connected genes":
        gpos = {g: k for k, g in enumerate(b["geneList"])}
        nb = [n for n in H.nodes if n != g0]
    fig = go.Figure([
        go.Scatter(x=ex, y=ey, mode="lines", line=dict(color="#C7CED8", width=1), hoverinfo="none"),
        go.Scatter(x=[pos[n][0] for n in H], y=[pos[n][1] for n in H], mode="markers+text",
                   text=list(H.nodes), textposition="top center", textfont=dict(size=12),
                   marker=dict(size=[8 + 1.2 * min(deg[n], 30) for n in H],
                               color=["#B23A48" if (mode != "Most connected genes" and n == g0) else "#3B6EA8"
                                      for n in H]),
                   hovertext=[f"{n}: {deg[n]} interactions" for n in H], hoverinfo="text")])
    fig.update_layout(height=560, showlegend=False, xaxis=dict(visible=False), yaxis=dict(visible=False),
                      margin=dict(t=10, b=10, l=10, r=10), plot_bgcolor="white")
    st.plotly_chart(fig, width="stretch")
    if mode != "Most connected genes" and attn is not None:
        row = attn[gpos[g0]]
        ids = [gpos[g0]] + [gpos[n] for n in nb]
        rel = row[ids] * len(ids)              # 1.00 = equal share among the gene's neighbours
        st.markdown(f"**GAT attention from the trained final model:** how much **{g0}** attends to each "
                    f"interaction partner, relative to an equal share (1.00 = equal). Mean over the 54 unseen patients.")
        df_att = pd.DataFrame({"partner": [f"{g0} (self)"] + nb, "relative attention": rel}) \
            .sort_values("relative attention")
        fig2 = px.bar(df_att.tail(15), x="relative attention", y="partner", orientation="h",
                      color_discrete_sequence=["#E07A3F"])
        fig2.add_vline(x=1.0, line_dash="dash", line_color="black")
        fig2.update_layout(height=60 + 24 * min(len(df_att), 15), margin=dict(t=10, b=10), yaxis_title=None,
                           xaxis=dict(range=[0.9, max(1.1, float(rel.max()) + 0.02)]))
        st.plotly_chart(fig2, width="stretch")
        spread = (rel.max() - rel.min()) * 100
        st.caption(f"Attention for {g0} varies by only {spread:.1f}% across its partners: on this small cohort "
                   f"the trained GAT spreads attention almost evenly, so it behaves close to a graph convolution. "
                   f"Gene-level explanations therefore come from gradient attribution (tab ⑤), not attention.")
    st.caption("Each patient is this graph with their own expression values on every gene. The GAT learns "
               "how much each gene should listen to each of its interaction partners — that learned weighting "
               "is the attention shown above.")

# ════════════════════════════════════════════════════════════════════════════
# ③ FEDERATED TRAINING (LIVE)
# ════════════════════════════════════════════════════════════════════════════
with tabs[2]:
    st.subheader("Federated module: 4 hospitals train one model without sharing patient data")
    st.info("**Live demo configuration:** the 100 most severity-related genes (selected on training patients "
            "only) so training runs in seconds on a laptop. Reported results (tab ⑥) come from the full "
            "691-gene runs on a GPU.", icon="ℹ️")
    mode = st.radio("Training mode", ["Federated: 4 hospitals, data stays local",
                                      "Centralized: pool all hospitals' data (no privacy, for comparison)"],
                    horizontal=True)
    centralized = mode.startswith("Centralized")
    cc = st.columns([1, 1, 1.2, 1.3])
    rounds = cc[0].slider("Federated rounds", 1, 8, 4)
    epochs = cc[1].slider("Local epochs per round", 1, 30, 10)
    with cc[2]:
        use_dp = st.toggle("Differential privacy", value=False, disabled=centralized,
                           help="DP-SGD at every hospital: each patient's gradient is clipped, then Gaussian "
                                "noise is added before the update leaves the hospital.")
        sigma = st.slider("Noise multiplier σ", 0.3, 3.0, 1.0, 0.1, disabled=not use_dp or centralized)
    go_btn = cc[3].button("▶  Start training", type="primary", width="stretch")
    if use_dp and not centralized:
        st.caption("DP clips and noises every patient's gradient individually, so it trains several "
                   "times slower. Try 3 rounds × 5 epochs.")

    if go_btn:
        gi = core.top_gene_idx(b, b["tr"], 100)
        dp = sigma if (use_dp and not centralized) else 0.0
        names_run = ["All hospitals (pooled)"] if centralized else SITE_ORDER
        cards = st.columns(len(names_run))
        boxes = {s: cards[i].empty() for i, s in enumerate(names_run)}
        server = st.empty()
        chart = st.empty()
        logbox = st.container(height=220)
        hist = []

        def card(box, site, status, n=None, sev=None, color="#F4F6F8"):
            icon = "🗄️" if site.startswith("All") else "🏥"
            box.markdown(f"<div style='background:{color};padding:12px;border-radius:10px;"
                         f"border:1px solid #DDE3EA'><b>{icon} {site}</b><br>"
                         f"<span style='font-size:0.85em'>{n} patients · {sev} with SES-CD</span><br>"
                         f"{status}</div>", unsafe_allow_html=True)

        meta = {}
        for ev in core.federated_training(b, b["tr"], b["te"], rounds=rounds, epochs=epochs, gene_idx=gi,
                                          dp_sigma=dp, centralized=centralized):
            if ev["type"] == "start":
                meta = ev
                for s in names_run:
                    card(boxes[s], s, "⏳ waiting for global model", ev["clients"].get(s), ev["sev"].get(s))
                if centralized:
                    server.markdown("**🗄️ Central server** holds every hospital's patient data in one place "
                                    "(not allowed in practice — shown only as the accuracy reference).")
                else:
                    dp_txt = (f" · **DP on:** σ = {dp:.1f}, clip = 1.0 → privacy budget **ε = {ev['epsilon']:.1f}** "
                              f"(δ = 10⁻⁵, RDP accountant, smallest hospital)" if dp > 0 else "")
                    server.markdown(f"**🖥️ Aggregation server** — global model with {ev['n_params']:,} "
                                    f"parameters sent to all hospitals.{dp_txt}")
            elif ev["type"] == "client":
                s = ev["client"]
                card(boxes[s], s, f"✅ round {ev['round']}: trained" + (" (DP noised)" if dp > 0 else "")
                     + ("" if centralized else ", sent weights"), meta["clients"][s], meta["sev"][s], "#EAF6EE")
                if centralized:
                    logbox.markdown(f"`round {ev['round']}` trained on **{ev['n']} pooled patients** from all "
                                    f"4 hospitals")
                else:
                    logbox.markdown(f"`round {ev['round']}` **{s} → server:** {ev['tensors']} weight tensors "
                                    f"({ev['values']:,} numbers, {ev['mb']:.2f} MB)"
                                    + (" · clipped + noised" if dp > 0 else "") + " · **0 patient records**")
            elif ev["type"] == "round":
                hist.append(ev)
                if not centralized:
                    server.markdown(f"**🖥️ Aggregation server** — round {ev['round']}: FedAvg combined "
                                    f"{len(names_run)} updates (weighted by patients; severity head by "
                                    f"SES-CD-labelled patients) → new global model evaluated on "
                                    f"{len(b['te'])} unseen patients."
                                    + (f" · ε = {meta['epsilon']:.1f}" if dp > 0 else ""))
                h = pd.DataFrame(hist)
                fig = go.Figure()
                fig.add_scatter(x=h["round"], y=h["auc"], name="Diagnosis AUC", mode="lines+markers")
                fig.add_scatter(x=h["round"], y=h["spearman"], name="Severity Spearman ρ", mode="lines+markers")
                fig.update_layout(height=300, xaxis_title="round", yaxis_title="score on unseen patients",
                                  xaxis=dict(dtick=1), margin=dict(t=10, b=10), legend=dict(orientation="h"))
                chart.plotly_chart(fig, width="stretch", key=f"live_{ev['round']}")
                if not centralized:
                    for s in names_run:
                        card(boxes[s], s, f"⬇️ received global model (round {ev['round']})",
                             meta["clients"][s], meta["sev"][s])
            elif ev["type"] == "done":
                label = ("Centralized" if centralized else "Federated") + (f" + DP (σ={dp:.1f})" if dp > 0 else "")
                st.session_state["live"] = {"params": ev["params"], "gene_idx": gi, "rounds": rounds,
                                            "epochs": epochs, "label": label}
                last = hist[-1]
                st.session_state.setdefault("runs", []).append({
                    "Run": label, "Rounds × epochs": f"{rounds} × {epochs}",
                    "ε (privacy)": f"{meta['epsilon']:.1f}" if dp > 0 else ("— (no privacy)" if centralized else "∞ (no DP)"),
                    "Diagnosis AUC": round(last["auc"], 3), "Severity ρ": round(last["spearman"], 3),
                    "Severity MAE": round(last["mae"], 3)})
        st.success(f"Training finished ({st.session_state['live']['label']}). This model is now available "
                   f"in tab ④ (choose “Model trained live”).")
        if not centralized:
            st.markdown("**Privacy check:** across the whole run, hospitals sent only model weights. "
                        "No expression values, labels or questionnaire answers left any hospital.")

    if st.session_state.get("runs"):
        st.markdown("**Compare your runs** (same 54 unseen patients, same 100 genes)")
        st.dataframe(pd.DataFrame(st.session_state["runs"]), hide_index=True, width="stretch")
        st.caption("Try: Federated vs Centralized (the cost of keeping data local) and Federated vs "
                   "Federated + DP (the cost of formal privacy). Single short runs are noisy — the 15-fold "
                   "GPU results are in tab ⑥.")

# ════════════════════════════════════════════════════════════════════════════
# ④ PREDICT A PATIENT
# ════════════════════════════════════════════════════════════════════════════
with tabs[3]:
    st.subheader("Prediction: diagnosis + severity for an unseen patient")
    options = []
    if saved is not None:
        options.append("Final model (691 genes, pre-trained)")
    if "live" in st.session_state:
        options.append("Model trained live (tab ③)")
    if not options:
        st.warning("No model available yet. Train one in tab ③.")
    else:
        which = st.radio("Model", options, horizontal=True)
        if which.startswith("Final"):
            M, X, E, gi = saved["model"], saved["X"], saved["E"], None
            ck = saved["ck"]
            st.caption(f"Federated across 4 hospitals: {ck['rounds']} rounds × {ck['epochs']} local epochs. "
                       f"These {len(b['te'])} test patients were never seen in training.")
        else:
            L = st.session_state["live"]; gi = L["gene_idx"]
            M = core.model_from_params(b, L["params"], gi)
            X, E = core.features_for(b, b["tr"], gi)
        gl_used = b["geneList"] if gi is None else [b["geneList"][i] for i in gi]

        te = b["te"]
        def lab(i):
            r = labels.iloc[i]
            dx = "Crohn's" if y_diag[i] else ("UC" if r.diagnosis == "UC" else "Control")
            sev = f", {core.SEV_NAMES[y_sev[i]]}" if s_mask[i] else ""
            return f"{r['External ID']} — {r.site} — {dx}{sev}"
        only_cd = st.checkbox("Only Crohn's patients with an SES-CD score", value=True)
        pool = [i for i in te if (s_mask[i] > 0 or not only_cd)]
        i = st.selectbox("Unseen test patient", pool, format_func=lab)

        p, lvl, probs = core.predict(M, X[[i]], E[[i]])
        p, lvl, probs = float(p[0]), int(lvl[0]), probs[0]

        a, bcol, ccol = st.columns([1, 1.2, 1.3])
        with a:
            st.markdown("**Diagnosis**")
            fig = go.Figure(go.Indicator(mode="gauge+number", value=p * 100, number={"suffix": "%"},
                                         title={"text": "P(Crohn's disease)"},
                                         gauge={"axis": {"range": [0, 100]},
                                                "bar": {"color": "#3B6EA8"},
                                                "threshold": {"line": {"color": "black", "width": 2}, "value": 50}}))
            fig.update_layout(height=230, margin=dict(t=40, b=0, l=20, r=20))
            st.plotly_chart(fig, width="stretch")
            truth = "Crohn's" if y_diag[i] else "Not Crohn's"
            pred = "Crohn's" if p >= 0.5 else "Not Crohn's"
            st.markdown(f"Predicted **{pred}** · actual **{truth}** {'✅' if pred == truth else '❌'}")
        with bcol:
            st.markdown("**Severity (CORAL ordinal head)**")
            fig = go.Figure(go.Bar(x=core.SEV_NAMES, y=probs * 100, marker_color=SEV_COLORS,
                                   text=[f"{v*100:.0f}%" for v in probs], textposition="outside"))
            fig.update_layout(height=230, yaxis=dict(range=[0, 110], title="probability %"),
                              margin=dict(t=10, b=0))
            st.plotly_chart(fig, width="stretch")
            if s_mask[i]:
                ok = "✅ exact" if lvl == y_sev[i] else ("≈ one level off" if abs(lvl - y_sev[i]) == 1 else "❌")
                st.markdown(f"Predicted **{core.SEV_NAMES[lvl]}** ({core.SEV_RANGES[lvl]}) · "
                            f"actual **{core.SEV_NAMES[y_sev[i]]}** {ok}")
            else:
                st.markdown(f"Predicted **{core.SEV_NAMES[lvl]}** · no SES-CD (not applicable)")
        with ccol:
            st.markdown("**Environmental profile (model input)**")
            n_exp = env["n_exposures"]; raw = env["E_raw"][i]
            rows = []
            for j, n in enumerate(env["names"][:n_exp]):
                v = raw[j]
                if np.isnan(v):
                    txt = "not recorded"
                elif n.startswith("diet"):
                    txt = FFQ_TEXT.get(int(v), str(v))
                else:
                    txt = "Yes" if v >= 0.5 else "No"
                rows.append((PRETTY.get(n, n), txt))
            st.dataframe(pd.DataFrame(rows, columns=["Exposure", "Answer"]), hide_index=True,
                         width="stretch", height=230)

        st.markdown("**Why? Genes that drove this patient's severity prediction** (gradient × input)")
        top = core.patient_gene_attribution(M, X[i], E[i], "severity", 12, gl_used)
        fig = px.bar(pd.DataFrame(top, columns=["gene", "attribution"])[::-1], x="attribution", y="gene",
                     orientation="h", color_discrete_sequence=["#E07A3F"])
        fig.update_layout(height=360, margin=dict(t=10, b=10), yaxis_title=None)
        st.plotly_chart(fig, width="stretch")

        with st.expander("Batch view: all unseen test patients"):
            if which.startswith("Final"):
                P, Lv = saved_batch_predictions(b["te"])
            else:
                P, Lv, _ = core.predict(M, X[te], E[te])
            df = pd.DataFrame({"patient": labels["External ID"].values[te], "hospital": labels.site.values[te],
                               "P(Crohn's)": P.round(2), "actual Crohn's": y_diag[te].astype(bool),
                               "pred severity": [core.SEV_NAMES[v] for v in Lv],
                               "actual severity": [core.SEV_NAMES[y_sev[k]] if s_mask[k] else "—" for k in te]})
            st.dataframe(df, hide_index=True, width="stretch")
            from sklearn.metrics import roc_auc_score
            m = s_mask[te] > 0
            from scipy.stats import spearmanr
            st.caption(f"On these {len(te)} unseen patients: diagnosis AUC {roc_auc_score(y_diag[te], P):.2f}; "
                       f"severity Spearman ρ {spearmanr(Lv[m], y_sev[te][m]).correlation:.2f} "
                       f"({m.sum()} with SES-CD). One fold only — see tab ⑥ for the 15-fold results.")

# ════════════════════════════════════════════════════════════════════════════
# ⑤ EXPLAINABILITY
# ════════════════════════════════════════════════════════════════════════════
with tabs[4]:
    st.subheader("Explainability module")
    left, right = st.columns(2)
    with left:
        st.markdown("**Genes the severity head relies on** (held-out Crohn's patients)")
        if saved is None:
            st.warning("Final model not available.")
        else:
            ga = cohort_gene_attribution(saved, b["te"], s_mask)
            top = ga.head(15).copy()
            top["severity-specific"] = np.where(top.diagnosis_rank > 50, "yes", "")
            top = top[::-1]
            fig = go.Figure(go.Bar(x=top.severity, y=top.gene, orientation="h",
                                   marker_color=["#B23A48" if v == "yes" else "#E07A3F"
                                                 for v in top["severity-specific"]]))
            fig.update_layout(height=460, margin=dict(t=10, b=10), yaxis_title=None,
                              xaxis_title="mean |gradient × input|")
            st.plotly_chart(fig, width="stretch")
            st.caption("Ranked by importance. Red = in the severity top 15 but outside the diagnosis top 50: genes that track "
                       "how active the disease is rather than whether it is present.")
    with right:
        st.markdown("**Which environmental factors matter?** (held-out permutation importance, 15 folds)")
        pi = res["perm"].copy()
        pi["Exposure"] = [PRETTY.get(n, n) for n in pi.exposure]
        pi = pi.sort_values("sev_rho_drop")
        fig = go.Figure(go.Bar(x=pi.sev_rho_drop, y=pi.Exposure, orientation="h",
                               error_x=dict(type="data", array=pi.sev_rho_drop_std, color="#9AA5B1"),
                               marker_color=["#3B6EA8" if v > 0 else "#B8C4D6" for v in pi.sev_rho_drop]))
        fig.add_vline(x=0, line_color="black", line_width=1)
        fig.update_layout(height=460, margin=dict(t=10, b=10), xaxis_title="drop in severity ρ when shuffled",
                          yaxis_title=None)
        st.plotly_chart(fig, width="stretch")
        st.caption("Bars are means; whiskers are ±1 SD across folds and repeats. Every factor's whisker "
                   "crosses zero, so no single exposure has a reliable effect on this cohort.")

# ════════════════════════════════════════════════════════════════════════════
# ⑥ RESULTS
# ════════════════════════════════════════════════════════════════════════════
with tabs[5]:
    st.subheader("Final results: 3 seeds × 5 participant-level folds (Kaggle GPU runs)")
    a = pd.concat([res[("noenv", s)] for s in [42, 7, 123]])
    e = pd.concat([res[("env_core", s)] for s in [42, 7, 123]])
    eo = res["envonly"]
    from scipy.stats import wilcoxon
    rows = []
    for k, name in [("mcc", "Diagnosis MCC"), ("auc", "Diagnosis AUC"), ("sev_spearman", "Severity Spearman ρ"),
                    ("sev_qwk", "Severity QWK"), ("sev_mae_levels", "Severity MAE (lower is better)")]:
        dlt = e[k].values - a[k].values
        better = (dlt < 0) if "mae" in k else (dlt > 0)
        rows.append({"Metric": name, "Severity-only": f"{a[k].mean():.3f}", "Severity + env": f"{e[k].mean():.3f}",
                     "Env only": f"{eo[k].mean():.3f}", "Env better in": f"{better.sum()}/15",
                     "p (Wilcoxon)": f"{wilcoxon(dlt).pvalue:.2f}"})
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
    st.caption(f"Majority-class MAE baseline: {a.sev_mae_majority_baseline.mean():.3f}. Both models beat it. "
               "Adding environmental factors gives a small, non-significant improvement (all p > 0.3).")

    st.markdown("**Per hospital (Non-IID), averaged over 3 seeds**")
    ps = []
    for tag, nm in [("noenv", "Severity-only"), ("env_core", "Severity + env")]:
        x = pd.concat([res[(tag, s, "site")] for s in [42, 7, 123]]).groupby("site")[
            ["n_sev", "mcc", "sev_rho", "sev_mae", "sev_mae_base"]].mean().reset_index()
        x["model"] = nm; ps.append(x)
    ps = pd.concat(ps)
    fig = px.bar(ps, x="site", y="sev_mae", color="model", barmode="group",
                 category_orders={"site": SITE_ORDER}, color_discrete_sequence=["#B8C4D6", "#3B6EA8"])
    base = ps.drop_duplicates("site")
    fig.add_scatter(x=base.site, y=base.sev_mae_base, mode="markers", name="site baseline (majority)",
                    marker=dict(symbol="line-ew", size=40, line=dict(width=3, color="black")))
    fig.update_layout(height=380, yaxis_title="severity MAE (lower is better)", xaxis_title=None,
                      margin=dict(t=10, b=10), legend=dict(orientation="h"))
    st.plotly_chart(fig, width="stretch")
    st.caption("Only Cedars-Sinai reaches its own baseline; FedAvg drifts toward the remission-dominated "
               "hospitals. This Non-IID effect is the main limit on pooled performance.")
