"""
env_features.py — real environmental exposures for the HMP2 cohort.

Replaces the random placeholder env vectors from the Env-factors-testing
branch with values read from the HMP2 metadata itself.

Why a lookup is needed
----------------------
Environmental answers are NOT on the host_transcriptomics rows:
  * the diet questionnaire (FFQ) and current antibiotic use are recorded at
    stool-collection visits (metagenomics / metabolomics / ... rows);
  * smoking and early-life exposures come from a one-off baseline
    questionnaire (host_genome / serology / methylome rows).

So, per biopsy sample:
  * visit-level items -> value from the SAME participant's visit nearest in
    week_num to the biopsy (all 247 dated biopsies have one within 3 weeks);
  * baseline items    -> the participant's single recorded answer.

Leakage
-------
build_env_features() reads no labels, so its output is label-free. Imputation
and scaling are fitted per fold on training rows only, in fit_env_transform().
Missing-value indicator columns are chosen from the whole-cohort missingness
pattern; that uses no labels and keeps env_dim fixed across folds, which the
model needs (env_dim is set once when the heads are attached).

Deliberately EXCLUDED
---------------------
  * BMI / weight             — changed by the disease itself (weight loss).
  * Immunosuppressants, etc. — treatment, which tracks severity directly.
Including either would let the env branch read disease state back out,
rather than measure exposure.
"""

import numpy as np
import pandas as pd

PART_COL = "Participant ID"
ID_COL   = "External ID"
WEEK_COL = "week_num"

# Rows that record the stool-visit questionnaire (diet, current antibiotics).
STOOL_TYPES = ["metagenomics", "metatranscriptomics", "viromics",
               "metabolomics", "proteomics", "stool_16S"]

# ── Diet questionnaire (FFQ): "how recently did you eat X" -> ordinal ────────
FFQ_MAP = {
    "No, I did not consume these products in the last 7 days": 0.0,
    "Within the past 4 to 7 days": 1.0,
    "Within the past 2 to 3 days": 2.0,
    "Yesterday, 1 to 2 times": 3.0,
    "Yesterday, 3 or more times": 4.0,
}

# Literature-backed IBD dietary exposures (meat, fibre, sugar, fermented
# foods). "full" uses all 21 FFQ items instead.
FFQ_CORE = {
    "diet_red_meat":       "Red meat (beef, hamburger, pork, lamb)",
    "diet_processed_meat": "Processed meat (other red or white meat such as lunch meat, ham, salami, bologna",
    "diet_fish":           "Fish (fish nuggets, breaded fish, fish cakes, salmon, tuna, etc.)",
    "diet_vegetables":     "Vegetables (salad, tomatoes, onions, greens, carrots, peppers, green beans, etc)",
    "diet_fruits":         "Fruits (no juice) (Apples, raisins, bananas, oranges, strawberries, blueberries",
    "diet_whole_grains":   "Whole grains (wheat, oats, brown rice, rye, quinoa, wheat bread, wheat pasta)",
    "diet_sweets":         "Sweets (pies, jam, chocolate, cake, cookies, etc.)",
    "diet_sugary_drinks":  "Soft drinks, tea or coffee with sugar (corn syrup, maple syrup, cane sugar, etc)",
    "diet_dairy":          "Dairy (milk, cream, ice cream, cheese, cream cheese)",
    "diet_yogurt":         "Yogurt or other foods containing active bacterial cultures (kefir, sauerkraut)",
    "diet_probiotic":      "Probiotic",
    "diet_alcohol":        "Alcohol (beer, brandy, spirits, hard liquor, wine, aperitif, etc.)",
}

FFQ_EXTRA = {
    "diet_diet_drinks":    "Diet soft drinks, tea or coffee with sugar (Stevia, Equal, Splenda etc)",
    "diet_fruit_juice":    "Fruit juice (orange, apple, cranberry, prune etc.)",
    "diet_water":          "Water",
    "diet_beans":          "Beans (tofu, soy, soy burgers, lentils, Mexican beans, lima beans etc)",
    "diet_starch":         "Starch (white rice, bread, pizza, potatoes, yams, cereals, pancakes, etc.)",
    "diet_eggs":           "Eggs",
    "diet_white_meat":     "White meat (chicken, turkey, etc.)",
    "diet_shellfish":      "Shellfish (shrimp, lobster, scallops, etc.)",
    "diet_tea_coffee":     "Tea or coffee no sugar and no sugar replacement",
}

# ── Visit-level binary: current antibiotic use ───────────────────────────────
VISIT_BINARY = {
    "abx_current": ("Antibiotics", {"Yes": 1.0, "No": 0.0}),
}

# ── Baseline questionnaire (one answer per participant) ──────────────────────
# "Not sure" -> missing, not 0: an unsure answer is not a "no".
BASELINE = {
    "ever_smoked":     ("smoking status",
                        {"Current smoker": 1.0, "Former smoker": 1.0,
                         "Never smoked": 0.0}),
    "childhood_smoke": ("Were you exposed to cigarette smoke as a child?",
                        {"Yes": 1.0, "No": 0.0}),
    "abx_before_age1": ("Were you treated with antibiotics before the age of one?",
                        {"Yes": 1.0, "No": 0.0}),
    "abx_past_6mo":    ("In the past 6 months, have you used antibiotics?",
                        {"Yes": 1.0, "No": 0.0}),
}


def _feature_spec(feature_set):
    if feature_set == "core":
        ffq = dict(FFQ_CORE)
    elif feature_set == "full":
        ffq = {**FFQ_CORE, **FFQ_EXTRA}
    else:
        raise ValueError("feature_set must be 'core' or 'full'")
    return ffq


def _nearest_visit_value(src, week):
    """src: DataFrame[week_num, value] for one participant, value non-null."""
    if len(src) == 0:
        return np.nan, np.nan
    if week != week:                       # biopsy has no week_num (5 samples)
        r = src.sort_values(WEEK_COL).iloc[0]
        return r["value"], np.nan
    gap = (src[WEEK_COL] - week).abs()
    i = gap.idxmin()
    return src.loc[i, "value"], float(gap.loc[i])


def build_env_features(meta_path, labels, feature_set="core",
                       max_gap_weeks=8, verbose=True):
    """
    Returns a dict:
        E_raw      [n_samples, d] float32, NaN where missing
        names      list of d feature names (missing-indicators end in '_missing')
        dim        d
        gap_weeks  per-sample max visit gap used for the visit-level items

    `labels` is data["labels"] from build_hmp2_dataset(), so rows line up with
    raw_counts / X exactly. Only ID / participant columns are read from it.

    max_gap_weeks: visit-level values from a visit further than this from the
    biopsy are treated as missing (none are, at the default, in HMP2).
    """
    meta = pd.read_csv(meta_path, low_memory=False)
    ffq  = _feature_spec(feature_set)

    tx = meta[meta.data_type == "host_transcriptomics"].set_index(ID_COL)
    weeks = tx.loc[labels[ID_COL].values, WEEK_COL].values
    parts = labels[PART_COL].values

    cols, names = [], []

    # visit-level items: nearest visit in time
    visit_items = [(n, c, FFQ_MAP) for n, c in ffq.items()] + \
                  [(n, c, m) for n, (c, m) in VISIT_BINARY.items()]
    # Visit-level answers are read from stool-visit rows only. Biopsy rows
    # carry a default "No" for Antibiotics on all 252 samples, so letting them
    # count as the nearest visit would silently zero that feature.
    stool = meta[meta.data_type.isin(STOOL_TYPES)]
    gaps = np.zeros(len(labels))
    for name, col, mapping in visit_items:
        v = stool[[PART_COL, WEEK_COL, col]].copy()
        v["value"] = v[col].map(mapping)
        v = v[v["value"].notna()]
        by_part = {p: g[[WEEK_COL, "value"]] for p, g in v.groupby(PART_COL)}

        out = np.full(len(labels), np.nan)
        for i, (p, w) in enumerate(zip(parts, weeks)):
            val, gap = _nearest_visit_value(by_part.get(p, v.iloc[:0]), w)
            if gap == gap and gap > max_gap_weeks:
                val = np.nan
            out[i] = val
            if gap == gap:
                gaps[i] = max(gaps[i], gap)
        cols.append(out); names.append(name)

    # baseline items: one answer per participant
    for name, (col, mapping) in BASELINE.items():
        v = meta[[PART_COL, col]].copy()
        v["value"] = v[col].map(mapping)
        per_part = v.dropna(subset=["value"]).groupby(PART_COL)["value"].first()
        cols.append(np.array([per_part.get(p, np.nan) for p in parts]))
        names.append(name)

    E = np.stack(cols, axis=1).astype(np.float32)

    # Drop exposures with no variation in this cohort — they carry no signal.
    keep = [j for j in range(E.shape[1])
            if len(np.unique(E[~np.isnan(E[:, j]), j])) > 1]
    dropped = [names[j] for j in range(E.shape[1]) if j not in keep]
    E, names = E[:, keep], [names[j] for j in keep]
    cols = [cols[j] for j in keep]
    if verbose and dropped:
        print(f"  dropped constant exposure(s): {dropped}")

    # Missingness indicators for any column with missing values in the cohort.
    # Label-free, so safe to decide on the whole cohort; keeps d fixed.
    miss_cols = [j for j in range(E.shape[1]) if np.isnan(E[:, j]).any()]
    if miss_cols:
        M = np.isnan(E[:, miss_cols]).astype(np.float32)
        # keep NaN in value columns (imputed per fold); indicators are complete
        E = np.concatenate([E, M], axis=1)
        names += [names[j] + "_missing" for j in miss_cols]

    if verbose:
        n_val = len(cols)
        print(f"env features ({feature_set}): {n_val} exposures "
              f"+ {len(miss_cols)} missing-indicators = {E.shape[1]} dims")
        print(f"  visit gap (weeks) for visit-level items: "
              f"median {np.median(gaps):.1f}, max {gaps.max():.1f}")
        cov = 1 - np.isnan(E[:, :n_val]).mean(axis=0)
        low = [(names[j], cov[j]) for j in range(n_val) if cov[j] < 0.95]
        if low:
            print("  partial coverage (samples):")
            for n, c in low:
                print(f"    {n:18s} {100*c:5.1f}%")

    return {"E_raw": E, "names": names, "dim": E.shape[1],
            "n_exposures": len(cols), "gap_weeks": gaps}


def fit_env_transform(E_raw, train_idx):
    """
    Median-impute and z-score, with statistics from TRAINING rows only.
    Indicator columns (all 0/1, no NaN) are left as-is.
    Returns float32 [n, d] with no NaN.
    """
    E  = np.array(E_raw, dtype=np.float32, copy=True)
    tr = np.asarray(train_idx)
    for j in range(E.shape[1]):
        col = E[:, j]
        is_indicator = not np.isnan(col).any() and set(np.unique(col)) <= {0.0, 1.0}
        if is_indicator:
            continue
        med = np.nanmedian(col[tr]) if np.isfinite(col[tr]).any() else 0.0
        col = np.where(np.isnan(col), med, col)
        mu, sd = col[tr].mean(), col[tr].std()
        E[:, j] = (col - mu) / (sd if sd > 1e-8 else 1.0)
    return E.astype(np.float32)


# ═════════════════════════════════════════════════════════════════════════════
# Env-only baseline — the honesty check
# ═════════════════════════════════════════════════════════════════════════════
def env_only_baseline(env, data, folds, n_levels=4, verbose=True):
    """
    Logistic regression on env features ALONE, same participant folds.

    Two reasons to run this before trusting any env-aware number:
      * if env alone ~matches the env+gene model, the GAT adds nothing;
      * if env alone predicts DIAGNOSIS strongly, suspect reverse causation —
        diagnosed patients change diet / get antibiotics because of the
        disease, so the "exposure" partly encodes the label.
    """
    from sklearn.linear_model import LogisticRegression
    from severity_model import diagnosis_metrics, severity_metrics

    Y = data["Y"]
    yd = np.array([y[0] for y in Y]); ys = np.array([max(y[1], 0) for y in Y])
    sm = np.array([y[2] for y in Y])

    res = []
    for tr, te in folds:
        E = fit_env_transform(env["E_raw"], tr)
        clf = LogisticRegression(max_iter=2000, C=0.5,
                                 class_weight="balanced").fit(E[tr], yd[tr])
        dm = diagnosis_metrics(clf.predict_proba(E[te])[:, 1], yd[te])

        trs = tr[sm[tr] == 1]
        sv = {}
        if len(np.unique(ys[trs])) > 1:
            sclf = LogisticRegression(max_iter=2000, C=0.5,
                                      class_weight="balanced").fit(E[trs], ys[trs])
            sv = severity_metrics(sclf.predict(E[te]), ys[te], sm[te], n_levels)
        res.append({**dm, **{f"sev_{k}": v for k, v in sv.items()}})

    if verbose:
        print("=== ENV-ONLY BASELINE (logistic regression) ===")
        for k in ["mcc", "auc", "sev_spearman", "sev_qwk", "sev_mae_levels"]:
            v = [f[k] for f in res if k in f and f[k] == f[k]]
            if v:
                print(f"  {k:18s} {np.mean(v):.4f} +/- {np.std(v):.4f}")
    return res
