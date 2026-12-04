# FedCrohn: Live Demo App

A Streamlit app that shows the whole project working, module by module.

## Get a public link (Streamlit Community Cloud, free)

1. Create a new **public** GitHub repo (e.g. `fedcrohn-demo`) and upload everything in this folder, keeping the folders. Every file is under 25 MB, so the GitHub web upload works.
2. Go to https://share.streamlit.io, sign in with GitHub, click **Create app → Deploy a public app from GitHub**.
3. Pick the repo, branch `main`, main file `app.py`. Under **Advanced settings**, choose Python 3.11 or 3.12. Optionally set a custom URL such as `fedcrohn`.
4. Click **Deploy**. The first build takes about 5 minutes. You then get a link like `https://fedcrohn.streamlit.app` that anyone can open.

The app sleeps after a few days without visitors; opening the link wakes it in about a minute. Open it shortly before the presentation.

## Run it on your own laptop

**Windows:** double-click `run_demo_windows.bat`
**Mac:** double-click `run_demo_mac.command` (first time: right-click → Open)

Or from a terminal in this folder:

```
pip install -r requirements.txt
streamlit run app.py
```

The app opens in your browser at http://localhost:8501. The first load takes about 20–30 seconds.
Needs Python 3.10 or newer. No GPU and no internet are needed after installing.

## Tabs (one per module)

| Tab | Module | What to show |
|---|---|---|
| ① Data | Data module | 251 samples, 4 hospitals, the different severity mix per hospital (Non-IID), 17 env exposures |
| ② Gene graph | Graph + GAT module | STRING v12 network of 691 genes; pick a gene (e.g. NOD2) to see its neighbours and the trained GAT's attention over them |
| ③ Federated training | FL + DP + privacy | Press **Start**: 4 hospitals train locally, the server averages them round by round; the log shows only weights are sent, 0 patient records. Switch on **Differential privacy** to see ε, or choose **Centralized** to compare. Every run is added to a comparison table |
| ④ Predict a patient | Severity + env + integration | Pick an unseen patient: diagnosis probability, severity level vs. the actual level, env profile, top genes |
| ⑤ Explainability | XAI | Severity genes (red = severity-specific) and env factor importance |
| ⑥ Results | Evaluation | Final 15-fold results, env vs. no-env, per-hospital |

The "How the modules fit together" box at the top is the module-integration diagram.

## Suggested demo script (about 6 minutes)

1. Open the integration diagram (top) and walk through the modules: 30 s.
2. Tab ①: point at the severity chart (Cincinnati vs. Cedars-Sinai): "every hospital is different".
3. Tab ②: search NOD2, the best-known Crohn's gene.
4. Tab ③: set 4 rounds × 10 epochs and press **Start** (about 1 minute). Narrate the hospital cards and the "0 patient records" log. Then turn on **Differential privacy** (3 rounds × 5 epochs) to show ε, and run **Centralized** once; the comparison table shows the cost of privacy.
5. Tab ④: choose "Model trained live", then show 2–3 patients. Switch to "Final model" for the 691-gene version.
6. Tabs ⑤ and ⑥: explainability and final results.

## Honest notes for questions

- **Live training (tab ③)** uses the 100 most severity-related genes (chosen from training patients only) so it runs in about a minute on a laptop. Its numbers come from a short demo run and are not the reported results.
- **The pre-trained final model (tab ④)** is the full 691-gene model, trained federatedly on CPU for a demo checkpoint (rounds × epochs shown on screen). It predicts 54 held-out patients it never saw: fold 3 of seed 42, chosen because its Kaggle results (AUC 0.61, QWK 0.29) are closest to the 15-fold average, so the demo is typical rather than best-case.
- **Reported results (tab ⑥)** come from the full Kaggle GPU runs: 3 seeds × 5 participant-level folds, 5 rounds × 50 local epochs.
- Federation runs in one process (simulated hospitals), with the same FedAvg aggregation as a networked deployment.
- **GAT attention (tab ②) is almost uniform** in the trained model: a gene's strongest neighbour gets only about 2% more attention than its weakest. On this small cohort the GAT behaves close to a graph convolution, which is why gene explanations use gradient attribution (tab ⑤). Say so if asked; don't present attention as the explanation.
- **ε (tab ③)** uses the project's RDP accountant (δ = 10⁻⁵, smallest hospital), the same as in the DP experiment.

## Folder contents

- `app.py`: the demo app
- `fedcrohn/`: project code (`core.py` wraps the modules for the app)
- `data/`: HMP2 counts and metadata, the cached STRING adjacency and the gene list
- `models/final_full.pkl`: the trained final model
- `assets/`: result CSVs from the Kaggle runs and precomputed gene attribution

## Re-training the final model (optional)

`python tools/train_final.py 5 10` retrains the 691-gene model (5 rounds × 10 local epochs, about 35–60 minutes on a laptop CPU), then `python tools/precompute.py` refreshes the explainability data.
