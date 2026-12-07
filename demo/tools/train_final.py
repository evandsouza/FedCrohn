"""Train the full 691-gene final model (GAT + env + severity) federatedly and save it."""
import sys, os, time, json, pickle
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT + "/fedcrohn")
import numpy as np, core
ROUNDS, EPOCHS = int(sys.argv[1]), int(sys.argv[2])
b = core.load_all(ROOT + "/data"); tr, te = core.demo_split(b)
log, t0 = [], time.time()
for ev in core.federated_training(b, tr, te, rounds=ROUNDS, epochs=EPOCHS):
    if ev["type"] == "done":
        params = ev["params"]; break
    ev2 = {k: v for k, v in ev.items()}; ev2["t"] = round(time.time() - t0, 1)
    log.append(ev2); print(json.dumps(ev2, default=float), flush=True)
with open(ROOT + "/models/final_full.pkl", "wb") as f:
    pickle.dump({"params": params, "train_idx": tr, "test_idx": te, "rounds": ROUNDS,
                 "epochs": EPOCHS, "log": log, "gene_idx": None}, f)
print("SAVED", round(time.time() - t0), "s", flush=True)
