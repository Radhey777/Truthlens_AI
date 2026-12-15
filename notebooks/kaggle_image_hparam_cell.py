# ===== CELL 4: Hyperparameter tuning of the image head (~3-5 min on T4) =====
# Needs the CLIP features from CELL 2 (same notebook session). If the session was restarted, run CELL 1 and CELL 2 first.
import os, sys, json, itertools, time
import numpy as np

REPO = os.environ.get("TL_REPO", "/kaggle/working/truthlens")
os.environ.setdefault("TRUTHLENS_DATA", "/kaggle/working/tl_data")
os.chdir(REPO); sys.path.insert(0, REPO)
from truthlens.image.aigen import ProbeHead
from truthlens.utils import path

FD = path("features", "aigen")
assert (FD / "train.npz").exists(), "features not found: run CELL 1 and CELL 2 first"
load = lambda n: np.load(FD / f"{n}.npz", allow_pickle=True)
tr, va = load("train"), load("val")
tests = {f.stem[5:]: load(f.stem) for f in sorted(FD.glob("test_*.npz"))}

grid = [g for g in itertools.product([0, 256, 512, 1024], [1e-3, 3e-4], [1e-4, 1e-2], [0.2, 0.5]) if not (g[0] == 0 and g[3] == 0.5)]
print(f"{len(grid)} settings: hidden x learning-rate x weight-decay x dropout (selected on the validation set only)")
rows, t0 = [], time.time()
for hid, lr, wd, dp in grid:
    h = ProbeHead(tr["X"].shape[1], hid, dropout=dp).fit(tr["X"], tr["y"], va["X"], va["y"], lr=lr, wd=wd, seed=42)
    acc = float(((h.predict_proba(va["X"]) >= 0.5) == va["y"]).mean())
    rows.append(dict(hidden=hid, lr=lr, weight_decay=wd, dropout=dp, val_acc=round(acc, 4)))
    print(f"[{(time.time() - t0) / 60:4.1f} min] hidden={hid:4d} lr={lr:g} wd={wd:g} dropout={dp}  ->  val acc {acc:.4f}", flush=True)

best = max(rows, key=lambda r: (r["val_acc"], -r["hidden"]))
print("\nBEST on validation:", best)
h = ProbeHead(tr["X"].shape[1], best["hidden"], dropout=best["dropout"]).fit(
    tr["X"], tr["y"], va["X"], va["y"], lr=best["lr"], wd=best["weight_decay"], seed=42)
h.calibrate(va["X"], va["y"])
from sklearn.metrics import roc_auc_score
test_res = {}
for k, d in tests.items():
    p = h.predict_proba(d["X"])
    test_res[k] = dict(n=int(len(d["y"])), accuracy=round(float(((p >= 0.5) == d["y"]).mean()), 4),
                       auc=round(float(roc_auc_score(d["y"], p)), 4))
    print(f"  test {k:38s} acc={test_res[k]['accuracy']:.3f}  auc={test_res[k]['auc']:.3f}")

os.makedirs("results/metrics", exist_ok=True); os.makedirs("results/figures", exist_ok=True)
json.dump({"selection": "validation accuracy (500+500 held-out SD v1.4 train images)", "grid": rows, "best": best,
           "best_test": test_res}, open("results/metrics/aigen_hparam_search.json", "w"), indent=2)
h.save(os.path.join(os.environ["TRUTHLENS_DATA"], "checkpoints", "aigen", "clip_best_tuned.pt"))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
fig, ax = plt.subplots(figsize=(11, 4))
labels = [f"h{r['hidden']}\nlr{r['lr']:g}\nwd{r['weight_decay']:g}\nd{r['dropout']}" for r in rows]
ax.bar(range(len(rows)), [r["val_acc"] for r in rows], color=["#e50914" if r is best else "#888" for r in rows])
ax.set_xticks(range(len(rows))); ax.set_xticklabels(labels, fontsize=6)
ax.set_ylim(min(r["val_acc"] for r in rows) - 0.01, 1.0); ax.set_ylabel("validation accuracy")
ax.set_title("AI-image head: hyperparameter search (red = selected)")
plt.tight_layout(); plt.savefig("results/figures/aigen_hparam_search.png", dpi=150); plt.show()

import shutil
shutil.make_archive("/kaggle/working/truthlens_hparam_results", "zip", REPO, "results")
os.chdir("/kaggle/working")
from IPython.display import FileLink; display(FileLink("truthlens_hparam_results.zip"))
