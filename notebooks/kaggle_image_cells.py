# TruthLens — AI-generated photo detector on Kaggle (quick version, ~45-60 min on a T4).
# Kaggle notebook settings: Accelerator = GPU T4, Internet = ON.
# Add these 3 datasets ("+ Add Input"):
#   1. your TruthLens code dataset (the one used for the text model)
#   2. vtphatt2/genimage-stable-diffusion-v1-4
#   3. vtphatt2/genimage-validation
# Paste each CELL into its own notebook cell and run them in order.

# ============================== CELL 1: setup (~3 min) ==============================
import glob, os, shutil, subprocess, sys, time

IN = os.environ.get("TL_KAGGLE_INPUT", "/kaggle/input")
WORK = os.environ.get("TL_KAGGLE_WORK", "/kaggle/working")


def find(pattern_tail, max_depth=5):
    """Find paths under /kaggle/input without walking the 300K image files."""
    for d in range(max_depth + 1):
        hits = sorted(glob.glob(os.path.join(IN, *(["*"] * d), pattern_tail)))
        if hits:
            return hits
    return []


code = find(os.path.join("scripts", "train_aigen.py"))
assert code, "TruthLens code not found: add your TruthLens code dataset as input"
REPO = os.path.join(WORK, "truthlens")
if not os.path.exists(REPO):
    shutil.copytree(os.path.dirname(os.path.dirname(code[0])), REPO, ignore=shutil.ignore_patterns(".venv", "models", "indexes"))
os.chdir(REPO)
sys.path.insert(0, REPO)
if not os.environ.get("TL_SKIP_PIP"):
    subprocess.run([sys.executable, "-m", "pip", "-q", "install", "open_clip_torch", "ftfy"], check=False)

DATA = os.path.join(WORK, "tl_data")
os.environ["TRUTHLENS_DATA"] = DATA
os.environ["TRUTHLENS_RESULTS"] = os.path.join(REPO, "results")

# build raw/genimage/<generator>/{train,val} as links into the Kaggle datasets
gen_dirs = {}
for g in find(os.path.join("GenImage", "*")):
    if os.path.isdir(g):
        gen_dirs.setdefault(os.path.basename(g), []).append(g)
print("generators found:", {k: len(v) for k, v in gen_dirs.items()})
for gen, roots in gen_dirs.items():
    dst = os.path.join(DATA, "raw", "genimage", gen)
    os.makedirs(dst, exist_ok=True)
    for split in ("train", "val"):
        src = next((os.path.join(r, split) for r in roots if os.path.isdir(os.path.join(r, split, "ai"))), None)
        if src and not os.path.exists(os.path.join(dst, split)):
            os.symlink(src, os.path.join(dst, split))
    print(f"  {gen:28s} train={os.path.exists(os.path.join(dst, 'train'))}  val={os.path.exists(os.path.join(dst, 'val'))}")
assert os.path.exists(os.path.join(DATA, "raw", "genimage", "stable_diffusion_v_1_4", "train")), \
    "add the dataset vtphatt2/genimage-stable-diffusion-v1-4"
print("Setup OK")

# ============================== CELL 2: train (~40-50 min) ==============================
import yaml

N_TRAIN = int(os.environ.get("TL_N_TRAIN", 4000))  # photos per class (4000 AI + 4000 real)
cross = [g for g in ("Midjourney", "ADM", "glide", "BigGAN") if os.path.exists(os.path.join(DATA, "raw", "genimage", g, "val"))]
cfg = yaml.safe_load(open("configs/aigen.yaml"))
cfg.update(n_train_per_class=N_TRAIN, n_val_per_class=max(N_TRAIN // 8, 20), n_test_per_class=max(N_TRAIN // 4, 20),
           cross_generators=cross, robustness=["clean", "jpeg_q75", "resize_0.5", "whatsapp"])
if os.environ.get("TL_ARCH"):  # only for a CPU dry run
    cfg["clip_arch"], cfg["clip_pretrained"] = os.environ["TL_ARCH"], os.environ.get("TL_PRETRAINED", "openai")
yaml.safe_dump(cfg, open("configs/aigen_quick.yaml", "w"))
print("config:", {k: cfg[k] for k in ("train_generator", "cross_generators", "n_train_per_class", "n_test_per_class", "robustness")})


def run(cmd):
    """Run a step and stream its output live."""
    t0 = time.time()
    print(">>", " ".join(cmd), flush=True)
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
    for line in p.stdout:
        if "Warning" not in line and "warn(" not in line:
            print(f"[{(time.time() - t0) / 60:5.1f} min] {line}", end="", flush=True)
    assert p.wait() == 0, f"step failed: {cmd}"


run([sys.executable, "scripts/train_aigen.py", "features", "--config", "configs/aigen_quick.yaml"])
run([sys.executable, "scripts/train_aigen.py", "probe", "--config", "configs/aigen_quick.yaml"])

import json

res = json.load(open("results/metrics/aigen_probe.json"))
for head, d in res["heads"].items():
    print(f"\n{head}:")
    for k, v in d["results"].items():
        print(f"  {k:40s} acc={v['accuracy']:.3f}  f1={v['f1']:.3f}  auc={v.get('auc', float('nan')):.3f}  n={v['n']}")

# ============================== CELL 3: package for the laptop (~1 min) ==============================
out = os.path.join(WORK, "truthlens_image_results")
shutil.rmtree(out, ignore_errors=True)
os.makedirs(os.path.join(out, "models"))
shutil.copy(os.path.join(DATA, "checkpoints", "aigen", "clip_mlp_sdv14.pt"), os.path.join(out, "models", "aigen_head.pt"))
shutil.copytree("results", os.path.join(out, "results"),
                ignore=lambda d, names: [n for n in names if os.path.isfile(os.path.join(d, n)) and "aigen" not in n and n != "runs"])
shutil.make_archive(out, "zip", out)
print("ready:", out + ".zip", round(os.path.getsize(out + ".zip") / 1e6, 1), "MB")
os.chdir(WORK)  # FileLink paths are relative to /kaggle/working
try:
    from IPython.display import FileLink, display

    display(FileLink("truthlens_image_results.zip"))
except Exception:
    pass
