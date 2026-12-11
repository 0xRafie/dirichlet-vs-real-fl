"""Bundle src/ and one config into a single Kaggle script kernel, the way the paper run was executed.

The kernel unpacks the code into the working directory, copies features.npz from its inputs (attach the output of a
kernel that ran src/extract_features.py, or a dataset holding the file), runs the four folds as four parallel CPU
processes, then runs the analysis and the paper tables. Outputs: results/, logs/.

Usage:
    python scripts/kaggle/make_kernel.py <kaggle_username> --features-kernel <user>/<kernel-with-features>
    kaggle kernels push -p scripts/kaggle/kernel
    kaggle kernels status <kaggle_username>/dirichlet-vs-real-fl
Local dry run of the generated script (no Kaggle):
    KAGGLE_WORKING=/tmp/k KAGGLE_INPUT=cache python scripts/kaggle/kernel/script.py
"""
import argparse
import base64
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
CODE = ["src/engine.py", "src/run_experiment.py", "src/analyze.py", "src/make_tables.py"]

TEMPLATE = '''import base64, glob, os, shutil, subprocess, sys, time
import yaml
FILES = {files}
CONFIG = {config!r}
WORK = os.environ.get("KAGGLE_WORKING", "/kaggle/working")
INPUT = os.environ.get("KAGGLE_INPUT", "/kaggle/input")
os.makedirs(WORK, exist_ok=True)
os.chdir(WORK)
for name, blob in FILES.items():
    os.makedirs(os.path.dirname(name), exist_ok=True)
    open(name, "wb").write(base64.b64decode(blob))
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "tabulate"], check=False)
cfg = yaml.safe_load(open(CONFIG))
os.makedirs(os.path.dirname(cfg["features"]), exist_ok=True)
shutil.copy(glob.glob(os.path.join(INPUT, "**", "features.npz"), recursive=True)[0], cfg["features"])
os.makedirs("logs", exist_ok=True)
t0 = time.time()
folds = cfg["institutions"]
procs = {{f: subprocess.Popen([sys.executable, "src/run_experiment.py", "--config", CONFIG, "--fold", f, "--threads", "1"],
                             stdout=open(f"logs/{{f}}.log", "w"), stderr=subprocess.STDOUT) for f in folds}}
while any(p.poll() is None for p in procs.values()):
    time.sleep(60)
    done = {{f: len(glob.glob(os.path.join(cfg["results"], f, "*.csv"))) for f in folds}}
    print(f"{{(time.time() - t0) / 60:.0f}} min, csv chunks per fold: {{done}}", flush=True)
print("exit codes:", {{f: p.returncode for f, p in procs.items()}}, flush=True)
for f in folds:
    print(f"--- tail {{f}} ---\\n" + "".join(open(f"logs/{{f}}.log").readlines()[-5:]), flush=True)
subprocess.run([sys.executable, "src/analyze.py", cfg["results"]], check=False)
if sorted(cfg["dirichlet"]["alphas"]) == [0.1, 0.5, 1.0, 100.0]:  # the paper tables need the full alpha grid
    subprocess.run([sys.executable, "src/make_tables.py", cfg["results"], os.path.join(cfg["results"], "paper")],
                   check=False)
else:
    print("paper tables skipped: they need alphas 0.1, 0.5, 1.0 and 100", flush=True)
print(f"total {{(time.time() - t0) / 60:.0f}} min", flush=True)
'''


def main():
    ap = argparse.ArgumentParser(description="Build the Kaggle kernel folder scripts/kaggle/kernel/")
    ap.add_argument("username", help="Kaggle username that will own the kernel")
    ap.add_argument("--features-kernel", default="", help="<user>/<slug> of a kernel whose output has features.npz")
    ap.add_argument("--features-dataset", default="", help="<user>/<slug> of a dataset that has features.npz")
    ap.add_argument("--config", default="configs/fedisic.yaml")
    ap.add_argument("--slug", default="dirichlet-vs-real-fl")
    a = ap.parse_args()
    files = {p: base64.b64encode((ROOT / p).read_bytes()).decode() for p in CODE + [a.config]}
    out = Path(__file__).resolve().parent / "kernel"
    out.mkdir(exist_ok=True)
    (out / "script.py").write_text(TEMPLATE.format(files=json.dumps(files), config=a.config))
    meta = {
        "id": f"{a.username}/{a.slug}",
        "title": a.slug,
        "code_file": "script.py",
        "language": "python",
        "kernel_type": "script",
        "is_private": True,
        "enable_gpu": False,
        "enable_internet": False,
        "dataset_sources": [a.features_dataset] if a.features_dataset else [],
        "competition_sources": [],
        "kernel_sources": [a.features_kernel] if a.features_kernel else [],
    }
    (out / "kernel-metadata.json").write_text(json.dumps(meta, indent=2))
    print(f"wrote {out}/script.py ({(out / 'script.py').stat().st_size} bytes) and kernel-metadata.json for {meta['id']}")


if __name__ == "__main__":
    main()
