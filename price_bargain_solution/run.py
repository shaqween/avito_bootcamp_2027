"""One-command reproduction of the price extraction experiment."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
CACHE = ["features_train.pkl", "features_val.pkl", "features_test.pkl", "linpred.pkl",
         "model_scores.pkl", "quick_scores.pkl", "quickoof.pkl", "quickstack_scores.pkl",
         "selected_scores.pkl", "full_scores.pkl"]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run():
    arg = argparse.ArgumentParser(description=__doc__)
    arg.add_argument("--model-only", action="store_true", help="No manually reviewed predictions")
    arg.add_argument("--audit-model", action="store_true", help="Also train the second model used for manual audit")
    arg.add_argument("--reuse-cache", action="store_true", help="Reuse cached scores for these identical input files only")
    args = arg.parse_args()
    os.chdir(ROOT)
    paths = {n: Path(f"upload/{n}.csv") for n in ["train", "val", "test"]}
    for name, path in paths.items():
        if not path.is_file():
            raise SystemExit(f"Missing {path}: put the original Stepik {name}.csv in upload/")
    metadata = json.loads(Path("results/metrics.json").read_text(encoding="utf-8"))
    hashes = {n: sha(p) for n, p in paths.items()}
    if not args.model_only and hashes["test"] != metadata["data"]["test"]["sha256"]:
        raise SystemExit("Manual review is tied to the original test data. Run --model-only instead.")
    mark = Path(".cache_inputs.json")
    existing = any(Path(f).exists() for f in CACHE)
    if args.reuse_cache and existing:
        if not mark.exists() or json.loads(mark.read_text()) != hashes:
            raise SystemExit("Cache data identity could not be verified. Run without --reuse-cache.")
    else:
        for f in CACHE:
            Path(f).unlink(missing_ok=True)
    mark.write_text(json.dumps(hashes))
    Path("results").mkdir(exist_ok=True)
    def step(script, *extra):
        print("\n>>>", script, *extra, flush=True)
        subprocess.run([sys.executable, script, *extra], check=True)
    if not (args.reuse_cache and Path("selected_scores.pkl").exists()):
        for script in ["solve.py", "quick.py", "quickstack.py", "combine.py"]:
            step(script)
    if args.audit_model and not (args.reuse_cache and Path("full_scores.pkl").exists()):
        step("fullfit.py")
    step("prepare_results.py", *(["--model-only"] if args.model_only else []))


if __name__ == "__main__":
    run()
