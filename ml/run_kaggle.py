"""Run a training or audit job on a Kaggle GPU: one script kernel that carries ml/ayush, ml/train and ml/evaluate.

    export KAGGLE_USERNAME=<you>              # plus the Kaggle CLI's own token (KAGGLE_KEY or ~/.kaggle/kaggle.json)
    python ml/run_kaggle.py <job> [--dry]     # --dry: only write the kernel to ml/build/<job>/
    python ml/run_kaggle.py status <job>
    python ml/run_kaggle.py output <job>      # -> ml/build/output/<job>/run/

Private Kaggle datasets the jobs read (upload them once; the licences do not allow sharing them):
  <you>/ayushdrishti-idrid        the IDRiD release (IEEE DataPort)
  <you>/ayushdrishti-mbrset       ml/build/mbrset_cache/ from prep_mbrset.py, plus two warm-start checkpoints renamed
                                  from finished jobs: desktop_model_fp32.pt (desktop-base) and
                                  eyepacs_model_fp32.pt (desktop-eyepacs)
  <you>/ayushdrishti-gradability  the EyeQ gradability checkpoint (model.pt)
Order: prep, desktop-base, desktop-eyepacs, then the mBRSET jobs.
"""
from __future__ import annotations

import base64
import json
import os
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
BUILD = HERE / "build"
USER = os.environ.get("KAGGLE_USERNAME", "")
PREP, IDRID, MBRSET, GATE = (f"{USER}/ayushdrishti-{n}" for n in ("prep", "idrid", "mbrset", "gradability"))
ONNX, DP = ["onnx", "onnxruntime"], ["opacus"]          # DP is installed with --no-deps

# The main recipe: continue the desktop model on desktop + mBRSET, half of every epoch from mBRSET, 512 px, CORAL head,
# every choice on mBRSET validation.
MIXED = ["--loss", "coral", "--size", "512", "--domains", "eyepacs,aptos,idrid,mbrset", "--extra-manifest",
         "mbrset_manifest.csv", "--val-domains", "mbrset", "--share", "mbrset=0.5", "--warm-start",
         "desktop_model_fp32.pt", "--lr", "2e-4", "--epochs", "20", "--fda-beta-max", "0.03", "--qat-epochs", "1"]


def job(script, args=(), gpu=True, datasets=(), competitions=(), kernels=(), pip=(), pip_nodeps=()):
    return dict(script=script, args=list(args), gpu=gpu, datasets=list(datasets), competitions=list(competitions),
                kernels=list(kernels), pip=list(pip), pip_nodeps=list(pip_nodeps))


def train(args, datasets=(MBRSET,), pip=ONNX):
    return job("train/train.py", args, datasets=datasets, kernels=[PREP], pip=pip)


JOBS = {
    "prep": job("train/prep_desktop.py", gpu=False, competitions=["aptos2019-blindness-detection"],
                datasets=["c7934597/resized-2015-2019-diabetic-retinopathy-detection", IDRID, "vskyyy/eyeq-labels"]),
    # desktop cameras only: the baseline, and the EyePACS-only public warm start for differential privacy
    "desktop-base": train(["--loss", "coral"], datasets=()),
    "desktop-eyepacs": train(["--loss", "ce", "--domains", "eyepacs", "--fda-p", "0", "--qat-epochs", "0"],
                             datasets=(), pip=()),
    # mBRSET: the main model, then one change at a time
    "mixed": train(MIXED),
    "mixed-seed1": train(MIXED + ["--seed", "1"]),
    "mixed-nofda": train(MIXED + ["--fda-p", "0"]),
    "mixed-phonelook": train(MIXED + ["--phone-look", "0.5"]),
    # mBRSET labels only; desktop photos serve as unlabelled FDA style donors
    "phone-only": train(["--loss", "coral", "--size", "512", "--domains", "mbrset", "--extra-manifest",
                         "mbrset_manifest.csv", "--val-domains", "mbrset", "--style-domains", "eyepacs,aptos,idrid",
                         "--fda-beta-max", "0.03", "--epoch-size", "10000", "--epochs", "30", "--qat-epochs", "1",
                         "--lr", "2e-4"]),
    # four simulated clinics; the DP arm trains only the last block and the classifier with large batches
    "federated": job("train/federated.py", ["--clients", "eyepacs,aptos,idrid,mbrset", "--extra-manifest",
                     "mbrset_manifest.csv", "--size", "512", "--loss", "coral", "--rounds", "25", "--modes",
                     "fedavg,fedbn"], datasets=[MBRSET], kernels=[PREP], pip_nodeps=DP),
    "federated-dp": job("train/federated.py", ["--clients", "aptos,idrid,mbrset", "--extra-manifest",
                        "mbrset_manifest.csv", "--size", "384", "--warm-start", "eyepacs_model_fp32.pt", "--train-only",
                        "features.12,classifier", "--batch", "1024", "--max-physical", "64", "--rounds", "15",
                        "--local-steps", "10", "--lr", "1e-3", "--modes", "dp:inf,dp:8,dp:3,dp:1"],
                        datasets=[MBRSET], kernels=[PREP], pip_nodeps=DP),
    "quality-gate": job("train/quality_gate.py", gpu=False, datasets=[GATE, MBRSET]),
    "heatmap-audit": job("evaluate/heatmap_audit.py", ["--run", "mixed/run"], datasets=[MBRSET],
                         kernels=[PREP, f"{USER}/ayushdrishti-mixed"]),
}

RUNNER = r'''
import base64, os, subprocess, sys
SRC = "/tmp/src"
for name, data in {files}.items():
    path = os.path.join(SRC, name)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    open(path, "wb").write(base64.b64decode(data))
for packages in {pip}:
    if packages:
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", *packages], check=True)
subprocess.run([sys.executable, "-u", os.path.join(SRC, {script!r}), *{args}], check=True)
'''


def kaggle(*args, tries=8):
    """Kaggle CLI with back-off on HTTP 429 (2, 4, 8 ... capped at 15 minutes)."""
    for attempt in range(tries):
        r = subprocess.run(["kaggle", *args], text=True, capture_output=True)
        if "429" not in r.stdout + r.stderr:
            break
        wait = min(900, 120 * 2 ** attempt)
        print(f"[kaggle] rate limited; retrying in {wait // 60} min", file=sys.stderr, flush=True)
        time.sleep(wait)
    print(r.stdout, r.stderr)
    return r.returncode


def build(name: str) -> Path:
    j = JOBS[name]
    files = {p.relative_to(HERE).as_posix(): base64.b64encode(p.read_bytes()).decode()
             for d in ("ayush", "train", "evaluate") for p in sorted((HERE / d).glob("*.py"))}
    # results always land in /kaggle/working/run (prep and the quality gate have fixed output folders)
    args = j["args"] + ([] if name in ("prep", "quality-gate") else ["--out", "/kaggle/working/run"])
    folder = BUILD / name
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "runner.py").write_text(RUNNER.format(
        files=repr(files), script=j["script"], args=repr(args),
        pip=repr([j["pip"], ["--no-deps", *j["pip_nodeps"]] if j["pip_nodeps"] else []])))
    slug = f"ayushdrishti-{name}"
    (folder / "kernel-metadata.json").write_text(json.dumps({
        "id": f"{USER}/{slug}", "title": slug, "code_file": "runner.py", "language": "python", "kernel_type": "script",
        "is_private": True, "enable_gpu": j["gpu"], "enable_internet": True, "dataset_sources": j["datasets"],
        "competition_sources": j["competitions"], "kernel_sources": j["kernels"]}, indent=2))
    return folder


if __name__ == "__main__":
    if len(sys.argv) < 2 or (sys.argv[1] not in JOBS and sys.argv[1] not in ("status", "output")):
        raise SystemExit(__doc__ + "\nJobs: " + ", ".join(JOBS))
    if not USER:
        raise SystemExit("set KAGGLE_USERNAME first")
    cmd = sys.argv[1]
    if cmd == "status":
        sys.exit(kaggle("kernels", "status", f"{USER}/ayushdrishti-{sys.argv[2]}"))
    if cmd == "output":
        dest = BUILD / "output" / sys.argv[2]
        dest.mkdir(parents=True, exist_ok=True)
        sys.exit(kaggle("kernels", "output", f"{USER}/ayushdrishti-{sys.argv[2]}", "-p", str(dest)))
    folder = build(cmd)
    print("wrote", folder)
    if "--dry" not in sys.argv:
        accelerator = ["--accelerator", "NvidiaTeslaT4"] if JOBS[cmd]["gpu"] else []
        sys.exit(kaggle("kernels", "push", "-p", str(folder), *accelerator))
