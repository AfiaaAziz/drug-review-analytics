"""
run_all.py
----------
Runs the whole pipeline in the correct order, one step after another.
Each step is a separate Python process (its own SparkSession), so memory is
released between steps. The run stops at the first step that fails.

Usage (from the project root, virtual environment active):
    python run_all.py                 # every step
    python run_all.py --list          # show the steps and exit
    python run_all.py --from 03       # start at step 03 (earlier outputs must exist)
    python run_all.py --only 04       # run a single step
    python run_all.py --skip-slow     # skip the ~45 min tuning step (02b)

Timings are written to outputs/run_all_timings.csv and each step's console
output to outputs/logs/<step>.log.
"""

import argparse
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SRC = ROOT / "src"
sys.path.insert(0, str(SRC))
import config  # noqa: E402  (only paths; does not start Spark)

# (id, script, extra arguments, description, slow?)
STEPS = [
    ("01",   "01_ingest_clean.py",   [], "Read raw CSVs, clean, save Parquet + data-quality report", False),
    ("01b",  "check_leakage.py",     [], "Count duplicate review texts between train and test", False),
    ("02a",  "02_train_models.py",   ["--keep-duplicates"], "Baseline models on the ORIGINAL split (leaky, for comparison)", False),
    ("02",   "02_train_models.py",   [], "Baseline models on the de-duplicated split", False),
    ("02b",  "02b_tune_models.py",   [], "Feature + hyper-parameter tuning, final models (~45 min)", True),
    # 03b must run before 03: it writes lda_k_choice.csv, which 03 reads
    ("03b",  "03b_lda_k_selection.py", [], "Choose LDA k by held-out perplexity (~20 min)", False),
    ("03",   "03_lda_topics.py",     [], "LDA topics per condition (k from 03b)", False),
    ("04",   "04_side_effects.py",   [], "Dictionary-based side-effect extraction", False),
    ("05",   "05_drug_comparison.py", [], "Drug comparison per condition (95% CI) + yearly trends", False),
    ("06",   "06_export_live_model.py", [], "Binary model for the live analyzer, exported for the dashboard", False),
    # 07 (making the files to label) is run once by hand, never here, so labels
    # cannot be overwritten. 08 only reads the labels (no Spark).
    ("08",   "08_score_validation.py", [], "Score the hand-labelled side-effect validation", False),
]


def check_raw_data():
    """Fail early with a clear message if the raw CSVs are missing (local mode only)."""
    if not config.RAW_DIR.startswith("file:"):
        print(f"Raw data location: {config.RAW_DIR} (not checked: HDFS)")
        return
    missing = [f for f in (config.TRAIN_FILE, config.TEST_FILE)
               if not (config.LOCAL_RAW_DIR / f).exists()]
    if missing:
        sys.exit(f"ERROR: raw data not found in {config.LOCAL_RAW_DIR}: {missing}\n"
                 f"Download the dataset first (see README.md, section 'Dataset').")
    print(f"Raw data found in {config.LOCAL_RAW_DIR}")


def run_step(step_id, script, args, log_dir):
    """Run one script, show its output live and save it to a log file."""
    cmd = [sys.executable, "-u", str(SRC / script), *args]
    log_path = log_dir / f"{step_id}_{Path(script).stem}.log"
    t0 = time.time()
    with open(log_path, "w", encoding="utf-8") as log:
        proc = subprocess.Popen(cmd, cwd=ROOT, stdout=subprocess.PIPE,
                                stderr=subprocess.STDOUT, text=True, bufsize=1)
        for line in proc.stdout:
            # Spark progress bars ("[Stage 3:===> (5 + 4) / 16]") are redrawn with \r,
            # which text mode turns into new lines: drop them to keep output readable
            if "[Stage" in line or not line.strip():
                continue
            log.write(line)
            sys.stdout.write(line)
        code = proc.wait()
    return code, time.time() - t0, log_path


def main():
    p = argparse.ArgumentParser(description="Run the drug-review pipeline")
    p.add_argument("--list", action="store_true", help="list the steps and exit")
    p.add_argument("--from", dest="start", help="start at this step id")
    p.add_argument("--only", help="run only this step id")
    p.add_argument("--skip-slow", action="store_true", help="skip slow steps (02b)")
    a = p.parse_args()

    ids = [s[0] for s in STEPS]
    if a.list:
        for sid, script, args, desc, slow in STEPS:
            print(f"  {sid:<4} {script + ' ' + ' '.join(args):<42} {desc}")
        return
    for value in (a.start, a.only):
        if value and value not in ids:
            sys.exit(f"ERROR: unknown step '{value}'. Valid steps: {', '.join(ids)}")

    steps = STEPS
    if a.only:
        steps = [s for s in STEPS if s[0] == a.only]
    elif a.start:
        steps = STEPS[ids.index(a.start):]
    if a.skip_slow:
        steps = [s for s in steps if not s[4]]

    for sid, script, *_ in steps:
        if not (SRC / script).exists():
            sys.exit(f"ERROR: step {sid} script not found: src/{script}")
    if steps and steps[0][0] == "01":
        check_raw_data()

    log_dir = config.OUTPUTS_DIR / "logs"
    log_dir.mkdir(exist_ok=True)
    timings, t_all = [], time.time()
    for i, (sid, script, args, desc, _) in enumerate(steps, start=1):
        banner = f"[{i}/{len(steps)}] STEP {sid}: {desc}"
        print("\n" + "=" * len(banner) + f"\n{banner}\n" + "=" * len(banner), flush=True)
        code, secs, log_path = run_step(sid, script, args, log_dir)
        timings.append({"step": sid, "script": script, "args": " ".join(args),
                        "status": "ok" if code == 0 else f"failed ({code})",
                        "minutes": round(secs / 60, 2),
                        "finished_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S")})
        if code != 0:
            _save(timings)
            sys.exit(f"\nSTOPPED: step {sid} ({script}) failed with exit code {code}.\n"
                     f"See the log: {log_path}\n"
                     f"After fixing it, continue with:  python run_all.py --from {sid}")
        print(f"--> step {sid} finished in {secs / 60:.1f} min", flush=True)

    _save(timings)
    print(f"\nAll {len(steps)} steps finished in {(time.time() - t_all) / 60:.1f} min.")
    for t in timings:
        print(f"  {t['step']:<4} {t['script']:<26} {t['minutes']:>6} min")


def _save(timings):
    import csv
    path = config.OUTPUTS_DIR / "run_all_timings.csv"
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(timings[0]))
        w.writeheader()
        w.writerows(timings)


if __name__ == "__main__":
    main()
