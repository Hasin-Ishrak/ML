"""
Run a grid of experiments one after another with main.py.

- Skips runs that already have a row in the results CSV, so a stopped Kaggle session can simply be restarted.
- Saves the console output of every run to results/logs/<run name>.log.
- If a run fails, it is written to results/raw/failed_runs.csv and the sweep moves on to the next run.
- With --delete_checkpoints, the .pth files of a run are deleted once it is evaluated (saves disk space).

Example:
    python scripts/run_sweep.py --config_file configs/kaggle.yaml --datasets breastmnist \
        --sizes 28 64 128 224 --procedures kNN linearProbing endToEnd \
        --architectures resnet18 vit_base_patch16_224.dino --delete_checkpoints
"""
import argparse
import csv
import datetime
import os
import subprocess
import sys
import time
from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent
FAILED_FIELDS = ['timestamp', 'dataset', 'img_size', 'training_procedure', 'architecture', 'seed',
                 'return_code', 'seconds', 'log_file']


def run_key(row):
    """Identify a run by its settings."""
    return (row['dataset'], int(row['img_size']), row['training_procedure'], row['architecture'], int(row['seed']))


def read_results(results_file):
    """Return {run key: row} for all runs in the results CSV."""
    results = {}
    if os.path.exists(results_file):
        with open(results_file, newline='') as f:
            for row in csv.DictReader(f):
                results[run_key(row)] = row
    return results


def log_failure(failed_file, key, return_code, seconds, log_file):
    """Append a failed run to the failed-runs CSV."""
    write_header = not os.path.exists(failed_file)
    with open(failed_file, 'a', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=FAILED_FIELDS)
        if write_header:
            writer.writeheader()
        dataset, img_size, procedure, architecture, seed = key
        writer.writerow({
            'timestamp': datetime.datetime.now().isoformat(timespec='seconds'),
            'dataset': dataset, 'img_size': img_size, 'training_procedure': procedure,
            'architecture': architecture, 'seed': seed, 'return_code': return_code,
            'seconds': round(seconds, 1), 'log_file': str(log_file),
        })


def tail(path, n=15):
    """Return the last n lines of a text file."""
    with open(path, encoding='utf-8', errors='replace') as f:
        lines = f.read().replace('\r', '\n').splitlines()
    return '\n'.join(line for line in lines[-n:] if line.strip())


def main():
    parser = argparse.ArgumentParser(description="Run a grid of MedMNIST+ experiments one after another.")
    parser.add_argument("--config_file", required=True, help="Config with paths and hyperparameters.")
    parser.add_argument("--datasets", nargs="+", required=True)
    parser.add_argument("--sizes", nargs="+", type=int, default=[28, 64, 128, 224])
    parser.add_argument("--procedures", nargs="+", default=['kNN', 'linearProbing', 'endToEnd'],
                        choices=['kNN', 'linearProbing', 'endToEnd'])
    parser.add_argument("--architectures", nargs="+", required=True)
    parser.add_argument("--seeds", nargs="+", type=int, default=[9930641])
    parser.add_argument("--log_dir", default="results/logs")
    parser.add_argument("--delete_checkpoints", action="store_true",
                        help="Delete the .pth files of a run after it has been evaluated.")
    parser.add_argument("--max_hours", type=float, default=None,
                        help="Do not start new runs after this many hours (e.g. to stay under a session limit).")
    args = parser.parse_args()

    # Resolve the config before changing into the repo root, so relative paths keep working
    config_file = Path(args.config_file).resolve()
    os.chdir(REPO_ROOT)
    with open(config_file) as f:
        config = yaml.safe_load(f)

    results_file = config.get('results_file', 'results/raw/results.csv')
    failed_file = os.path.join(os.path.dirname(results_file) or '.', 'failed_runs.csv')
    log_dir = Path(args.log_dir)
    log_dir.mkdir(parents=True, exist_ok=True)

    # Order: one model at a time, each training scheme, then each image size
    runs = [(d, s, p, a, seed)
            for d in args.datasets
            for a in args.architectures
            for p in args.procedures
            for s in args.sizes
            for seed in args.seeds]

    done_before = read_results(results_file)
    todo = [r for r in runs if r not in done_before]
    print(f"Sweep: {len(runs)} runs in total, {len(runs) - len(todo)} already done, {len(todo)} to run.", flush=True)

    sweep_start = time.time()
    n_ok, n_failed = 0, 0

    for i, key in enumerate(todo, start=1):
        if args.max_hours is not None and (time.time() - sweep_start) / 3600 > args.max_hours:
            print(f"Reached --max_hours={args.max_hours}; stopping. Run the same command again to continue.", flush=True)
            break

        dataset, size, procedure, architecture, seed = key
        name = f"{dataset}_{size}_{procedure}_{architecture}_s{seed}"
        log_file = log_dir / f"{name}.log"
        cmd = [sys.executable, 'main.py', '--config_file', str(config_file),
               '--dataset', dataset, '--img_size', str(size), '--training_procedure', procedure,
               '--architecture', architecture, '--seed', str(seed)]

        print(f"[{i}/{len(todo)}] {name} ...", end=' ', flush=True)
        start = time.time()
        with open(log_file, 'w', encoding='utf-8') as log:
            proc = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT)
        seconds = time.time() - start

        row = read_results(results_file).get(key)
        if proc.returncode == 0 and row is not None:
            n_ok += 1
            auc = '' if procedure == 'kNN' else f", AUC {float(row['AUC']) * 100:.2f}"
            print(f"ACC {float(row['ACC']) * 100:.2f}{auc}  ({seconds / 60:.1f} min)", flush=True)
        else:
            n_failed += 1
            log_failure(failed_file, key, proc.returncode, seconds, log_file)
            print(f"FAILED (exit code {proc.returncode}, see {log_file})", flush=True)
            print('    ' + tail(log_file).replace('\n', '\n    '), flush=True)

        if args.delete_checkpoints:
            for suffix in ('best', 'final'):
                checkpoint = Path(config['output_path']) / f"{name}_{suffix}.pth"
                if checkpoint.exists():
                    checkpoint.unlink()

    total_min = (time.time() - sweep_start) / 60
    print(f"\nFinished: {n_ok} succeeded, {n_failed} failed, {total_min:.1f} min in total.", flush=True)
    if n_failed:
        print(f"Failed runs are listed in {failed_file}.", flush=True)


if __name__ == '__main__':
    main()
