#!/usr/bin/env python3
"""Finalize the formal run only after all 16 model/seed checkpoints exist."""
from __future__ import annotations

import csv
import json
import os
import subprocess
import time
from collections import defaultdict
from pathlib import Path

ROOT = Path('/data2/lyt/gastric-her2-resa-attention-hybrid')
OUT = ROOT / 'outputs/formal_gastric_her2'
REPORT = ROOT / 'reports/formal_gastric_her2'
MODELS = ('abmil', 'clam_sb', 'dense', 'v0_reference', 'a1', 'a2', 'a3', 'a4')
PYTHON = '/data2/lyt/WSI-MIL-ReSA-MIL/.venv/bin/python'

def all_ready() -> bool:
    return all((OUT / model / f'seed_{seed}' / 'run_summary.json').exists() and (OUT / model / f'seed_{seed}' / 'best.pt').exists() for model in MODELS for seed in (42, 123))

def write_training_summary() -> None:
    rows = []
    for model in MODELS:
        for seed in (42, 123):
            path = OUT / model / f'seed_{seed}' / 'run_summary.json'
            data = json.loads(path.read_text())
            rows.append(data)
    fields = sorted({key for row in rows for key in row})
    with (REPORT / 'training_summary.csv').open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=fields); writer.writeheader(); writer.writerows(rows)

def write_formal_summary() -> None:
    metrics_path = REPORT / 'per_seed_metrics.csv'
    if not metrics_path.exists():
        return
    rows = list(csv.DictReader(metrics_path.open()))
    grouped = defaultdict(list)
    for row in rows:
        for key in ('auroc', 'auprc', 'macro_f1', 'accuracy', 'balanced_accuracy', 'sensitivity', 'specificity'):
            try: grouped[row['model']].append((key, float(row[key])))
            except Exception: pass
    lines = ['# Gastric HER2 Formal Experiment Summary', '', 'Test was evaluated once after all 16 model/seed checkpoints were present. Thresholds came from each model/seed best validation predictions.', '', '| Model | Test AUROC mean ± sample SD | Test AUPRC mean ± sample SD | Test Macro-F1 mean ± sample SD | Test Balanced Accuracy mean ± sample SD |', '|---|---:|---:|---:|---:|']
    for model in MODELS:
        values = {key: [value for metric, value in grouped[model] if metric == key] for key in ('auroc','auprc','macro_f1','balanced_accuracy')}
        def fmt(key):
            vals = values[key]
            if not vals: return 'NA'
            mean = sum(vals) / len(vals); sd = (sum((v-mean)**2 for v in vals)/(len(vals)-1))**0.5 if len(vals)>1 else 0.0
            return f'{mean:.4f} ± {sd:.4f}'
        lines.append(f'| {model} | {fmt("auroc")} | {fmt("auprc")} | {fmt("macro_f1")} | {fmt("balanced_accuracy")} |')
    lines += ['', '## Selection comparisons', '', '- A1 vs A3 isolates Linear vs CLS-Attention scoring under the same 50/50 hybrid selection.', '- A2 vs A3 isolates 100% learned Top-K vs 50/50 exploration under CLS-Attention scoring.', '- A3 vs A4 isolates learned selection from random selection.', '- V0 vs A3 compares the historical scorer path with the repaired attention-derived hybrid path.', '- Dense vs sparse efficiency is recorded in `memory_benchmark.csv`.']
    (REPORT / 'formal_summary.md').write_text('\n'.join(lines) + '\n')

def main() -> None:
    marker = REPORT / 'evaluation_complete.marker'
    REPORT.mkdir(parents=True, exist_ok=True)
    while not all_ready():
        time.sleep(60)
    if marker.exists(): return
    write_training_summary()
    env = {**os.environ, 'CUDA_VISIBLE_DEVICES': '7'}
    command = [PYTHON, '-u', str(ROOT / 'scripts/formal/gastric_her2/evaluate.py'), '--manifest', str(REPORT / 'dataset_manifest.csv'), '--data-root', str(ROOT / 'data/datasets/pathbench_gastric_her2'), '--output-root', str(OUT), '--metrics-csv', str(REPORT / 'per_seed_metrics.csv'), '--predictions-csv', str(REPORT / 'test_predictions.csv'), '--device', 'cuda:0']
    result = subprocess.run(command, cwd=ROOT, env=env, text=True, capture_output=True)
    (REPORT / 'evaluation.log').write_text(result.stdout + '\n' + result.stderr)
    if result.returncode != 0: raise SystemExit(result.returncode)
    write_formal_summary()
    marker.write_text(json.dumps({'completed_at': time.time(), 'status': 'complete'}, indent=2))

if __name__ == '__main__': main()
