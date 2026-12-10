#!/usr/bin/env python3
"""Wait for A1-A4 completion, then launch the eight baseline jobs once."""
from __future__ import annotations

import json
import os
import subprocess
import time
from pathlib import Path

ROOT = Path('/data2/lyt/gastric-her2-resa-attention-hybrid')
OUT = ROOT / 'outputs/formal_gastric_her2'
LOG = ROOT / 'reports/formal_gastric_her2/logs'
TRAIN = ROOT / 'scripts/formal/gastric_her2/train.py'
PYTHON = '/data2/lyt/WSI-MIL-ReSA-MIL/.venv/bin/python'

def ready() -> bool:
    for model in ('a1', 'a2', 'a3', 'a4'):
        for seed in (42, 123):
            p = OUT / model / f'seed_{seed}' / 'run_summary.json'
            if not p.exists():
                return False
            try:
                if json.loads(p.read_text()).get('status') != 'complete':
                    return False
            except Exception:
                return False
    return True

def main() -> None:
    marker = LOG / 'baselines_launched.marker'
    LOG.mkdir(parents=True, exist_ok=True)
    while not ready():
        time.sleep(60)
    if marker.exists():
        return
    assignments = [
        ('abmil', 42, 1), ('abmil', 123, 1),
        ('clam_sb', 42, 6), ('clam_sb', 123, 6),
        ('dense', 42, 0), ('dense', 123, 0),
        ('v0_reference', 42, 7), ('v0_reference', 123, 7),
    ]
    pids = []
    for model, seed, gpu in assignments:
        log = LOG / f'{model}_seed{seed}.log'
        env = {**os.environ, 'CUDA_VISIBLE_DEVICES': str(gpu)}
        command = [PYTHON, '-u', str(TRAIN), '--manifest', str(ROOT / 'reports/formal_gastric_her2/dataset_manifest.csv'), '--data-root', str(ROOT / 'data/datasets/pathbench_gastric_her2'), '--model', model, '--seed', str(seed), '--output-root', str(OUT), '--device', 'cuda:0', '--epochs', '40', '--patience', '8']
        with log.open('w') as handle:
            process = subprocess.Popen(command, cwd=ROOT, env=env, stdout=handle, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, start_new_session=True)
        pids.append(process.pid)
    marker.write_text(json.dumps({'pids': pids, 'launched_at': time.time()}, indent=2))

if __name__ == '__main__':
    main()
