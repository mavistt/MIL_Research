#!/usr/bin/env python3
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd


root = Path('/data2/lyt/WSI-MIL-ReSA-MIL-test-evaluation')
report = root / 'reports/revisitable_sparse_attention/test_evaluation'
manifest = json.loads((report / 'evaluation_manifest.json').read_text())
results = json.loads((report / 'metrics_all.json').read_text())
rows = []
for result in results:
    rows.append({
        'Dataset': result['dataset'], 'Model': result['model'], 'Seed': result['seed'], 'Status': result['status'],
        'Test WSI AUROC': result['test_wsi_default_0_5'].get('auroc'),
        'Test WSI Macro-F1': result['test_wsi_default_0_5'].get('macro_f1'),
        'Test Patient AUROC': result['test_patient_default_0_5'].get('auroc'),
        'Test Patient Macro-F1': result['test_patient_default_0_5'].get('macro_f1'),
        'Val threshold': result.get('threshold_from_validation'),
    })
frame = pd.DataFrame(rows)
lines = [
    '# Independent Frozen-Checkpoint Test Evaluation', '',
    'This report evaluates existing best-validation checkpoints only. No architecture change, retraining, new split, or Test-label threshold search was performed. Binary thresholds were selected on Validation predictions by maximum Macro-F1 and then frozen for Test.', '',
    '## Status policy', '',
    '- `formal_complete` entries are eligible for Mean ± Sample Std summaries.',
    '- V1 Seed 2 uses the existing `checkpoint_best.pt` and is labeled `partial_existing_checkpoint`; it is excluded from formal-complete aggregation.',
    '- Missing checkpoints remain explicitly listed in `evaluation_manifest.json` and are not imputed.', '',
    '## Per-seed default-threshold results', '',
]
if not frame.empty:
    columns = ['Dataset', 'Model', 'Seed', 'Status', 'Test WSI AUROC', 'Test WSI Macro-F1', 'Test Patient AUROC', 'Test Patient Macro-F1', 'Val threshold']
    lines += ['| ' + ' | '.join(columns) + ' |', '|---|---|---:|---|---:|---:|---:|---:|---:|']
    for _, row in frame.iterrows():
        values = []
        for col in columns:
            value = row[col]
            values.append('NA' if pd.isna(value) else f'{value:.4f}' if isinstance(value, float) else str(value))
        lines.append('| ' + ' | '.join(values) + ' |')
    lines.append('')
complete = frame[frame.Status == 'formal_complete']
if not complete.empty:
    lines += ['## Formal-complete mean ± sample std', '', '| Dataset | Model | Level | AUROC | Macro-F1 |', '|---|---|---|---:|---:|']
    for (dataset, model), group in complete.groupby(['Dataset', 'Model']):
        for level, auc_col, f1_col in [('WSI', 'Test WSI AUROC', 'Test WSI Macro-F1'), ('Patient', 'Test Patient AUROC', 'Test Patient Macro-F1')]:
            lines.append(f'| {dataset} | {model} | {level} | {group[auc_col].mean():.4f} ± {group[auc_col].std(ddof=1):.4f} | {group[f1_col].mean():.4f} ± {group[f1_col].std(ddof=1):.4f} |')
    lines.append('')
lines += [
    '## Threshold and BCNB calibration diagnostics', '',
    'See `test_metrics_by_seed.csv` and each per-checkpoint `metrics.json` for both default 0.5 and Validation-frozen thresholds, Positive-class AUPRC, Brier score, and positive/negative probability means. Test labels were used only after threshold freezing for final evaluation.', '',
    '## Learning and mechanism diagnostics', '',
    'Each `metrics.json` preserves checkpoint history when available and records Validation-only ReSA traces. V0 scorer updates, V1 CLS-interaction intervention, and V2 history-disabled Layer-2 Top-K changes are stored under the `mechanism` field. These diagnostics are not used to select Test results.', '',
    '## Provenance', '',
    '- `evaluation_manifest.json`: all requested entries and explicit missing/partial status.',
    '- `metrics_all.json`: complete per-seed JSON metrics and checkpoint SHA-256 provenance.',
    '- `test_metrics_by_seed.csv`: long-form WSI/Patient metrics.',
    '- `test_metrics_mean_std.csv`: formal-complete Mean ± Sample Std.',
    '- `predictions_*`: Validation and independent Test WSI/Patient predictions per checkpoint.',
    '- `frozen_test_evaluation.yaml`: evaluation protocol and requested matrix.',
]
(report / 'test_evaluation_report.md').write_text('\n'.join(lines) + '\n')
(report / 'status.md').write_text('# Evaluation status\n\n' + json.dumps(manifest, indent=2) + '\n')
print(report / 'test_evaluation_report.md')
