# Phase 3B Execution Notes

- The first full Validation inference completed all `207 × 4 × 11 = 9,108` WSI-policy-budget rows and wrote `budget_per_wsi.csv` plus the initial summaries.
- Its first post-processing attempt failed only in patient-level bootstrap aggregation because the dynamic reference was indexed at WSI grain while the intervention was aggregated at patient grain. No model forward result was used from a failed or partial row.
- The failed output directory and log were retained on HPC as diagnostic records. The final report was regenerated from the completed WSI-level CSV after correcting the patient aggregation.
- The final analysis is inference-only with the frozen ReSA-25% Seed 0 checkpoint. No training, Test access, architecture change, or parameter search was performed.
