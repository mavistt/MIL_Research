# PathBench candidate Bag Length audit

Scope: read-only, representative samples only. No model training, feature extraction, feature copying, or model code changes were performed.

## Source and method

- User-supplied `datasets.xlsx`: `D:/Desktop/datasets.xlsx` was available locally and its `feature status` and `Downstream Tasks` sheets were read.
- Server-side feature path cross-check: `/jhcnas7/Pathology/PathTasks/feature_path.xlsx`.
- Sampling: up to 2 CSV rows per listed cohort. Patch lengths came from matched `patches/*.h5` `coords` Dataset Shape. No `.pt` feature tensor or original WSI was loaded.
- The CSV row count is not assumed to equal WSI count when a row lists multiple slide tokens. Patient/case totals are reported separately.
- Encoder evidence is the actual `.../pt_files/uni2` directory path. Feature tensor dimension is intentionally not reloaded in this patch-count-only audit.

## Candidate recommendation

- Main candidate: **Gastric HER2**.
- Backup candidate: **Breast pTNM**.
- This is a screening recommendation, not a full-population estimate. A candidate with missing task↔feature mapping is not promoted solely from directory size.

## Important limitations

- Gastric Zhefuyi Feature Path recorded in `feature_path.xlsx` is `/project/vcompath/Gastric/downstream/ZFY_GC`, which is not mounted on this host; it is not treated as available.
- Breast Xijing-Surgery task CSV was not found at the requested `/jhcnas4/.../pTNM/data/` path during this audit; its Feature directories exist under `/jhcnas7/Pathology/Patches/Breast/Xijing/`, but no slide-level task mapping was assumed.
- Lung C-MET sampled task slides did not match the selected Nanfang Lung patch filenames, so it remains `Feature Ready = false` for this audit rather than being inferred from a whole directory.
- All numeric length distributions in `bag_length_statistics.csv` are sample-based and should not be interpreted as exact full-task quantiles.
- Storage check: `/data2` had about 768 GiB free and `/data3` about 153 GiB free at audit time; no copy was attempted.

## Outputs

See the five CSV files in this directory for the inspectable sample-level evidence and the mapping/encoder audit.
