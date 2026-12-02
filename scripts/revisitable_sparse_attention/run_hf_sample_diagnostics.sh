#!/usr/bin/env bash
set -u

ROOT="/data2/lyt/WSI-MIL-Resarch"
SCRIPT="experiments/revisitable_sparse_attention/dataset_feature_audit/diagnostics/diagnose_hf_download.py"
OUT="experiments/revisitable_sparse_attention/dataset_feature_audit/diagnostics"
cd "$ROOT"

samples=(
  "TCGA/TCGA-LUAD/TCGA-05-4384-01Z-00-DX1.CA68BF29-BBE3-4C8E-B48B-554431A9EE13.h5"
  "TCGA/TCGA-LUAD/TCGA-05-4425-01Z-00-DX1.82B093EE-49BC-4FD9-91AC-4CC89944309D.h5"
  "TCGA/TCGA-LUSC/TCGA-56-8082-01Z-00-DX1.f0056ce7-58cf-4fc7-b249-ddeadeafafb3.h5"
  "TCGA/TCGA-LUSC/TCGA-63-A5MH-01Z-00-DX1.596077FF-9CE1-4EA7-9BB6-222C69872CA4.h5"
  "TCGA/TCGA-KICH/TCGA-KN-8432-01Z-00-DX1.D4136A31-C2DC-432C-96FB-FD5EE47ECC0D.h5"
  "TCGA/TCGA-KICH/TCGA-KN-8433-01Z-00-DX1.4AE64138-3E04-46AC-B905-52CB71261230.h5"
  "TCGA/TCGA-KIRC/TCGA-A3-A8CQ-01Z-00-DX1.78DA0827-5FB8-4B9F-A845-22F85830B5FB.h5"
  "TCGA/TCGA-KIRC/TCGA-A3-3365-01Z-00-DX1.dc5b8d77-b5ba-47c8-b536-a8f1ed458ed3.h5"
  "TCGA/TCGA-KIRP/TCGA-A4-7288-01Z-00-DX1.48597193-160b-486a-9711-f26d24dabeb5.h5"
  "TCGA/TCGA-KIRP/TCGA-A4-8310-01Z-00-DX1.62A765FE-C8B8-4017-A37A-CD7B66CB07AD.h5"
)

index=0
for filename in "${samples[@]}"; do
  index=$((index + 1))
  sample_dir="$OUT/sample_$index"
  mkdir -p "$sample_dir"
  .venv/bin/python "$SCRIPT" \
    --repo-id sofieneb/uni2h_features \
    --filename "$filename" \
    --output-dir "$sample_dir" \
    > "$sample_dir/stdout.log" 2>&1
done
echo "completed=$index"
