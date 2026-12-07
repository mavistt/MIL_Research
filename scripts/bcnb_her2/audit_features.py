"""Audit all downloaded BCNB CONCH v1 CSVs against the HF manifest."""
from __future__ import annotations
import argparse, csv, hashlib, json, math, time
from collections import Counter
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(); parser.add_argument("--project-root", type=Path, required=True); args = parser.parse_args()
    root = args.project_root.resolve(); data = root / "data/bcnb_her2_conch_v1/loc_path_data"
    feature_dir = data / "features/conch_v1/bcnb_csv"
    manifest = json.loads((data / "metadata/feature_manifest.json").read_text(encoding="utf-8"))
    expected = {Path(item["files"][0]["path"]).name: item for item in manifest if item.get("files")}
    files = sorted(feature_dir.glob("*.csv"), key=lambda path: int(path.stem)); started = time.perf_counter()
    errors=[]; rows_total=0; patch_counts=[]; sha_bad=0; nonfinite=0; duplicates=0; coord_bad=0; dims=Counter()
    for path in files:
        digest=hashlib.sha256();
        with path.open("rb") as handle:
            for block in iter(lambda: handle.read(1024*1024), b""): digest.update(block)
        local=set(); rows=0
        with path.open(newline="", encoding="utf-8") as handle:
            reader=csv.reader(handle); header=next(reader)
            dims[len(header)-1]+=1
            if header != [str(i) for i in range(512)] + ["patch_name"]: errors.append([path.name,"header"])
            for row in reader:
                rows += 1
                if len(row)!=513: errors.append([path.name,"width",rows,len(row)]); continue
                try:
                    values=[float(value) for value in row[:512]]
                    if not all(math.isfinite(value) for value in values): nonfinite += 1
                except ValueError: errors.append([path.name,"non_numeric",rows])
                name=row[512]; stem=name.rsplit("/",1)[-1].removesuffix(".jpg")
                pieces=stem.split("_")
                if len(pieces)!=4 or not all(piece.isdigit() for piece in pieces): coord_bad += 1
                if name in local: duplicates += 1
                local.add(name)
        patch_counts.append(rows); rows_total += rows
        item=expected.get(path.name)
        if item is None: errors.append([path.name,"missing_manifest"])
        else:
            if rows != int(item["feature_shape"][0]): errors.append([path.name,"patch_count",rows,item["feature_shape"][0]])
            if digest.hexdigest() != item["files"][0]["sha256"]: sha_bad += 1
    summary={"csv_files":len(files),"expected_csv_files":1058,"total_patches":rows_total,"min_patch_count":min(patch_counts),"max_patch_count":max(patch_counts),"mean_patch_count":sum(patch_counts)/len(patch_counts),"feature_dims":dict(dims),"nonfinite_rows":nonfinite,"duplicate_patch_names":duplicates,"unparseable_patch_coordinates":coord_bad,"sha256_mismatches":sha_bad,"errors":errors[:20],"error_count":len(errors),"elapsed_seconds":time.perf_counter()-started,"test_features_read":False}
    out=root/"reports/datasets/bcnb_her2/feature_audit.json"; out.parent.mkdir(parents=True,exist_ok=True); out.write_text(json.dumps(summary,indent=2),encoding="utf-8")
    print(json.dumps(summary,indent=2));
    if summary["error_count"] or summary["csv_files"] != 1058 or sha_bad or nonfinite or duplicates or coord_bad: raise SystemExit(2)

if __name__ == "__main__": main()
