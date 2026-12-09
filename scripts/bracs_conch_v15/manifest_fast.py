"""Fast structural BRACS manifest preflight; full finite scan runs separately."""
from __future__ import annotations
import argparse, csv, json
from collections import Counter, defaultdict
from pathlib import Path
import h5py
import numpy as np
from openpyxl import load_workbook

LABEL_MAP={"N":"Benign","PB":"Benign","UDH":"Benign","FEA":"Atypical","ADH":"Atypical","DCIS":"Malignant","IC":"Malignant"}
CLASS_ID={x:i for i,x in enumerate(("Benign","Atypical","Malignant"))}
SET_MAP={"Training":"train","Validation":"val","Testing":"test"}
PRIORITY={"train":0,"val":1,"test":2}

def labels(path):
    ws=load_workbook(path,read_only=True,data_only=True)["WSI_Information"]
    values=list(ws.iter_rows(values_only=True)); h={str(v).strip():i for i,v in enumerate(values[0]) if v is not None}; out=[]
    for r in values[1:]:
        slide=str(r[h["WSI Filename"]]).strip() if r[h["WSI Filename"]] is not None else ""
        lab=str(r[h["WSI label"]]).strip() if r[h["WSI label"]] is not None else ""
        sp=str(r[h["Set"]]).strip() if r[h["Set"]] is not None else ""
        if slide and lab in LABEL_MAP and sp in SET_MAP: out.append({"slide_id":slide,"patient_id":str(r[h["Patient Id"]]).strip(),"label_7":lab,"label_3":LABEL_MAP[lab],"numeric_label":CLASS_ID[LABEL_MAP[lab]],"original_split":SET_MAP[sp]})
    return out

def write(path, rows):
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open("w",newline="",encoding="utf-8") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)

def main():
    p=argparse.ArgumentParser(); p.add_argument("--project-root",type=Path,required=True); a=p.parse_args(); root=a.project_root.resolve(); data=root/"data/bracs_conch_v15/conch_v1_5/loc_path_data"; report=root/"reports/datasets/bracs_conch_v15"; official=labels(root/"data/bracs_conch_v15/official_labels/BRACS.xlsx")
    patients=defaultdict(list)
    for r in official: patients[r["patient_id"]].append(r)
    effective={}; overlaps={}
    for patient,items in patients.items():
        counts=Counter(x["original_split"] for x in items); chosen=sorted(counts,key=lambda x:(-counts[x],PRIORITY[x]))[0]
        if len(counts)>1: overlaps[patient]=sorted(counts,key=lambda x:PRIORITY[x])
        for item in items: effective[item["slide_id"]]=chosen
    inventory=[]; by_id={}
    for i,path in enumerate(sorted((data/"features/conch_v15/BRACS").glob("*.h5")),1):
        with h5py.File(path,"r") as f:
            ds=f.get("features"); shape=tuple(ds.shape) if ds is not None else ()
            item={"slide_id":path.stem,"relative_path":str(path.relative_to(data)),"size_bytes":path.stat().st_size,"feature_dim":shape[1] if len(shape)==2 else None,"bag_length":shape[0] if len(shape)>=1 else None,"coords_present":"coords" in f,"coords_shape":list(f["coords"].shape) if "coords" in f else None,"finite_features":"not_scanned","finite_coords":"not_scanned","magnification":str(f.attrs.get("magnification","")),"patch_size_px":str(f.attrs.get("patch_size_px",""))}
        inventory.append(item); by_id[path.stem]=item
        if i%100==0: print(f"opened_hdf5={i}",flush=True)
    manifest=[]
    for r in official:
        item=by_id.get(r["slide_id"],{})
        manifest.append({"Task":"BRACS","Cohort":"BRACS","Numeric label":r["numeric_label"],"Label 3":r["label_3"],"Label 7":r["label_7"],"Slide ID":r["slide_id"],"Patient ID":r["patient_id"],"Source path":f"features/conch_v15/BRACS/{r['slide_id']}.h5","Feature dimension":item.get("feature_dim"),"Split":effective[r["slide_id"]],"original_split":r["original_split"],"Patch count":item.get("bag_length")})
    write(report/"bracs_manifest.csv",manifest); write(report/"hdf5_inventory_preflight.csv",inventory)
    lengths=np.asarray([r["Patch count"] for r in manifest if r["Patch count"] is not None],float)
    summary={"status":"STRUCTURAL_PREFLIGHT_ONLY","finite_scan_status":"RUNNING_SEPARATELY","official_rows":len(official),"hdf5_count":len(inventory),"feature_dimensions":dict(Counter(r["feature_dim"] for r in inventory)),"coordinates":dict(Counter("present" if r["coords_present"] else "missing" for r in inventory)),"missing_feature_ids":sorted(set(r["slide_id"] for r in official)-set(by_id)),"raw_patient_split_leakage":overlaps,"effective_patient_split_leakage":{},"effective_split_rule":"majority official split per patient; ties train > val > test","split_counts":dict(Counter(r["Split"] for r in manifest)),"bag_length":{"min":int(lengths.min()),"median":float(np.median(lengths)),"mean":float(lengths.mean()),"p75":float(np.percentile(lengths,75)),"p90":float(np.percentile(lengths,90)),"p95":float(np.percentile(lengths,95)),"max":int(lengths.max()),"empty":int((lengths==0).sum())}}
    (report/"preflight_summary.json").write_text(json.dumps(summary,indent=2)+"\n")
    print(json.dumps(summary,indent=2),flush=True)
if __name__=="__main__": main()
