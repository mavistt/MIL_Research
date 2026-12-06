# Phase 2B.2 NSCLC Manifest Gate

Status: **PASS**

| Check | Result |
|---|---|
| expected_split_rows_and_patients | PASS |
| unique_slide_ids | PASS |
| no_patient_leakage | PASS |
| train_val_both_classes | PASS |
| train_val_feature_dim_1536 | PASS |
| patient_total_patch_consistency | PASS |
| max_train_patch_count_47520 | PASS |
| test_not_read | PASS |

Train/Val labels: {0: 371, 1: 363} / {0: 111, 1: 96}
Max Train Bag: {'slide_id': 'TCGA-J2-8192-01Z-00-DX1.A784F381-7906-480F-99A1-0B88005953A0', 'patient_id': 'TCGA-J2-8192', 'source_path': 'TCGA/TCGA-LUAD/TCGA-J2-8192-01Z-00-DX1.A784F381-7906-480F-99A1-0B88005953A0.h5', 'patch_count': 47520}

Test label access: **not performed**
Test HDF5 access: **not performed**
