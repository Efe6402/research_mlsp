# Primary School Day 2 Experiments

This folder contains MATLAB scripts for the Primary School Day 2 temporal-network experiments used with DyLNC.

The workflow has three main stages:

1. Run the proposed DyLNC solver on the Primary School Day 2 temporal graph.
2. Compute per-snapshot SVD energy ranks to select BTD block ranks.
3. Run BTD-only comparison tables using the already saved proposed model.

The main data file expected by these scripts is:

```text
PrimarySchoolTN_SecondDay_WeightedMean_13min.mat
```

---

## Folder Structure

Expected local structure:

```text
real-data-school/
├── README.md
├── PrimarySchoolTN_SecondDay_WeightedMean_13min.mat
├── run_primaryschool_day2_proposed_only_solver.m
├── compute_primaryschool_method2_snapshot_svd_energy_ranks.m
└── run_primaryschool_L38_L48_BTD_only_table.m
```

Large generated output folders and `.mat` result files should not usually be committed to GitHub. They can be regenerated locally.

---

## 1. Run the proposed DyLNC solver

Script:

```text
run_primaryschool_day2_proposed_only_solver.m
```

This script runs the proposed DyLNC solver only. It does not run BTD baselines and does not perform automatic BTD rank selection.

It uses only:

```text
PrimarySchoolTN_SecondDay_WeightedMean_13min.mat
```

The script should be placed in the same folder as the data file.

Run in MATLAB:

```matlab
run_primaryschool_day2_proposed_only_solver
```

The script saves a timestamped output folder such as:

```text
primaryschool_day2_proposed_only_rawC_Bfraction_reconError_<timestamp>/
```

Inside this folder, the trained proposed model is saved as:

```text
trained_model.mat
```

under the corresponding run subfolder.

The proposed solver learns:

* latent network components,
* temporal activation coefficients,
* autonomous progression matrix,
* non-autonomous forcing sequence,
* reconstruction and dynamical diagnostics.

---

## 2. Compute per-snapshot SVD energy ranks

Script:

```text
compute_primaryschool_method2_snapshot_svd_energy_ranks.m
```

This script computes per-snapshot SVD energy ranks for the Primary School temporal adjacency sequence.

It searches for:

```text
PrimarySchoolTN_SecondDay_WeightedMean_13min.mat
```

first in the current folder, and then recursively under the current folder.

Run in MATLAB:

```matlab
compute_primaryschool_method2_snapshot_svd_energy_ranks
```

The script reports candidate BTD block ranks using the mean per-snapshot energy rank. In the current setup, it computes energy ranks for levels such as:

```matlab
cfg.energyLevels = [0.85 0.90 0.95];
```

It saves outputs in a folder such as:

```text
primaryschool_method2_snapshot_svd_energy_ranks_<timestamp>/
```

Main outputs include:

```text
method2_per_snapshot_svd_energy_rank_summary.csv
method2_per_snapshot_svd_energy_ranks_by_snapshot.csv
method2_candidate_L_values.txt
method2_per_snapshot_svd_energy_rank_results.mat
```

These ranks are used to choose BTD block ranks such as:

```text
L = 38
L = 48
```

---

## 3. Run BTD-only table using saved proposed model

Script:

```text
run_primaryschool_L38_L48_BTD_only_table.m
```

This script does not retrain the proposed DyLNC model. It loads an already saved proposed model and then trains only the Tensorlab BTD baselines.

It evaluates two prescribed BTD block ranks:

```text
L = 38
L = 48
```

corresponding to energy-rank settings.

Before running, set the saved proposed model path:

```matlab
cfg.proposedDir = fullfile(pwd, ...
    '');
```

For example:

```matlab
cfg.proposedDir = fullfile(pwd, ...
    'primaryschool_day2_proposed_only_rawC_Bfraction_reconError_YYYYMMDD_HHMMSS');
```

The script also expects the Primary School data file:

```matlab
cfg.sequenceMatFile = fullfile(pwd, ...
    'PrimarySchoolTN_SecondDay_WeightedMean_13min.mat');
```

If available, the script first tries to use the saved edge matrix from the proposed-result folder:

```matlab
cfg.loadedEdgeMatFile = fullfile(cfg.proposedDir, ...
    'loaded_edge_matrices_and_config.mat');
```

Otherwise, it falls back to loading the original Primary School `.mat` sequence.

Tensorlab is required for the BTD baselines. Set the Tensorlab path here:

```matlab
cfg.tensorlabPath = '';
```

If Tensorlab is already on the MATLAB path, this can stay empty. Otherwise, set it locally:

```matlab
cfg.tensorlabPath = '/absolute/path/to/tensorlab';
```

Run in MATLAB:

```matlab
run_primaryschool_L38_L48_BTD_only_table
```

The script saves a timestamped output folder such as:

```text
primaryschool_BTD_only_L38_L48_rank90_95_<timestamp>/
```

Main outputs include:

```text
primaryschool_rank90_95_BTD_table.csv
primaryschool_rank90_95_BTD_table.tex
primaryschool_rank90_95_BTD_results.mat
```

The table compares:

```text
Proposed
Classical BTD
BCA-BTD
```

using metrics such as:

* relative reconstruction error,
* Hoyer sparsity,
* nuclear norm,
* pairwise cosine distance between templates.

---

## Typical Workflow

Run the Primary School Day 2 pipeline in this order:

```matlab
% Step 1: Run proposed DyLNC model
run_primaryschool_day2_proposed_only_solver

% Step 2: Compute candidate BTD block ranks
compute_primaryschool_method2_snapshot_svd_energy_ranks

% Step 3: Run BTD-only table using saved proposed model
run_primaryschool_L38_L48_BTD_only_table
```

Before Step 3, update:

```matlab
cfg.proposedDir = fullfile(pwd, ...
    '');
```

and, if needed:

```matlab
cfg.tensorlabPath = '';
```

---


Then each user can set these paths locally before running.

