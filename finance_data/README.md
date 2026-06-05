# Finance Experiments

This folder contains MATLAB/R scripts for the S&P 500 finance temporal-network experiments used with DyLNC.

The finance pipeline has four main stages:

1. Convert the raw stock-price data to CSV, if needed.
2. Build the `01_baseline_abs` preprocessed temporal graph sequence.
3. Run the proposed DyLNC solver on the saved `01_baseline_abs` data.
4. Select BTD ranks and run BTD-only comparison tables using the saved proposed model.

The main finance graph used here is:

```text
01_baseline_abs
```

This corresponds to rolling-window Pearson correlation of stock log-returns, followed by absolute value and top-density sparsification.

---

## Folder Structure

Expected local structure:

```text
real-data-finance/
├── README.md
├── convert_rds_to_csv_with_dates.R
├── build_finance_preprocessing_baseline_abs_only.m
├── run_finance01_proposed_only_solver.m
├── select_L_finance01_baseline_abs_snapshot_svd_only.m
├── run_finance01_L37_L50_BTD_only_table.m
└── stocks/
    ├── sp500-data-2016-2020.rds
    ├── sp500-data-2016-2020_converted.csv
    └── SP500-sectors.csv
```

Large generated output folders and `.mat` files should not usually be committed to GitHub. They can be regenerated locally.

---

## 1. Optional: Convert RDS stock data to CSV

Script:

```text
convert_rds_to_csv_with_dates.R
```

This script reads:

```text
stocks/sp500-data-2016-2020.rds
```

and writes:

```text
stocks/sp500-data-2016-2020_converted.csv
```

It recovers the date index from the RDS object and saves a CSV file with a real `Date` column.

Run in R or RStudio:

```r
source("convert_rds_to_csv_with_dates.R")
```

---

## 2. Build the finance preprocessing data

Script:

```text
build_finance_preprocessing_baseline_abs_only.m
```

This script creates only the preprocessing method:

```text
01_baseline_abs
```

The generation rule is:

```text
rolling log-return Pearson correlation
→ absolute value
→ keep strongest edges to target density
```

The script expects:

```text
stocks/sp500-data-2016-2020_converted.csv
stocks/SP500-sectors.csv
```

Important settings near the top of the script include:

```matlab
cfg.numStocks     = 100;
cfg.windowLength  = 60;
cfg.stepSize      = 10;
cfg.corrType      = 'Pearson';
cfg.targetDensity = 0.15;
```

Run in MATLAB:

```matlab
build_finance_preprocessing_baseline_abs_only
```

The script creates a timestamped output folder:

```text
finance_preprocessing_comparison_<timestamp>/
```

Inside it, the main saved data used by later scripts is:

```text
finance_preprocessing_comparison_<timestamp>/01_baseline_abs/adjacency_sequence.mat
```

This file contains the temporal edge matrix `Y`, upper-triangular edge indices `idx_i`, `idx_j`, sector labels, sector ordering, dates, and preprocessing diagnostics.

---

## 3. Run the proposed DyLNC solver only

Script:

```text
run_finance01_proposed_only_solver.m
```

This script runs the proposed DyLNC solver on the saved `01_baseline_abs` finance data. It does not run BTD baselines and does not require Tensorlab.

Before running, set the saved preprocessing folder:

```matlab
cfg.financePreprocessDir = '';
```

For example:

```matlab
cfg.financePreprocessDir = 'finance_preprocessing_comparison_YYYYMMDD_HHMMSS';
```

or, if the folder is elsewhere:

```matlab
cfg.financePreprocessDir = '/absolute/path/to/finance_preprocessing_comparison_YYYYMMDD_HHMMSS';
```

The method subfolder should remain:

```matlab
cfg.financeMethodSubdir = '01_baseline_abs';
```

Run in MATLAB:

```matlab
run_finance01_proposed_only_solver
```

The script saves a timestamped output folder:

```text
finance_proposed_only_<timestamp>/
```

Inside that output folder, the trained proposed model is saved as:

```text
trained_model.mat
```

under the corresponding run subdirectory.

---

## 4. Select BTD ranks from saved preprocessed finance data

Script:

```text
select_L_finance01_baseline_abs_snapshot_svd_only.m
```

This script searches for the saved preprocessed finance data and computes snapshot/template spectral diagnostics for choosing BTD block ranks.

It is intended to work with the saved `01_baseline_abs` data:

```text
finance_preprocessing_comparison_<timestamp>/01_baseline_abs/adjacency_sequence.mat
```

The goal is to obtain energy-rank choices such as 90% and 95% ranks, which can then be used as BTD block ranks in the BTD-only evaluation script.

Run in MATLAB:

```matlab
select_L_finance01_baseline_abs_snapshot_svd_only
```

---

## 5. Run BTD-only comparison table

Script:

```text
run_finance01_L37_L50_BTD_only_table.m
```

This script does not retrain the proposed DyLNC model. It loads an already saved proposed model and then trains only the Tensorlab BTD baselines.

Before running, set three paths.

### 5.1 Saved proposed model directory

Set:

```matlab
cfg.proposedDir = fullfile(pwd, ...
    '');
```

Example:

```matlab
cfg.proposedDir = fullfile(pwd, ...
    'finance_proposed_only_YYYYMMDD_HHMMSS');
```

This folder should contain the saved proposed `trained_model.mat` files.

### 5.2 Saved finance preprocessing directory

Set:

```matlab
cfg.financePreprocessDir = fullfile(pwd, '');
```

Example:

```matlab
cfg.financePreprocessDir = fullfile(pwd, ...
    'finance_preprocessing_comparison_YYYYMMDD_HHMMSS');
```

The script will use:

```matlab
cfg.financeMethodSubdir = '01_baseline_abs';
cfg.financeMatFile = fullfile(cfg.financePreprocessDir, ...
    cfg.financeMethodSubdir, 'adjacency_sequence.mat');
```

### 5.3 Tensorlab path

Set:

```matlab
cfg.tensorlabPath = '';
```

If Tensorlab is already on the MATLAB path, this can stay empty. Otherwise, set it to your local Tensorlab folder:

```matlab
cfg.tensorlabPath = '/absolute/path/to/tensorlab';
```

The BTD-only table script requires Tensorlab functions such as LL1-BTD and SDF/BCA-BTD routines.

Run in MATLAB:

```matlab
run_finance01_L37_L50_BTD_only_table
```

The script saves a timestamped output folder containing:

```text
finance01_rank90_95_BTD_table.csv
finance01_rank90_95_BTD_table.tex
finance01_rank90_95_BTD_results.mat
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

Run the finance pipeline in this order:

```matlab
% Step 1: Build the 01_baseline_abs preprocessed finance data
build_finance_preprocessing_baseline_abs_only

% Step 2: Run the proposed DyLNC solver
run_finance01_proposed_only_solver

% Step 3: Select BTD block ranks from saved finance data
select_L_finance01_baseline_abs_snapshot_svd_only

% Step 4: Run BTD-only table using saved proposed model and saved data
run_finance01_L37_L50_BTD_only_table
```

If the raw RDS file has not yet been converted to CSV, run first:

```r
source("convert_rds_to_csv_with_dates.R")
```

---


