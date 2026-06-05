# Synthetic Experiments

This folder contains MATLAB scripts for the synthetic fixed-template temporal-network experiments used to evaluate DyLNC.

The synthetic data are generated from latent network components, temporal activation coefficients, an autonomous progression matrix, and a non-autonomous forcing term:

```matlab
C(t+1,:) = C(t,:)*F + B(t,:)
y_t      = A_true * C(t,:)'
```

The goal is to test whether DyLNC can recover interpretable latent network components and their dynamics from noisy temporal graph observations.

## Scripts

### 1. Generate synthetic temporal graphs

```matlab
generate_fixed_templates_F_B_temporal_adjacencies
```

Generates the synthetic fixed-template dataset, including:

* true latent network components,
* true coefficient trajectories,
* autonomous progression matrix,
* forcing sequence,
* clean temporal graph sequence,
* noisy observed temporal graph sequence.

The script creates an output folder named like:

```text
synthetic_fixed_templates_F_B_<timestamp>
```

and saves the main data file:

```text
synthetic_fixed_templates_F_B_data.mat
```

### 2. Run DyLNC and BTD/BCA baselines

```matlab
run_fixed_templates_F_B_proposed_and_BTD_comparison_noisyFit_cleanEval_2level
```

Runs the main comparison between:

1. DyLNC,
2. classical LL1-BTD,
3. symmetric BCA-BTD.

The solvers fit the noisy observed data, while the reported reconstruction errors are evaluated against the clean saved data when available.

Important settings are near the top of the script:

```matlab
cfg.syntheticRootName
cfg.syntheticRootDir
cfg.tensorlabPath
cfg.fitTarget
cfg.evalTarget
cfg.baselineLList
cfg.baselineRestarts
```

### 3. Run rollout-horizon ablation

```matlab
run_fixed_templates_F_B_rollout_consistency_K_sweep
```

Runs DyLNC with different multi-step consistency horizon sets:

```matlab
K = [1]
K = [1 2]
K = [1 2 5]
K = [1 2 3 5 8 13 18]
```

This experiment tests how multi-horizon rollout consistency affects the learned dynamics.

### 4. Compute true-template energy ranks

```matlab
compute_mean_true_template_energy90_99_stable_rank_current_datasets
```

Computes spectral diagnostics of the true/generated templates, including:

* 90% energy rank,
* 99% energy rank,
* stable rank.

These diagnostics are used to choose BTD block-rank values such as `L = 16` and `L = 29`.

### 5. Build the final LNC recovery table

```matlab
build_fixed_F_B_LNC_table_L16_L29_from_saved_results
```

Reloads saved DyLNC, BTD, and BCA-BTD results and rebuilds the table of LNC recovery metrics.

The table includes:

* temporal reconstruction error,
* nuclear norm,
* relative MSE to true LNC,
* within-LNC cosine distance,
* cross-LNC cosine distance,
* Hoyer sparsity.

## Typical Workflow

Run the scripts in this order:

```matlab
% Step 1: Generate synthetic data
generate_fixed_templates_F_B_temporal_adjacencies

% Step 2: Run DyLNC and BTD/BCA comparison
run_fixed_templates_F_B_proposed_and_BTD_comparison_noisyFit_cleanEval_2level
%using saved dataset 
cfg.syntheticRootName = '';

%and enter your tensorlab path in

cfg.tensorlabPath = '';

% Step 3: Run rollout-horizon ablation
run_fixed_templates_F_B_rollout_consistency_K_sweep
%using saved dataset 
cfg.syntheticRootName = '';



% Step 4: Compute energy-rank diagnostics
compute_mean_true_template_energy90_99_stable_rank_current_datasets
%enter the generated datasets

cfg.datasetRoots = {''};

% Step 5: Rebuild final table
build_fixed_F_B_LNC_table_L16_L29_from_saved_results
%enter saved DyLNC and BTD baselines with the following 

cfg.resultRootName ='';
```

## Requirements

The proposed DyLNC solver is written in MATLAB.

The BTD and BCA-BTD baseline scripts require Tensorlab. If Tensorlab is not already on the MATLAB path, set the path inside the relevant scripts:

```matlab
cfg.tensorlabPath = '/path/to/tensorlab';
```



