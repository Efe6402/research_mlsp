function run_fixed_templates_F_B_rollout_consistency_K_sweep()
%RUN_FIXED_TEMPLATES_F_B_ROLLOUT_CONSISTENCY_K_SWEEP
%
% End-to-end proposed-solver-only rollout-consistency experiment for the
% synthetic fixed-template F+B dataset:
%
%   synthetic_fixed_templates_F_B_20260523_030503
%
% This script keeps the proposed capped-simplex spectral learned-B solver
% exactly in the same BCD/ADMM style as the uploaded comparison script, but
% removes the BTD/BCA baselines. It trains four proposed-solver cases that
% differ only in the multi-step consistency horizon set:
%
%   K = [1]
%   K = [1 2]
%   K = [1 2 5]
%   K = [1 2 3 5 8 13 18]
%
% All cases use no J_full / full rollout objective term. After each training
% run, the script saves the existing figures and additionally saves:
%   - target/true temporal adjacency snapshots,
%   - reconstruction using learned C, i.e., A*C',
%   - reconstruction using the F,B rollout coefficients and the learned A.
%
% After all four runs finish, it saves a joint comparison figure and a CSV
% table comparing the rollout reconstruction errors.
%
% Run:
%   run_fixed_templates_F_B_rollout_consistency_K_sweep

clc;
close all force;
set(groot,'DefaultFigureVisible','off');
set(0,'DefaultFigureVisible','off');

rng(20260523);

cfg = default_config();

% -------------------------------------------------------------------------
% User-editable paths/options
% -------------------------------------------------------------------------
% Folder name created by generate_fixed_templates_F_B_temporal_adjacencies.
cfg.syntheticRootName = 'synthetic_fixed_templates_F_B_20260526_150821';  % replace it with your own  generated data 

% Leave empty to auto-search under pwd, parent(pwd), and recursively under pwd.
% Or set absolute path, e.g.
% cfg.syntheticRootDir = '/Users/.../synthetic_fixed_templates_F_B_20260523_030503';
cfg.syntheticRootDir = '';

% Optional Tensorlab path. Set to '' if Tensorlab is already on MATLAB path.
% Example:
% cfg.tensorlabPath = '';   % no Tensorlab needed: BTD/BCA baselines are disabled
cfg.tensorlabPath = '';   % no Tensorlab needed: BTD/BCA baselines are disabled

% Fit target:
%   'observed' : fit Y_obs / X_obs  (default; same as clean if generator noiseRelStd=0)
%   'clean'    : fit Y_clean / X_clean
cfg.fitTarget = 'observed';

% BTD/BCA baselines are disabled. These fields are retained only so unused
% legacy helper functions in the file do not require edits.
cfg.baselineLList = [];
cfg.baselineRestarts = 0;

% Turn proposed solver on/off. BTD/BCA baselines are intentionally disabled.
cfg.runProposedSolver = true;
cfg.runPureOriginalBTD = false;
cfg.runBCASymmetricBTD = false;

% Proposed run selection: the four K-consistency scenarios below.
cfg.proposedRunIndices = 1:4;

% Output root.
stamp = datestr(now,'yyyymmdd_HHMMSS');
outBase = fullfile(pwd, ['fixed_templates_F_B_rollout_consistency_K_sweep_' stamp]);
if ~exist(outBase,'dir'); mkdir(outBase); end

diary(fullfile(outBase,'run_log.txt'));

fprintf('\n============================================================\n');
fprintf('Fixed-template F+B synthetic data: proposed solver rollout-consistency K sweep\n');
fprintf('============================================================\n');
fprintf('Output root:\n  %s\n', outBase);

if ~isempty(cfg.tensorlabPath)
    if isfolder(cfg.tensorlabPath)
        addpath(genpath(cfg.tensorlabPath));
        fprintf('Added Tensorlab path:\n  %s\n', cfg.tensorlabPath);
    else
        warning('cfg.tensorlabPath does not exist: %s', cfg.tensorlabPath);
    end
end

rootDir = resolve_fixed_templates_root(cfg);
dataFile = fullfile(rootDir, 'synthetic_fixed_templates_F_B_data.mat');
if ~isfile(dataFile)
    error('Cannot find synthetic data file:\n  %s', dataFile);
end

fprintf('Synthetic fixed-template data root:\n  %s\n', rootDir);
fprintf('Synthetic data file:\n  %s\n', dataFile);

% No Tensorlab baseline check is needed in this proposed-only K-sweep.

% -------------------------------------------------------------------------
% Load generated data
% -------------------------------------------------------------------------
[Yobs, Xobs, Yclean, Xclean, N, idx_i, idx_j, synMeta, trueData] = ...
    load_fixed_templates_F_B_data(dataFile);

if strcmpi(cfg.fitTarget,'clean')
    if isempty(Yclean) || isempty(Xclean)
        error('cfg.fitTarget="clean", but Y_clean/X_clean were not found.');
    end
    Yfit = Yclean;
    Xfit = Xclean;
    fitDataName = 'clean';
else
    Yfit = Yobs;
    Xfit = Xobs;
    fitDataName = 'observed';
end

fprintf('\nFit target: %s\n', fitDataName);
fprintf('Fit Y: E=%d, T=%d, range=[%.6g, %.6g]\n', ...
    size(Yfit,1), size(Yfit,2), min(Yfit(:)), max(Yfit(:)));

% -------------------------------------------------------------------------
% Configure proposed solver for this generated data
% -------------------------------------------------------------------------
cfg.R = trueData.Rtrue;
cfg.financeMeta = synMeta;
cfg.snapshotLabels = "t=" + string((1:size(Yfit,2)).');
cfg.startHour = 1;
cfg.endHour = size(Yfit,2);
cfg.useSnapshotXAxis = true;
cfg.dtHoursForTheta = getfield_safe(trueData, 'dtHours', 1.0);

% Important: match the generator's true capped-simplex geometry.
if isfield(trueData,'mA') && isfinite(trueData.mA)
    cfg.mA = trueData.mA;
end
if isfield(trueData,'uA') && isfinite(trueData.uA)
    cfg.uA = trueData.uA;
end
cfg.templateScaleMode = 'fixed';

fprintf('Proposed solver R=%d, mA=%.6g, uA=%.6g\n', cfg.R, cfg.mA, cfg.uA);

pre = preanalyze_data({Yfit}, cfg);
write_preanalysis(fullfile(outBase,'synthetic_data_preanalysis.txt'), pre, cfg);
plot_data_preanalysis({Yfit}, cfg, fullfile(outBase,'synthetic_total_mass_preanalysis.png'));

save(fullfile(outBase,'loaded_synthetic_data_for_comparison.mat'), ...
    'Yobs','Xobs','Yclean','Xclean','Yfit','Xfit','fitDataName', ...
    'N','idx_i','idx_j','synMeta','trueData','cfg','pre','-v7.3');

allRows = {};

% -------------------------------------------------------------------------
% Proposed solver
% -------------------------------------------------------------------------
proposed = [];
if cfg.runProposedSolver
    fprintf('\n============================================================\n');
    fprintf('Running proposed capped-simplex spectral learned-B solver\n');
    fprintf('============================================================\n');

    propDir = fullfile(outBase, 'proposed_solver_primaryschool_R2_style');
    if ~exist(propDir,'dir'); mkdir(propDir); end

    runListAll = make_run_list(cfg);
    idx = cfg.proposedRunIndices;
    idx = idx(idx >= 1 & idx <= numel(runListAll));
    if isempty(idx)
        error('cfg.proposedRunIndices selected no valid runs.');
    end
    runList = runListAll(idx);

    proposedModels = cell(numel(runList),1);
    proposedMetrics = cell(numel(runList),1);
    proposedDirs = cell(numel(runList),1);

    for ridx = 1:numel(runList)
        cfgRun = merge_config(cfg, runList(ridx));
        cfgRun.R = cfg.R;
        cfgRun.mA = cfg.mA;
        cfgRun.uA = cfg.uA;
        cfgRun.templateScaleMode = 'fixed';
        cfgRun.financeMeta = synMeta;
        cfgRun.snapshotLabels = cfg.snapshotLabels;
        cfgRun.useSnapshotXAxis = cfg.useSnapshotXAxis;
        cfgRun.startHour = cfg.startHour;
        cfgRun.endHour = cfg.endHour;
        cfgRun.dtHoursForTheta = cfg.dtHoursForTheta;
        cfgRun = finalize_ridge_weights(cfgRun, {Yfit});

        runTag = sprintf('R%d_%02d_%s', cfgRun.R, ridx, sanitize_name(cfgRun.runName));
        runDir = fullfile(propDir, runTag);
        if ~exist(runDir,'dir'); mkdir(runDir); end

        fprintf('\n--- Proposed run %d/%d: %s ---\n', ridx, numel(runList), cfgRun.runName);
        fprintf('lambdaStar=%.3g beta=%.3g lambdaB=%.3g muC=%.3g full=%.3g\n', ...
            cfgRun.lambdaStar, cfgRun.beta, cfgRun.lambdaB, cfgRun.muSmoothC, cfgRun.fullRolloutWeight);
        fprintf('K=%s weights=%s\n', mat2str(cfgRun.dynHorizons), mat2str(cfgRun.dynWeights));

        model = train_progression_model({Yfit}, N, idx_i, idx_j, cfgRun, runTag, runDir);
        model = sort_components_by_coefficient_peak(model, {Yfit}, N, idx_i, idx_j, cfgRun);
        model.runName = cfgRun.runName;
        model.experimentName = sprintf('fixed_templates_F_B_%s', fitDataName);
        model.cfgUsed = cfgRun;

        metrics = compute_all_metrics(model, {Yfit}, cfgRun);
        model.finalMetrics = metrics;

        save(fullfile(runDir,'trained_model.mat'), ...
            'model','cfgRun','metrics','synMeta','trueData','fitDataName','-v7.3');

        plot_model_outputs(model, {Yfit}, N, idx_i, idx_j, cfgRun, {'Synthetic fixed F+B'}, runDir);
        plot_proposed_true_template_comparison(model, trueData, N, idx_i, idx_j, cfgRun, runDir);
        plot_true_CFB_vs_learned(model, trueData, cfgRun, runDir);
        save_and_plot_rollout_reconstructions_for_run(Yfit, trueData, model, N, idx_i, idx_j, cfgRun, runDir);
        close all force;

        proposedModels{ridx} = model;
        proposedMetrics{ridx} = metrics;
        proposedDirs{ridx} = runDir;

        allRows(end+1,:) = {trueData.Rtrue, 'proposed', cfgRun.R, NaN, ridx, cfgRun.runName, ...
            metrics.meanRecRel, NaN, metrics.meanMultiHorizonRel, metrics.meanDynFullRel, ...
            metrics.meanForcingFrac, metrics.rhoF, runDir}; %#ok<AGROW>
    end

    recVals = cellfun(@(m) m.meanRecRel, proposedMetrics);
    [~,bestIdx] = min(recVals);
    proposed.model = proposedModels{bestIdx};
    proposed.metrics = proposedMetrics{bestIdx};
    proposed.dir = proposedDirs{bestIdx};
    proposed.bestIdx = bestIdx;
    proposed.allModels = proposedModels;
    proposed.allMetrics = proposedMetrics;
    proposed.runList = runList;

    fprintf('\nBest proposed run by reconstruction: %d/%d, rel=%.6e\n', ...
        bestIdx, numel(runList), proposed.metrics.meanRecRel);
end

% -------------------------------------------------------------------------
% Joint rollout-consistency comparison across the four K scenarios
% -------------------------------------------------------------------------
compDir = fullfile(outBase, 'rollout_consistency_comparative_figures');
if ~exist(compDir,'dir'); mkdir(compDir); end

if ~isempty(proposed)
    plot_joint_rollout_consistency_summary(Yfit, trueData, proposed, N, idx_i, idx_j, cfg, compDir);
end

write_master_comparison_summary(fullfile(outBase,'summary_proposed_rolloutK_all.csv'), allRows);
save(fullfile(outBase,'all_results_rollout_consistency_K_sweep.mat'), ...
    'proposed','cfg','allRows','trueData','synMeta','fitDataName','-v7.3');

fprintf('\nDONE.\nAll results saved under:\n  %s\n', outBase);

diary off;
close all force;
set(groot,'DefaultFigureVisible','on');
set(0,'DefaultFigureVisible','on');
end

% =========================================================================
% Configuration: proposed solver options
% =========================================================================
function cfg = default_config()
% 
% for the proposed solver. BTD/Tensorlab baselines are disabled in this K-sweep.

cfg.R = 2;

% Use fixed geometry, later overwritten by the loaded generator cfg.
cfg.templateScaleMode = 'fixed';
cfg.mA = 1.0;
cfg.uA = 9.5e-3;

cfg.dataDrivenTargetCoeffSum = 1.0;
cfg.dataDrivenCapQuantile = 0.995;
cfg.dataDrivenCapMultiplier = 1.5;
cfg.dataDrivenCapMinRatio = 0.01;
cfg.dataDrivenCapMaxRatio = 0.20;

% Defaults overwritten per MR run.
cfg.lambdaStar = 2e-2;
cfg.beta       = 5e-2;
cfg.nu         = 3e-1;
cfg.muSmoothC  = 2e-2;
cfg.rhoC       = 0.0;
cfg.etaF       = 5e-1;
cfg.lambdaF    = 1e-3;
cfg.lambdaB    = 5e-2;
cfg.muSmoothB  = 0.0;

cfg.dynHorizons = 1;
cfg.dynWeights  = cfg.nu;
cfg.fullRolloutWeight = 0.0;

cfg.fStepsPerOuter = 6;
cfg.alphaFMax = 1.0;
cfg.alphaFMin = 1e-12;
cfg.fBacktrackMax = 30;

cfg.maxOuter = 3000;
cfg.minOuter = 25;
cfg.objRelTol = 5e-7;
cfg.printEvery = 1;

cfg.nmfIters = 300;
cfg.initCRefineIters = 200;
cfg.initEps = 1e-12;

cfg.aSweepsPerOuter = 1;
cfg.alphaAMax = 1.0;
cfg.alphaAMin = 1e-12;
cfg.aBacktrackMax = 14;

cfg.admmMaxIter = 300;
cfg.admmTol = 1e-4;
cfg.admmRhoScale = 1.0;

cfg.cStepsPerOuter = 2;
cfg.alphaCMax = 1.0;
cfg.alphaCMin = 1e-12;
cfg.cBacktrackMax = 24;

cfg.armijoSigma = 1e-4;
cfg.backtrackTau = 0.5;

cfg.eps = 1e-12;
cfg.zeroTol = 1e-12;

% Time/plotting.
cfg.useSnapshotXAxis = true;
cfg.snapshotLabels = strings(0,1);
cfg.startHour = 1;
cfg.endHour = 40;
cfg.dtHoursForTheta = 13/60;

cfg.templatePercentileForCaxis = 99.7;
cfg.adjPercentileForCaxis = 99.5;
cfg.plotDPI = 220;
cfg.adjColormapName = 'parula';
cfg.drawSectorBoundaries = false;
cfg.drawSectorTicks = false;
cfg.plotTopKPredictedSupport = false;
cfg.plotSoftThresholdPrediction = false;
cfg.plotMultiStepLocalDiagnostics = true;

% Tensorlab baseline controls retained only for compatibility; baselines are disabled.
cfg.tensorlabPath = '';
cfg.baselineLList = [1 2 3 4];
cfg.baselineRestarts = 5;
cfg.tensorlabMaxIter = 300;
cfg.tensorlabTolFun = 1e-8;
cfg.tensorlabTolX = 1e-8;
cfg.tensorlabCGMaxIter = 250;
cfg.tensorlabDisplay = 0;
cfg.baselineIgnoreDiagonalInFit = true;

cfg.runProposedSolver = true;
cfg.runPureOriginalBTD = false;
cfg.runBCASymmetricBTD = false;
cfg.proposedRunIndices = 1:4;
end

function runList = make_run_list(baseCfg) %#ok<INUSD>
% Four matched proposed-solver cases for isolating the effect of multi-step
% rollout consistency.  All other hyperparameters are kept fixed, and
% fullRolloutWeight is always zero.
runs = cell(0,1);

commonModelType = 'learnedB';
commonNu        = 0.40;
commonMuC       = 0.02;
commonEtaF      = 0.45;
commonLambdaB   = 0.01;
commonMuB       = 0.0;
commonLambdaStar= 5e-2;
commonBeta      = 5e-2;
commonRhoC      = 0.0;
noFull          = 0.0;

% 1) One-step consistency only.
runs{end+1,1} = make_run('K01_only_k1_noFull_NUC02_lamB0p04', ...
    commonModelType, commonNu, commonMuC, commonEtaF, commonLambdaB, commonMuB, ...
    commonLambdaStar, commonBeta, commonRhoC, ...
    [1], [0.40], noFull);

% 2) Short two-step consistency.
runs{end+1,1} = make_run('K02_k1_k2_noFull_NUC02_lamB0p04', ...
    commonModelType, commonNu, commonMuC, commonEtaF, commonLambdaB, commonMuB, ...
    commonLambdaStar, commonBeta, commonRhoC, ...
    [1 2], [0.40 0.30], noFull);

% 3) Short + medium consistency.
runs{end+1,1} = make_run('K03_k1_k2_k5_noFull_NUC02_lamB0p04', ...
    commonModelType, commonNu, commonMuC, commonEtaF, commonLambdaB, commonMuB, ...
    commonLambdaStar, commonBeta, commonRhoC, ...
    [1 2 5], [0.40 0.30 0.18], noFull);

% 4) Long local multi-step consistency.
runs{end+1,1} = make_run('K04_k1_k2_k3_k5_k8_k13_k18_noFull_NUC02_lamB0p04', ...
    commonModelType, commonNu, commonMuC, commonEtaF, commonLambdaB, commonMuB, ...
    commonLambdaStar, commonBeta, commonRhoC, ...
    [1 2 3 5 8 13 18], [0.40 0.30 0.24 0.18 0.12 0.075 0.030], noFull);

runList = vertcat(runs{:});
end

% =========================================================================
% Fixed-template synthetic data loading
% =========================================================================
function rootDir = resolve_fixed_templates_root(cfg)
if isfield(cfg,'syntheticRootDir') && ~isempty(cfg.syntheticRootDir)
    rootDir = cfg.syntheticRootDir;
    if ~isfolder(rootDir)
        error('cfg.syntheticRootDir does not exist:\n  %s', rootDir);
    end
    return;
end

candidates = {};
candidates{end+1} = fullfile(pwd, cfg.syntheticRootName);
candidates{end+1} = fullfile(fileparts(pwd), cfg.syntheticRootName);

for k = 1:numel(candidates)
    if isfolder(candidates{k})
        rootDir = candidates{k};
        return;
    end
end

D = dir(fullfile(pwd, '**', cfg.syntheticRootName));
D = D([D.isdir]);
if ~isempty(D)
    rootDir = fullfile(D(1).folder, D(1).name);
    return;
end

error(['Could not find synthetic data folder "%s".\n', ...
       'Set cfg.syntheticRootDir at the top of this script to the absolute folder path.'], cfg.syntheticRootName);
end

function [Yobs, Xobs, Yclean, Xclean, N, idx_i, idx_j, meta, trueData] = ...
    load_fixed_templates_F_B_data(dataFile)

S = load(dataFile);

if isfield(S,'Y_obs')
    Yobs = double(S.Y_obs);
elseif isfield(S,'Yobs')
    Yobs = double(S.Yobs);
else
    error('Data file must contain Y_obs or Yobs.');
end
Yobs(~isfinite(Yobs)) = 0;
Yobs = max(Yobs,0);

if isfield(S,'Y_clean')
    Yclean = double(S.Y_clean);
elseif isfield(S,'Yclean')
    Yclean = double(S.Yclean);
else
    Yclean = [];
end
if ~isempty(Yclean)
    Yclean(~isfinite(Yclean)) = 0;
    Yclean = max(Yclean,0);
end

[E,T] = size(Yobs);
Nfloat = (1 + sqrt(1 + 8*E))/2;
N = round(Nfloat);
if abs(N-Nfloat) > 1e-8
    error('Y has E=%d rows, not N*(N-1)/2.', E);
end

if isfield(S,'idx_i') && isfield(S,'idx_j')
    idx_i = double(S.idx_i(:));
    idx_j = double(S.idx_j(:));
else
    [idx_i, idx_j] = upper_tri_indices(N);
end

if isfield(S,'X_obs')
    Xobs = double(S.X_obs);
elseif isfield(S,'W_Cube2')
    Xobs = double(S.W_Cube2);
else
    Xobs = edge_matrix_to_tensor_local(Yobs, N, idx_i, idx_j);
end
Xobs(~isfinite(Xobs)) = 0;
Xobs = max(Xobs,0);

if isfield(S,'X_clean')
    Xclean = double(S.X_clean);
elseif ~isempty(Yclean)
    Xclean = edge_matrix_to_tensor_local(Yclean, N, idx_i, idx_j);
else
    Xclean = [];
end
if ~isempty(Xclean)
    Xclean(~isfinite(Xclean)) = 0;
    Xclean = max(Xclean,0);
end

meta = make_fixed_template_meta(S, N, T);

trueData = struct();
trueData.sourceFile = dataFile;
trueData.N = N;
trueData.E = E;
trueData.T = T;
trueData.Rtrue = 2;

if isfield(S,'A1_mat') && isfield(S,'A2_mat')
    trueData.Atrue = cat(3, double(S.A1_mat), double(S.A2_mat));
    trueData.A1_mat = double(S.A1_mat);
    trueData.A2_mat = double(S.A2_mat);
elseif isfield(S,'A_true')
    Aedge = double(S.A_true);
    trueData.Rtrue = size(Aedge,2);
    trueData.Atrue = zeros(N,N,trueData.Rtrue);
    for r = 1:trueData.Rtrue
        trueData.Atrue(:,:,r) = vec_to_symmat(Aedge(:,r), N, idx_i, idx_j);
    end
end

if isfield(S,'A_true')
    trueData.Aedges = double(S.A_true);
elseif isfield(trueData,'Atrue')
    trueData.Aedges = zeros(E, size(trueData.Atrue,3));
    for r = 1:size(trueData.Atrue,3)
        trueData.Aedges(:,r) = symmat_to_vec(trueData.Atrue(:,:,r), idx_i, idx_j);
    end
end

if isfield(S,'C_true');     trueData.Ctrue = double(S.C_true); end
if isfield(S,'B_true');     trueData.Btrue = double(S.B_true); end
if isfield(S,'F_true');     trueData.Ftrue = double(S.F_true); end
if isfield(S,'Theta_true'); trueData.ThetaTrue = double(S.Theta_true); end
if isfield(S,'cfg')
    trueData.generatorCfg = S.cfg;
    if isfield(S.cfg,'mA'); trueData.mA = double(S.cfg.mA); end
    if isfield(S.cfg,'uA'); trueData.uA = double(S.cfg.uA); end
    if isfield(S.cfg,'dtHours'); trueData.dtHours = double(S.cfg.dtHours); end
else
    trueData.mA = NaN;
    trueData.uA = NaN;
    trueData.dtHours = 1.0;
end
if isfield(trueData,'Aedges')
    trueData.Rtrue = size(trueData.Aedges,2);
elseif isfield(trueData,'Atrue')
    trueData.Rtrue = size(trueData.Atrue,3);
end

fprintf('Loaded %s\n', dataFile);
fprintf('  N=%d, E=%d, T=%d, Rtrue=%d\n', N, E, T, trueData.Rtrue);
fprintf('  observed Y range=[%.6g, %.6g]\n', min(Yobs(:)), max(Yobs(:)));
if ~isempty(Yclean)
    fprintf('  clean Y range=[%.6g, %.6g]\n', min(Yclean(:)), max(Yclean(:)));
end
if isfield(trueData,'mA')
    fprintf('  generator mA=%.6g, uA=%.6g\n', trueData.mA, trueData.uA);
end
end

function meta = make_fixed_template_meta(S, N, T)
meta = struct();
meta.N = N;
meta.E = N*(N-1)/2;
meta.T = T;
meta.methodName = 'fixed_templates_F_B_synthetic';
meta.tickers = "node_" + string((1:N).');
meta.sectorOrder = (1:N).';
meta.sectorLabels = repmat("Synthetic", N, 1);
meta.sectorKnown = true(N,1);
meta.sectorNames = "Synthetic";
meta.sectorBoundaries = [];
meta.sectorBlockMid = N/2;
meta.sectorColors = [0.3 0.3 0.3];

% The generator creates spatial blocks. If you later add block metadata,
% this section can sort by it.
if isfield(S,'sectorOrder')
    so = double(S.sectorOrder(:));
    if numel(so)==N; meta.sectorOrder = so; end
end
end

function X = edge_matrix_to_tensor_local(Y, N, idx_i, idx_j)
T = size(Y,2);
X = zeros(N,N,T);
for t = 1:T
    X(:,:,t) = vec_to_symmat(Y(:,t), N, idx_i, idx_j);
end
end

function val = getfield_safe(S, name, defaultVal)
if isstruct(S) && isfield(S,name)
    val = S.(name);
else
    val = defaultVal;
end
end

% =========================================================================
% Extra truth-comparison plots for the fixed-template synthetic data
% =========================================================================
function plot_true_CFB_vs_learned(model, trueData, cfg, outDir)
if ~isfield(trueData,'Ctrue')
    return;
end

Clearn = model.Clist{1};
Ctrue = trueData.Ctrue;
T = min(size(Clearn,1), size(Ctrue,1));
R = min(size(Clearn,2), size(Ctrue,2));
x = get_time_axis(T,cfg);

fig = figure('Visible','off','Color','w','Position',[80 80 1100 450]);
tiledlayout(R,1,'TileSpacing','compact','Padding','compact');
for r = 1:R
    nexttile;
    plot(x, Ctrue(1:T,r), 'LineWidth', 2.5); hold on;
    plot(x, Clearn(1:T,r), '--', 'LineWidth', 2.2);
    grid on; box on;
    ylabel(sprintf('c_%d',r));
    legend({'true','learned'}, 'Location','best');
end
xlabel('snapshot');
sgtitle('True vs proposed learned coefficients C', 'FontWeight','bold');
save_figure(fig, fullfile(outDir,'true_vs_learned_C.png'), cfg);

if isfield(trueData,'Btrue')
    Blearn = model.Blist{1};
    Btrue = trueData.Btrue;
    TB = min(size(Blearn,1), size(Btrue,1));
    RB = min(size(Blearn,2), size(Btrue,2));
    xb = get_time_axis(TB,cfg);
    fig = figure('Visible','off','Color','w','Position',[80 80 1100 450]);
    tiledlayout(RB,1,'TileSpacing','compact','Padding','compact');
    for r = 1:RB
        nexttile;
        plot(xb, Btrue(1:TB,r), 'LineWidth', 2.5); hold on;
        plot(xb, Blearn(1:TB,r), '--', 'LineWidth', 2.2);
        grid on; box on;
        ylabel(sprintf('B_%d',r));
        legend({'true','learned'}, 'Location','best');
    end
    xlabel('transition');
    sgtitle('True vs proposed learned forcing B', 'FontWeight','bold');
    save_figure(fig, fullfile(outDir,'true_vs_learned_B.png'), cfg);
end

if isfield(trueData,'Ftrue')
    fig = figure('Visible','off','Color','w','Position',[80 80 850 360]);
    tiledlayout(1,2,'TileSpacing','compact','Padding','compact');
    nexttile; imagesc(trueData.Ftrue); axis image; colorbar; title('true F'); xlabel('to'); ylabel('from');
    nexttile; imagesc(model.F); axis image; colorbar; title('learned F'); xlabel('to'); ylabel('from');
    sgtitle('True vs proposed learned F', 'FontWeight','bold');
    save_figure(fig, fullfile(outDir,'true_vs_learned_F.png'), cfg);
end
end

function plot_all_methods_against_truth(Yfit, trueData, proposed, pureBTD, bca, N, idx_i, idx_j, cfg, outDir)
rows = {};
if ~isempty(proposed)
    Yhat = max(proposed.model.A * proposed.model.Clist{1}.',0);
    met = compute_edge_reconstruction_metrics(Yfit,Yhat);
    rows(end+1,:) = {'Proposed', NaN, met.relEdgeError, met.fit, met.meanTimeRel, met.maxTimeRel}; %#ok<AGROW>
end
if ~isempty(pureBTD)
    met = compute_edge_reconstruction_metrics(Yfit,pureBTD.best.Yhat);
    rows(end+1,:) = {'Pure LL1-BTD', pureBTD.best.L, met.relEdgeError, met.fit, met.meanTimeRel, met.maxTimeRel}; %#ok<AGROW>
end
if ~isempty(bca)
    met = compute_edge_reconstruction_metrics(Yfit,bca.best.Yhat);
    rows(end+1,:) = {'Zhu/BCA symmetric BTD', bca.best.L, met.relEdgeError, met.fit, met.meanTimeRel, met.maxTimeRel}; %#ok<AGROW>
end

if ~isempty(rows)
    Ttab = cell2table(rows, 'VariableNames', {'method','L','relEdgeError','fit','meanTimeRel','maxTimeRel'});
    writetable(Ttab, fullfile(outDir,'method_metrics_against_fit_target.csv'));
end

% If clean truth exists, create an additional visual grid.
if ~isfield(trueData,'Atrue')
    return;
end
Rtrue = size(trueData.Atrue,3);
cm = get_graph_colormap(cfg,256);
ord = get_sector_order_for_plot(N,cfg);

fig = figure('Visible','off','Color','w','Position',[80 80 max(900,280*Rtrue) 320]);
tiledlayout(1,Rtrue,'TileSpacing','compact','Padding','compact');
for r = 1:Rtrue
    M = trueData.Atrue(:,:,r);
    M = M(ord,ord);
    nexttile;
    imagesc(M); axis image off; colormap(gca,cm);
    pos=M(M>0);
    if isempty(pos), vmax=1; else, vmax=max(prctile(pos,99.7),max(pos)*0.2); end
    caxis([0 vmax]); colorbar;
    title(sprintf('true A_%d',r));
end
sgtitle('Ground-truth fixed templates used to generate the data', 'FontWeight','bold');
save_figure(fig, fullfile(outDir,'ground_truth_templates.png'), cfg);
end



% =========================================================================
% Rollout-consistency diagnostic plots and tables
% =========================================================================
function save_and_plot_rollout_reconstructions_for_run(Yfit, trueData, model, N, idx_i, idx_j, cfg, outDir)
T = size(Yfit,2);
[Ytruth, truthLabel] = choose_truth_adjacency_for_rollout_plots(Yfit, trueData);
Clearn = model.Clist{1};
B = model.Blist{1};
Croll = rollout_C_learnedB(Clearn(1,:), model.F, B, T);
YreconC = max(model.A * Clearn.', 0);
YreconRoll = max(model.A * Croll.', 0);

metFitC = compute_edge_reconstruction_metrics(Yfit, YreconC);
metFitRoll = compute_edge_reconstruction_metrics(Yfit, YreconRoll);
metTruthC = compute_edge_reconstruction_metrics(Ytruth, YreconC);
metTruthRoll = compute_edge_reconstruction_metrics(Ytruth, YreconRoll);

save(fullfile(outDir,'rollout_reconstruction_diagnostics.mat'), ...
    'Yfit','Ytruth','truthLabel','YreconC','YreconRoll','Clearn','Croll', ...
    'metFitC','metFitRoll','metTruthC','metTruthRoll','cfg','-v7.3');

Ttab = table( ...
    string(cfg.runName), string(mat2str(cfg.dynHorizons)), string(mat2str(cfg.dynWeights)), ...
    cfg.fullRolloutWeight, metFitC.relEdgeError, metFitRoll.relEdgeError, ...
    metTruthC.relEdgeError, metTruthRoll.relEdgeError, ...
    metFitC.meanTimeRel, metFitRoll.meanTimeRel, metTruthC.meanTimeRel, metTruthRoll.meanTimeRel, ...
    'VariableNames', {'runName','dynHorizons','dynWeights','fullRolloutWeight', ...
    'relErr_fit_learnedC','relErr_fit_rolloutFB','relErr_truth_learnedC','relErr_truth_rolloutFB', ...
    'meanTimeRel_fit_learnedC','meanTimeRel_fit_rolloutFB','meanTimeRel_truth_learnedC','meanTimeRel_truth_rolloutFB'});
writetable(Ttab, fullfile(outDir,'rollout_reconstruction_metrics.csv'));

plot_run_reconstruction_and_rollout_slices(Yfit, Ytruth, truthLabel, YreconC, YreconRoll, ...
    N, idx_i, idx_j, cfg, outDir);
plot_run_rollout_error_curves(Yfit, Ytruth, YreconC, YreconRoll, cfg, outDir);
plot_run_rollout_coefficient_comparison(Clearn, Croll, cfg, outDir);
end

function [Ytruth, truthLabel] = choose_truth_adjacency_for_rollout_plots(Yfit, trueData)
if isstruct(trueData) && isfield(trueData,'Yclean') && ~isempty(trueData.Yclean)
    Ytruth = double(trueData.Yclean);
    truthLabel = 'True clean adjacency';
else
    Ytruth = Yfit;
    truthLabel = 'Fit target adjacency';
end
Ytruth(~isfinite(Ytruth)) = 0;
Ytruth = max(Ytruth,0);
end

function plot_run_reconstruction_and_rollout_slices(Yfit, Ytruth, truthLabel, YreconC, YreconRoll, N, idx_i, idx_j, cfg, outDir)
T = size(Yfit,2);
sel = unique(round(linspace(1,T,min(6,T))));
K = numel(sel);
ord = get_sector_order_for_plot(N,cfg);
cm = get_graph_colormap(cfg,256);

methods = {truthLabel, 'Fit target', 'Reconstruction A*C^T', 'Rollout reconstruction A*C_{roll}^T'};
Yhats = {Ytruth, Yfit, YreconC, YreconRoll};

% If truth and fit target are identical, remove the duplicate fit-target row.
if norm(Ytruth(:)-Yfit(:)) <= 1e-12*max(1,norm(Yfit(:)))
    methods = {truthLabel, 'Reconstruction A*C^T', 'Rollout reconstruction A*C_{roll}^T'};
    Yhats = {Ytruth, YreconC, YreconRoll};
end

vals = [];
for m = 1:numel(Yhats)
    vals = [vals; Yhats{m}(:,sel)]; %#ok<AGROW>
end
pos = vals(vals>0);
if isempty(pos)
    vmax = 1;
else
    vmax = prctile(pos, cfg.adjPercentileForCaxis);
    vmax = max(vmax, max(pos)*0.10);
end

fig = figure('Visible','off','Color','w','Position',[20 20 260*K 220*numel(methods)]);
tiledlayout(numel(methods),K,'TileSpacing','compact','Padding','compact');
for m = 1:numel(methods)
    for kk = 1:K
        t = sel(kk);
        M = vec_to_symmat(Yhats{m}(:,t), N, idx_i, idx_j);
        M = M(ord,ord);
        nexttile;
        imagesc(M); axis image off;
        colormap(gca,cm); caxis([0 vmax]);
        draw_sector_guides(gca,cfg,N);
        if m == 1
            title(sprintf('t=%d',t),'FontSize',10);
        end
        if kk == 1
            text(-0.16*N, N/2, methods{m}, 'Rotation',90, 'HorizontalAlignment','center', ...
                'VerticalAlignment','middle', 'Interpreter','none', 'FontWeight','bold');
        end
    end
end
cb = colorbar; cb.Layout.Tile = 'east'; cb.Label.String = 'edge weight';
sgtitle(sprintf('K=%s | learned-C reconstruction vs F,B rollout reconstruction', mat2str(cfg.dynHorizons)), 'FontWeight','bold');
save_figure(fig, fullfile(outDir,'true_fit_reconstruction_and_rollout_adjacency_slices.png'), cfg);
end

function plot_run_rollout_error_curves(Yfit, Ytruth, YreconC, YreconRoll, cfg, outDir)
T = size(Yfit,2);
x = get_time_axis(T,cfg);
metFitC = compute_edge_reconstruction_metrics(Yfit,YreconC);
metFitRoll = compute_edge_reconstruction_metrics(Yfit,YreconRoll);
metTruthC = compute_edge_reconstruction_metrics(Ytruth,YreconC);
metTruthRoll = compute_edge_reconstruction_metrics(Ytruth,YreconRoll);

fig = figure('Visible','off','Color','w','Position',[80 80 1100 420]);
plot(x, metFitC.errOverTime, 'LineWidth', 2.2); hold on;
plot(x, metFitRoll.errOverTime, '--', 'LineWidth', 2.2);
plot(x, metTruthC.errOverTime, ':', 'LineWidth', 2.2);
plot(x, metTruthRoll.errOverTime, '-.', 'LineWidth', 2.2);
grid on; box on;
xlabel('snapshot'); ylabel('relative reconstruction error');
title(sprintf('K=%s | learned-C and rollout reconstruction errors', mat2str(cfg.dynHorizons)), 'FontWeight','bold');
legend({'fit target: A*C^T','fit target: rollout','true clean: A*C^T','true clean: rollout'}, 'Location','best');
format_time_axis(gca,T,cfg);
set(gca,'FontSize',12,'LineWidth',1);
save_figure(fig, fullfile(outDir,'learnedC_vs_rollout_reconstruction_error_curves.png'), cfg);
end

function plot_run_rollout_coefficient_comparison(Clearn, Croll, cfg, outDir)
T = min(size(Clearn,1), size(Croll,1));
R = min(size(Clearn,2), size(Croll,2));
x = get_time_axis(T,cfg);
fig = figure('Visible','off','Color','w','Position',[80 80 1100 max(360,230*R)]);
tiledlayout(R,1,'TileSpacing','compact','Padding','compact');
for r = 1:R
    nexttile;
    plot(x, Clearn(1:T,r), 'LineWidth', 2.4); hold on;
    plot(x, Croll(1:T,r), '--', 'LineWidth', 2.2);
    grid on; box on;
    ylabel(sprintf('c_%d',r));
    legend({'learned C','F,B rollout C'}, 'Location','best');
end
xlabel('snapshot');
sgtitle(sprintf('K=%s | learned coefficients vs F,B rollout coefficients', mat2str(cfg.dynHorizons)), 'FontWeight','bold');
save_figure(fig, fullfile(outDir,'learnedC_vs_FB_rolloutC.png'), cfg);
end

function plot_joint_rollout_consistency_summary(Yfit, trueData, proposed, N, idx_i, idx_j, cfg, outDir)
if isempty(proposed) || ~isfield(proposed,'allModels') || isempty(proposed.allModels)
    return;
end
[Ytruth, truthLabel] = choose_truth_adjacency_for_rollout_plots(Yfit, trueData);
models = proposed.allModels;
runList = proposed.runList;
numRuns = numel(models);
T = size(Yfit,2);

Yrolls = cell(numRuns,1);
YreconCs = cell(numRuns,1);
Crolls = cell(numRuns,1);
rows = cell(numRuns,16);

for i = 1:numRuns
    model = models{i};
    Clearn = model.Clist{1};
    Croll = rollout_C_learnedB(Clearn(1,:), model.F, model.Blist{1}, T);
    YreconC = max(model.A*Clearn.',0);
    Yroll = max(model.A*Croll.',0);
    YreconCs{i} = YreconC;
    Yrolls{i} = Yroll;
    Crolls{i} = Croll;

    metFitC = compute_edge_reconstruction_metrics(Yfit,YreconC);
    metFitRoll = compute_edge_reconstruction_metrics(Yfit,Yroll);
    metTruthC = compute_edge_reconstruction_metrics(Ytruth,YreconC);
    metTruthRoll = compute_edge_reconstruction_metrics(Ytruth,Yroll);

    rows(i,:) = {i, string(runList(i).runName), string(mat2str(runList(i).dynHorizons)), ...
        string(mat2str(runList(i).dynWeights)), runList(i).fullRolloutWeight, ...
        metFitC.relEdgeError, metFitRoll.relEdgeError, metTruthC.relEdgeError, metTruthRoll.relEdgeError, ...
        metFitC.meanTimeRel, metFitRoll.meanTimeRel, metTruthC.meanTimeRel, metTruthRoll.meanTimeRel, ...
        model.finalMetrics.meanMultiHorizonRel, model.finalMetrics.meanForcingFrac, model.finalMetrics.rhoF};
end

Ttab = cell2table(rows, 'VariableNames', {'scenarioIndex','runName','dynHorizons','dynWeights','fullRolloutWeight', ...
    'relErr_fit_learnedC','relErr_fit_rolloutFB','relErr_truth_learnedC','relErr_truth_rolloutFB', ...
    'meanTimeRel_fit_learnedC','meanTimeRel_fit_rolloutFB','meanTimeRel_truth_learnedC','meanTimeRel_truth_rolloutFB', ...
    'meanMultiHorizonRel','meanForcingFrac','rhoF'});
writetable(Ttab, fullfile(outDir,'joint_rollout_reconstruction_error_summary.csv'));

plot_joint_rollout_adjacency_grid(Yfit, Ytruth, truthLabel, Yrolls, runList, N, idx_i, idx_j, cfg, outDir);
plot_joint_rollout_error_curves(Yfit, Ytruth, Yrolls, runList, cfg, outDir);
plot_joint_rollout_mass_progression(Yfit, Ytruth, truthLabel, Yrolls, runList, cfg, outDir);
end

function plot_joint_rollout_adjacency_grid(Yfit, Ytruth, truthLabel, Yrolls, runList, N, idx_i, idx_j, cfg, outDir)
T = size(Yfit,2);
sel = unique(round(linspace(1,T,min(6,T))));
K = numel(sel);
ord = get_sector_order_for_plot(N,cfg);
cm = get_graph_colormap(cfg,256);

methods = [{truthLabel}; cell(numel(Yrolls),1)];
Yhats = [{Ytruth}; Yrolls(:)];
for i = 1:numel(Yrolls)
    methods{i+1} = sprintf('rollout K=%s', mat2str(runList(i).dynHorizons));
end

vals = [];
for m = 1:numel(Yhats)
    vals = [vals; Yhats{m}(:,sel)]; %#ok<AGROW>
end
pos = vals(vals>0);
if isempty(pos)
    vmax = 1;
else
    vmax = prctile(pos, cfg.adjPercentileForCaxis);
    vmax = max(vmax, max(pos)*0.10);
end

fig = figure('Visible','off','Color','w','Position',[20 20 260*K 220*numel(methods)]);
tiledlayout(numel(methods),K,'TileSpacing','compact','Padding','compact');
for m = 1:numel(methods)
    for kk = 1:K
        t = sel(kk);
        M = vec_to_symmat(Yhats{m}(:,t), N, idx_i, idx_j);
        M = M(ord,ord);
        nexttile;
        imagesc(M); axis image off;
        colormap(gca,cm); caxis([0 vmax]);
        draw_sector_guides(gca,cfg,N);
        if m == 1
            title(sprintf('t=%d',t),'FontSize',10);
        end
        if kk == 1
            text(-0.16*N, N/2, methods{m}, 'Rotation',90, 'HorizontalAlignment','center', ...
                'VerticalAlignment','middle', 'Interpreter','none', 'FontWeight','bold');
        end
    end
end
cb = colorbar; cb.Layout.Tile = 'east'; cb.Label.String = 'edge weight';
sgtitle('True temporal adjacency vs F,B-rollout reconstructions for different K-consistency settings', 'FontWeight','bold');
save_figure(fig, fullfile(outDir,'joint_true_vs_rollout_reconstruction_slices_all_K.png'), cfg);

% Also save fit target reference when it differs from the clean truth.
if norm(Ytruth(:)-Yfit(:)) > 1e-12*max(1,norm(Yfit(:)))
    fig2 = figure('Visible','off','Color','w','Position',[40 40 260*K 420]);
    tiledlayout(2,K,'TileSpacing','compact','Padding','compact');
    for kk = 1:K
        t = sel(kk);
        M = vec_to_symmat(Ytruth(:,t), N, idx_i, idx_j); M = M(ord,ord);
        nexttile; imagesc(M); axis image off; colormap(gca,cm); caxis([0 vmax]); draw_sector_guides(gca,cfg,N);
        title(sprintf('true t=%d',t),'FontSize',10);
    end
    for kk = 1:K
        t = sel(kk);
        M = vec_to_symmat(Yfit(:,t), N, idx_i, idx_j); M = M(ord,ord);
        nexttile; imagesc(M); axis image off; colormap(gca,cm); caxis([0 vmax]); draw_sector_guides(gca,cfg,N);
        title(sprintf('fit target t=%d',t),'FontSize',10);
    end
    cb = colorbar; cb.Layout.Tile = 'east'; cb.Label.String = 'edge weight';
    sgtitle('Clean truth vs fitted target reference', 'FontWeight','bold');
    save_figure(fig2, fullfile(outDir,'joint_clean_truth_vs_fit_target_reference.png'), cfg);
end
end

function plot_joint_rollout_error_curves(Yfit, Ytruth, Yrolls, runList, cfg, outDir)
T = size(Yfit,2);
x = get_time_axis(T,cfg);
fig = figure('Visible','off','Color','w','Position',[80 80 1150 430]);
hold on; leg = {};
for i = 1:numel(Yrolls)
    met = compute_edge_reconstruction_metrics(Yfit,Yrolls{i});
    plot(x, met.errOverTime, 'LineWidth', 2.2);
    leg{end+1} = sprintf('K=%s mean %.4g', mat2str(runList(i).dynHorizons), met.meanTimeRel); %#ok<AGROW>
end
grid on; box on;
xlabel('snapshot'); ylabel('relative error');
title('F,B rollout reconstruction error over time for different K-consistency settings', 'FontWeight','bold');
legend(leg,'Location','best');
format_time_axis(gca,T,cfg);
set(gca,'FontSize',12,'LineWidth',1);
save_figure(fig, fullfile(outDir,'joint_rollout_error_over_time_vs_fit_target.png'), cfg);

fig2 = figure('Visible','off','Color','w','Position',[80 80 1150 430]);
hold on; leg = {};
for i = 1:numel(Yrolls)
    met = compute_edge_reconstruction_metrics(Ytruth,Yrolls{i});
    plot(x, met.errOverTime, 'LineWidth', 2.2);
    leg{end+1} = sprintf('K=%s mean %.4g', mat2str(runList(i).dynHorizons), met.meanTimeRel); %#ok<AGROW>
end
grid on; box on;
xlabel('snapshot'); ylabel('relative error vs true clean');
title('F,B rollout reconstruction error over time relative to clean truth', 'FontWeight','bold');
legend(leg,'Location','best');
format_time_axis(gca,T,cfg);
set(gca,'FontSize',12,'LineWidth',1);
save_figure(fig2, fullfile(outDir,'joint_rollout_error_over_time_vs_clean_truth.png'), cfg);
end

function plot_joint_rollout_mass_progression(Yfit, Ytruth, truthLabel, Yrolls, runList, cfg, outDir)
T = size(Yfit,2);
x = get_time_axis(T,cfg);
fig = figure('Visible','off','Color','w','Position',[80 80 1150 430]);
plot(x, sum(Ytruth,1), 'k-', 'LineWidth', 3); hold on;
if norm(Ytruth(:)-Yfit(:)) > 1e-12*max(1,norm(Yfit(:)))
    plot(x, sum(Yfit,1), 'k--', 'LineWidth', 2.2);
end
leg = {truthLabel};
if norm(Ytruth(:)-Yfit(:)) > 1e-12*max(1,norm(Yfit(:)))
    leg{end+1} = 'fit target'; %#ok<AGROW>
end
for i = 1:numel(Yrolls)
    plot(x, sum(Yrolls{i},1), 'LineWidth', 2.0);
    leg{end+1} = sprintf('rollout K=%s', mat2str(runList(i).dynHorizons)); %#ok<AGROW>
end
grid on; box on;
xlabel('snapshot'); ylabel('total edge mass');
title('Temporal adjacency mass progression: truth vs rollout reconstructions', 'FontWeight','bold');
legend(leg,'Location','best');
format_time_axis(gca,T,cfg);
set(gca,'FontSize',12,'LineWidth',1);
save_figure(fig, fullfile(outDir,'joint_total_mass_progression_truth_vs_rollouts.png'), cfg);
end


function check_tensorlab_for_requested_baselines(cfg)
if cfg.runPureOriginalBTD
    if ~(exist('ll1','file') == 2 || exist('ll1_nls','file') == 2)
        error(['Tensorlab LL1 functions were not found on the MATLAB path.\n', ...
               'Install Tensorlab and/or set cfg.tensorlabPath at the top of this script.\n', ...
               'Need ll1 and/or ll1_nls for pure original LL1-BTD.']);
    end
end
if cfg.runBCASymmetricBTD
    if exist('sdf_nls','file') ~= 2
        error(['Tensorlab sdf_nls was not found on the MATLAB path.\n', ...
               'Install Tensorlab and/or set cfg.tensorlabPath at the top of this script.\n', ...
               'Need sdf_nls for the Zhu/BCA symmetric nonnegative BTD baseline.']);
    end
    if exist('struct_LL1','file') ~= 2
        error(['Tensorlab struct_LL1 was not found on the MATLAB path.\n', ...
               'Need struct_LL1 for the BCA/SDF CPD representation with repeated temporal factors.']);
    end
    if exist('struct_nonneg','file') ~= 2
        error('Tensorlab struct_nonneg was not found on the MATLAB path.');
    end
end
end

function Tfit = tensorlab_fit_data_ignore_diag(X, cfg)
Tfit = X;
if isfield(cfg,'baselineIgnoreDiagonalInFit') && cfg.baselineIgnoreDiagonalInFit
    N = size(X,1);
    for t = 1:size(X,3)
        Xt = Tfit(:,:,t);
        Xt(1:N+1:end) = NaN;
        Tfit(:,:,t) = Xt;
    end
end
if exist('fmt','file') == 2
    Tfit = fmt(Tfit);
end
end

% =========================================================================
% Baseline 1: pure/original LL1-BTD
% =========================================================================
function sweep = run_original_ll1_btd_sweep(Xobs, Yobs, N, idx_i, idx_j, R, LList, cfg, outDir)
sweep = struct();
sweep.method = 'pure_original_LL1_BTD';
sweep.R = R;
sweep.LList = LList(:).';
sweep.results = cell(numel(LList),1);

for li = 1:numel(LList)
    Lval = LList(li);
    runDir = fullfile(outDir, sprintf('R%d_L%d', R, Lval));
    if ~exist(runDir,'dir'); mkdir(runDir); end

    fprintf('Pure LL1-BTD: R=%d, L=%d, restarts=%d\n', R, Lval, cfg.baselineRestarts);
    result = run_original_ll1_btd_single(Xobs, Yobs, N, idx_i, idx_j, R, Lval, cfg, runDir);
    sweep.results{li} = result;
end

rel = cellfun(@(z) z.metrics.relEdgeError, sweep.results);
[~,bestIdx] = min(rel);
sweep.bestIdx = bestIdx;
sweep.best = sweep.results{bestIdx};
save(fullfile(outDir,'pure_original_LL1_BTD_sweep.mat'), 'sweep','-v7.3');
write_baseline_sweep_csv(fullfile(outDir,'pure_original_LL1_BTD_sweep_summary.csv'), sweep);
end

function result = run_original_ll1_btd_single(Xobs, Yobs, N, idx_i, idx_j, R, Lval, cfg, outDir)
L = Lval * ones(1,R);
Tfit = tensorlab_fit_data_ignore_diag(Xobs, cfg);
best = [];
bestRel = inf;

for seed = 1:cfg.baselineRestarts
    rng(100000 + 1000*R + 100*Lval + seed);

    seedDir = fullfile(outDir, sprintf('restart_%02d', seed));
    if ~exist(seedDir,'dir'); mkdir(seedDir); end

    try
        opts = struct();
        opts.Display = cfg.tensorlabDisplay;
        opts.MaxIter = cfg.tensorlabMaxIter;
        opts.TolFun = cfg.tensorlabTolFun;
        opts.TolX = cfg.tensorlabTolX;
        opts.CGMaxIter = cfg.tensorlabCGMaxIter;
        opts.OutputFormat = 'btd';

        if exist('ll1_nls','file') == 2 && exist('ll1_rnd','file') == 2
            U0 = ll1_rnd(size(Xobs), L, 'OutputFormat', 'btd');
            [Uhat, output] = ll1_nls(Tfit, U0, opts);
        elseif exist('ll1','file') == 2
            [Uhat, output] = ll1(Tfit, L, 'Initialization', @ll1_rnd, ...
                'Display', cfg.tensorlabDisplay, 'MaxIter', cfg.tensorlabMaxIter, ...
                'TolFun', cfg.tensorlabTolFun, 'TolX', cfg.tensorlabTolX, ...
                'OutputFormat', 'btd');
        else
            error('No Tensorlab LL1 solver found.');
        end

        parsed = parse_original_ll1_btd_solution(Uhat, R, Lval, size(Xobs,3));
        Xhat = reconstruct_from_templates_and_coefficients(parsed.templates, parsed.C);
        Yhat = tensor_to_edge_matrix(Xhat, idx_i, idx_j);
        metrics = compute_edge_reconstruction_metrics(Yobs, Yhat);

        seedResult = parsed;
        seedResult.Xhat = Xhat;
        seedResult.Yhat = Yhat;
        seedResult.metrics = metrics;
        seedResult.output = output;
        seedResult.seed = seed;
        seedResult.R = R;
        seedResult.L = Lval;
        seedResult.method = 'pure_original_LL1_BTD';

        save(fullfile(seedDir,'result.mat'), 'seedResult','-v7.3');

        fprintf('  restart %02d: relEdgeErr=%.6e fit=%.6f\n', seed, metrics.relEdgeError, metrics.fit);

        if metrics.relEdgeError < bestRel
            bestRel = metrics.relEdgeError;
            best = seedResult;
        end
    catch ME
        warning('Pure LL1-BTD failed for R=%d L=%d seed=%d: %s', R, Lval, seed, ME.message);
        fid = fopen(fullfile(seedDir,'ERROR.txt'),'w');
        fprintf(fid, '%s\n', getReport(ME,'extended','hyperlinks','off'));
        fclose(fid);
    end
end

if isempty(best)
    error('All pure LL1-BTD restarts failed for R=%d L=%d.', R, Lval);
end

result = best;
save(fullfile(outDir,'best_result.mat'), 'result','-v7.3');

plot_tensor_baseline_outputs(result, Yobs, N, idx_i, idx_j, cfg, outDir);
end

function parsed = parse_original_ll1_btd_solution(Uhat, R, Lval, T)
% Tensorlab BTD format: Uhat{r} = {A_r, B_r, c_r, S_r}.
templates = zeros(size(Uhat{1}{1},1), size(Uhat{1}{2},1), R);
C = zeros(T,R);
Ucells = cell(R,1);
Vcells = cell(R,1);
Score = cell(R,1);

for r = 1:R
    Ar = double(Uhat{r}{1});
    Br = double(Uhat{r}{2});
    cr = double(Uhat{r}{3});
    if size(cr,2) > 1
        cr = cr(:,1);
    end
    if numel(cr) ~= T
        cr = cr(:);
        if numel(cr) ~= T
            error('Unexpected temporal factor length in LL1 component %d.', r);
        end
    end

    if numel(Uhat{r}) >= 4
        S = double(Uhat{r}{4});
        if ndims(S) == 3
            S = S(:,:,1);
        end
        if isempty(S)
            S = eye(size(Ar,2));
        end
    else
        S = eye(size(Ar,2), size(Br,2));
    end

    Tr = Ar*S*Br.';
    Tr = (Tr + Tr.')/2;    % visualization/evaluation template; fitted model may be nonsymmetric
    Tr(1:size(Tr,1)+1:end) = 0;

    templates(:,:,r) = Tr;
    C(:,r) = cr(:);
    Ucells{r} = Ar;
    Vcells{r} = Br;
    Score{r} = S;
end

% Sign/scale convention for plotting. If a component is globally negative,
% flip both template and coefficient.
for r = 1:R
    tmpMean = mean(templates(:,:,r),'all','omitnan');
    if tmpMean < 0
        templates(:,:,r) = -templates(:,:,r);
        C(:,r) = -C(:,r);
    end
end

parsed = struct();
parsed.Uhat = Uhat;
parsed.Ucells = Ucells;
parsed.Vcells = Vcells;
parsed.Score = Score;
parsed.templates = templates;
parsed.C = C;
end

% =========================================================================
% Baseline 2: Zhu/BCA symmetric nonnegative BTD via Tensorlab SDF
% =========================================================================
function sweep = run_bca_symmetric_btd_sweep(Xobs, Yobs, N, idx_i, idx_j, R, LList, cfg, outDir)
sweep = struct();
sweep.method = 'Zhu_BCA_symmetric_nonnegative_BTD';
sweep.R = R;
sweep.LList = LList(:).';
sweep.results = cell(numel(LList),1);

for li = 1:numel(LList)
    Lval = LList(li);
    runDir = fullfile(outDir, sprintf('R%d_L%d', R, Lval));
    if ~exist(runDir,'dir'); mkdir(runDir); end

    fprintf('Zhu/BCA symmetric BTD: R=%d, L=%d, restarts=%d\n', R, Lval, cfg.baselineRestarts);
    result = run_bca_symmetric_btd_single(Xobs, Yobs, N, idx_i, idx_j, R, Lval, cfg, runDir);
    sweep.results{li} = result;
end

rel = cellfun(@(z) z.metrics.relEdgeError, sweep.results);
[~,bestIdx] = min(rel);
sweep.bestIdx = bestIdx;
sweep.best = sweep.results{bestIdx};
save(fullfile(outDir,'Zhu_BCA_symmetric_BTD_sweep.mat'), 'sweep','-v7.3');
write_baseline_sweep_csv(fullfile(outDir,'Zhu_BCA_symmetric_BTD_sweep_summary.csv'), sweep);
end

function result = run_bca_symmetric_btd_single(Xobs, Yobs, N, idx_i, idx_j, R, Lval, cfg, outDir)
T = size(Xobs,3);
L = Lval * ones(1,R);
sumL = sum(L);
Tfit = tensorlab_fit_data_ignore_diag(Xobs, cfg);

best = [];
bestRel = inf;

for seed = 1:cfg.baselineRestarts
    rng(200000 + 1000*R + 100*Lval + seed);

    seedDir = fullfile(outDir, sprintf('restart_%02d', seed));
    if ~exist(seedDir,'dir'); mkdir(seedDir); end

    try
        LL1 = @(z,task)struct_LL1(z,task,L);

        model = struct;
        model.variables.a = 0.1*randn(N, sumL);
        model.variables.c = 0.1*randn(T, R);

        % Shared node factor in modes 1 and 2 gives symmetry:
        % CPD factors are A, A, Cexpanded.
        model.factors.A = {'a', @struct_nonneg};
        model.factors.C = {'c', @struct_nonneg, LL1};

        model.factorizations.bca.data = Tfit;
        model.factorizations.bca.cpd  = {'A','A','C'};

        opts = struct();
        opts.Display = cfg.tensorlabDisplay;
        opts.MaxIter = cfg.tensorlabMaxIter;
        opts.TolFun = cfg.tensorlabTolFun;
        opts.TolX = cfg.tensorlabTolX;
        opts.CGMaxIter = cfg.tensorlabCGMaxIter;

        [sol, output] = sdf_nls(model, opts);

        Acat = double(sol.factors.A);
        Cexpanded = double(sol.factors.C);
        parsed = parse_bca_symmetric_solution(Acat, Cexpanded, R, Lval, T);

        Xhat = reconstruct_from_templates_and_coefficients(parsed.templates, parsed.C);
        Yhat = tensor_to_edge_matrix(Xhat, idx_i, idx_j);
        metrics = compute_edge_reconstruction_metrics(Yobs, Yhat);

        seedResult = parsed;
        seedResult.Xhat = Xhat;
        seedResult.Yhat = Yhat;
        seedResult.metrics = metrics;
        seedResult.output = output;
        seedResult.seed = seed;
        seedResult.R = R;
        seedResult.L = Lval;
        seedResult.method = 'Zhu_BCA_symmetric_nonnegative_BTD';
        seedResult.sol = sol;

        save(fullfile(seedDir,'result.mat'), 'seedResult','-v7.3');

        fprintf('  restart %02d: relEdgeErr=%.6e fit=%.6f\n', seed, metrics.relEdgeError, metrics.fit);

        if metrics.relEdgeError < bestRel
            bestRel = metrics.relEdgeError;
            best = seedResult;
        end
    catch ME
        warning('Zhu/BCA symmetric BTD failed for R=%d L=%d seed=%d: %s', R, Lval, seed, ME.message);
        fid = fopen(fullfile(seedDir,'ERROR.txt'),'w');
        fprintf(fid, '%s\n', getReport(ME,'extended','hyperlinks','off'));
        fclose(fid);
    end
end

if isempty(best)
    error('All Zhu/BCA symmetric BTD restarts failed for R=%d L=%d.', R, Lval);
end

result = best;
save(fullfile(outDir,'best_result.mat'), 'result','-v7.3');

plot_tensor_baseline_outputs(result, Yobs, N, idx_i, idx_j, cfg, outDir);
end

function parsed = parse_bca_symmetric_solution(Acat, Cexpanded, R, Lval, T)
N = size(Acat,1);
templates = zeros(N,N,R);
C = zeros(T,R);
Acells = cell(R,1);

for r = 1:R
    cols = (r-1)*Lval + (1:Lval);
    Ar = Acat(:,cols);
    cr = mean(Cexpanded(:,cols),2);

    Tr = Ar*Ar.';
    Tr = (Tr + Tr.')/2;
    Tr(1:N+1:end) = 0;

    templates(:,:,r) = Tr;
    C(:,r) = cr(:);
    Acells{r} = Ar;
end

parsed = struct();
parsed.Acells = Acells;
parsed.templates = templates;
parsed.C = C;
end

% =========================================================================
% Baseline output/evaluation helpers
% =========================================================================
function Xhat = reconstruct_from_templates_and_coefficients(templates, C)
N = size(templates,1);
R = size(templates,3);
T = size(C,1);
Xhat = zeros(N,N,T);
for t = 1:T
    Xt = zeros(N,N);
    for r = 1:R
        Xt = Xt + C(t,r) * templates(:,:,r);
    end
    Xt = real(Xt);
    Xt(~isfinite(Xt)) = 0;
    Xt = (Xt + Xt.')/2;
    Xt(1:N+1:end) = 0;
    Xhat(:,:,t) = Xt;
end
end

function metrics = compute_edge_reconstruction_metrics(Y, Yhat)
R = Yhat - Y;
metrics = struct();
metrics.relEdgeError = norm(R,'fro') / max(norm(Y,'fro'), eps);
metrics.fit = 1 - (norm(R,'fro')^2 / max(norm(Y,'fro')^2, eps));
T = size(Y,2);
et = zeros(T,1);
for t = 1:T
    et(t) = norm(R(:,t)) / max(norm(Y(:,t)), eps);
end
metrics.errOverTime = et;
metrics.meanTimeRel = mean(et);
metrics.maxTimeRel = max(et);
metrics.medianTimeRel = median(et);
end

function plot_tensor_baseline_outputs(result, Yobs, N, idx_i, idx_j, cfg, outDir)
plot_tensor_baseline_templates(result, N, cfg, outDir);
plot_tensor_baseline_coefficients(result, cfg, outDir);
plot_tensor_baseline_reconstruction_slices(result, Yobs, N, idx_i, idx_j, cfg, outDir);
plot_tensor_baseline_error_curve(result, cfg, outDir);
end

function plot_tensor_baseline_templates(result, N, cfg, outDir)
R = size(result.templates,3);
cm = get_graph_colormap(cfg, 256);
ord = get_sector_order_for_plot(N, cfg);

fig = figure('Visible','off','Color','w','Position',[80 80 max(1200,260*R) 540]);
tiledlayout(1,R,'TileSpacing','compact','Padding','compact');
for r = 1:R
    M = result.templates(:,:,r);
    M = M(ord,ord);
    pos = M(M>0);
    if isempty(pos)
        vmax = 1;
    else
        vmax = prctile(pos, cfg.templatePercentileForCaxis);
        vmax = max(vmax, max(pos)*0.2);
    end
    nexttile;
    imagesc(M); axis image;
    colormap(gca, cm); caxis([0 vmax]);
    draw_sector_guides(gca, cfg, N);
    colorbar;
    title(sprintf('component %d', r), 'FontWeight','bold');
    xlabel('node j'); ylabel('node i');
    set(gca,'FontSize',10,'LineWidth',1);
end
sgtitle(sprintf('%s | R=%d L=%d | learned templates', strrep(result.method,'_','\_'), result.R, result.L), 'FontWeight','bold');
save_figure(fig, fullfile(outDir,'baseline_templates_sector_sorted.png'), cfg);
end

function plot_tensor_baseline_coefficients(result, cfg, outDir)
C = result.C;
T = size(C,1);
x = get_time_axis(T,cfg);
fig = figure('Visible','off','Color','w','Position',[80 80 1100 430]);
plot(x, C, 'LineWidth', 1.8);
grid on; box on;
xlabel('snapshot');
ylabel('temporal coefficient');
title(sprintf('%s | R=%d L=%d | temporal factors', strrep(result.method,'_','\_'), result.R, result.L), 'FontWeight','bold');
legend(arrayfun(@(r)sprintf('c_%d',r),1:size(C,2),'UniformOutput',false), 'Location','bestoutside');
format_time_axis(gca,T,cfg);
set(gca,'FontSize',12,'LineWidth',1);
save_figure(fig, fullfile(outDir,'baseline_temporal_coefficients.png'), cfg);
end

function plot_tensor_baseline_reconstruction_slices(result, Yobs, N, idx_i, idx_j, cfg, outDir)
T = size(Yobs,2);
Yhat = result.Yhat;
sel = unique(round(linspace(1,T,min(6,T))));
K = numel(sel);
cm = get_graph_colormap(cfg, 256);
ord = get_sector_order_for_plot(N, cfg);
vals = [Yobs(:,sel); Yhat(:,sel)];
pos = vals(vals>0);
if isempty(pos), vmax = 1; else
    vmax = prctile(pos, cfg.adjPercentileForCaxis);
    vmax = max(vmax, max(pos)*0.1);
end

fig = figure('Visible','off','Color','w','Position',[40 40 265*K 620]);
tiledlayout(2,K,'TileSpacing','compact','Padding','compact');
for kk = 1:K
    t = sel(kk);
    M = vec_to_symmat(Yobs(:,t), N, idx_i, idx_j);
    M = M(ord,ord);
    nexttile; imagesc(M); axis image off;
    colormap(gca,cm); caxis([0 vmax]); draw_sector_guides(gca,cfg,N);
    title(sprintf('obs t=%d',t),'FontSize',10);
end
for kk = 1:K
    t = sel(kk);
    M = vec_to_symmat(Yhat(:,t), N, idx_i, idx_j);
    M = M(ord,ord);
    nexttile; imagesc(M); axis image off;
    colormap(gca,cm); caxis([0 vmax]); draw_sector_guides(gca,cfg,N);
    title(sprintf('recon t=%d',t),'FontSize',10);
end
cb = colorbar; cb.Layout.Tile = 'east'; cb.Label.String = 'edge weight';
sgtitle(sprintf('%s | R=%d L=%d | observed vs reconstructed', strrep(result.method,'_','\_'), result.R, result.L), 'FontWeight','bold');
save_figure(fig, fullfile(outDir,'baseline_true_vs_reconstructed_slices.png'), cfg);
end

function plot_tensor_baseline_error_curve(result, cfg, outDir)
e = result.metrics.errOverTime;
T = numel(e);
x = get_time_axis(T,cfg);
fig = figure('Visible','off','Color','w','Position',[80 80 1000 360]);
plot(x, e, 'LineWidth', 2.3);
grid on; box on;
xlabel('snapshot');
ylabel('relative edge reconstruction error');
title(sprintf('%s | R=%d L=%d | error over time | mean %.4g', ...
    strrep(result.method,'_','\_'), result.R, result.L, result.metrics.meanTimeRel), 'FontWeight','bold');
format_time_axis(gca,T,cfg);
set(gca,'FontSize',12,'LineWidth',1);
save_figure(fig, fullfile(outDir,'baseline_reconstruction_error_over_time.png'), cfg);
end

function write_baseline_sweep_csv(path, sweep)
rows = {};
for i = 1:numel(sweep.results)
    r = sweep.results{i};
    rows(end+1,:) = {sweep.method, r.R, r.L, r.seed, r.metrics.relEdgeError, r.metrics.fit, ...
        r.metrics.meanTimeRel, r.metrics.maxTimeRel}; %#ok<AGROW>
end
T = cell2table(rows, 'VariableNames', {'method','R','L','seed','relEdgeError','fit','meanTimeRel','maxTimeRel'});
writetable(T,path);
end

function rows = append_baseline_rows(rows, Rtrue, methodName, sweep)
for i = 1:numel(sweep.results)
    r = sweep.results{i};
    rows(end+1,:) = {Rtrue, methodName, r.R, r.L, r.seed, sprintf('L%d',r.L), ...
        r.metrics.relEdgeError, r.metrics.fit, NaN, NaN, NaN, NaN, ...
        fileparts_placeholder()}; %#ok<AGROW>
end
end

function s = fileparts_placeholder()
s = "";
end

function write_master_comparison_summary(path, rows)
if isempty(rows)
    warning('No rows to write to summary.');
    return;
end
T = cell2table(rows, 'VariableNames', {'syntheticR','method','R','L','restart','runName', ...
    'relReconError','fit','multiHorizonRel','dynBRel','forcingFrac','rhoF','resultDir'});
writetable(T, path);
end

% =========================================================================
% Comparative figures
% =========================================================================
function save_comparative_reconstructions(Yobs, proposed, pureBTD, bca, N, idx_i, idx_j, cfg, outDir)
recon = struct();
recon.Yobs = Yobs;
recon.N = N;
recon.idx_i = idx_i;
recon.idx_j = idx_j;

if ~isempty(proposed)
    recon.proposed.Yhat = proposed.model.A * proposed.model.Clist{1}.';
    recon.proposed.metrics = compute_edge_reconstruction_metrics(Yobs, recon.proposed.Yhat);
    recon.proposed.A = proposed.model.A;
    recon.proposed.C = proposed.model.Clist{1};
end
if ~isempty(pureBTD)
    recon.pureBTD.Yhat = pureBTD.best.Yhat;
    recon.pureBTD.metrics = pureBTD.best.metrics;
    recon.pureBTD.templates = pureBTD.best.templates;
    recon.pureBTD.C = pureBTD.best.C;
    recon.pureBTD.L = pureBTD.best.L;
end
if ~isempty(bca)
    recon.bca.Yhat = bca.best.Yhat;
    recon.bca.metrics = bca.best.metrics;
    recon.bca.templates = bca.best.templates;
    recon.bca.C = bca.best.C;
    recon.bca.L = bca.best.L;
end

save(fullfile(outDir,'comparative_reconstructions.mat'), 'recon','cfg','-v7.3');
end

function plot_comparative_reconstruction_slices(Yobs, proposed, pureBTD, bca, N, idx_i, idx_j, cfg, outDir)
T = size(Yobs,2);
sel = unique(round(linspace(1,T,min(6,T))));
K = numel(sel);
ord = get_sector_order_for_plot(N,cfg);
cm = get_graph_colormap(cfg,256);

methods = {};
Yhats = {};
methods{end+1} = 'Observed'; Yhats{end+1} = Yobs;
if ~isempty(proposed)
    methods{end+1} = 'Proposed';
    Yhats{end+1} = max(proposed.model.A * proposed.model.Clist{1}.',0);
end
if ~isempty(pureBTD)
    methods{end+1} = sprintf('Pure LL1-BTD L=%d', pureBTD.best.L);
    Yhats{end+1} = pureBTD.best.Yhat;
end
if ~isempty(bca)
    methods{end+1} = sprintf('Zhu/BCA sym-BTD L=%d', bca.best.L);
    Yhats{end+1} = bca.best.Yhat;
end

vals = [];
for m = 1:numel(Yhats)
    vals = [vals; Yhats{m}(:,sel)]; %#ok<AGROW>
end
pos = vals(vals>0);
if isempty(pos), vmax=1; else
    vmax = prctile(pos, cfg.adjPercentileForCaxis);
    vmax = max(vmax, max(pos)*0.1);
end

fig = figure('Visible','off','Color','w','Position',[20 20 250*K 230*numel(methods)]);
tiledlayout(numel(methods),K,'TileSpacing','compact','Padding','compact');
for m = 1:numel(methods)
    for kk = 1:K
        t = sel(kk);
        M = vec_to_symmat(Yhats{m}(:,t), N, idx_i, idx_j);
        M = M(ord,ord);
        nexttile;
        imagesc(M); axis image off;
        colormap(gca,cm); caxis([0 vmax]);
        draw_sector_guides(gca,cfg,N);
        if m == 1
            title(sprintf('t=%d',t),'FontSize',10);
        end
        if kk == 1
            ylabel(methods{m}, 'Interpreter','none','FontWeight','bold');
            text(-0.18*N, N/2, methods{m}, 'Rotation',90, 'HorizontalAlignment','center', ...
                'VerticalAlignment','middle', 'Interpreter','none', 'FontWeight','bold');
        end
    end
end
cb = colorbar; cb.Layout.Tile = 'east'; cb.Label.String = 'edge weight';
sgtitle('Observed vs proposed vs tensor-decomposition reconstructions | sector-sorted', 'FontWeight','bold');
save_figure(fig, fullfile(outDir,'comparative_observed_proposed_BTD_BCA_reconstruction_slices.png'), cfg);
end

function plot_comparative_error_curves(Yobs, proposed, pureBTD, bca, cfg, outDir)
T = size(Yobs,2);
x = get_time_axis(T,cfg);
fig = figure('Visible','off','Color','w','Position',[80 80 1100 420]);
hold on;
leg = {};
if ~isempty(proposed)
    Yhat = max(proposed.model.A * proposed.model.Clist{1}.',0);
    met = compute_edge_reconstruction_metrics(Yobs,Yhat);
    plot(x, met.errOverTime, 'LineWidth', 2.5);
    leg{end+1} = sprintf('Proposed mean %.4g', met.meanTimeRel); %#ok<AGROW>
end
if ~isempty(pureBTD)
    plot(x, pureBTD.best.metrics.errOverTime, 'LineWidth', 2.3);
    leg{end+1} = sprintf('Pure LL1-BTD L=%d mean %.4g', pureBTD.best.L, pureBTD.best.metrics.meanTimeRel); %#ok<AGROW>
end
if ~isempty(bca)
    plot(x, bca.best.metrics.errOverTime, 'LineWidth', 2.3);
    leg{end+1} = sprintf('Zhu/BCA sym-BTD L=%d mean %.4g', bca.best.L, bca.best.metrics.meanTimeRel); %#ok<AGROW>
end
grid on; box on;
xlabel('snapshot');
ylabel('relative edge reconstruction error');
title('Reconstruction error over time: proposed vs tensor baselines', 'FontWeight','bold');
legend(leg, 'Location','best');
format_time_axis(gca,T,cfg);
set(gca,'FontSize',12,'LineWidth',1);
save_figure(fig, fullfile(outDir,'comparative_reconstruction_error_over_time.png'), cfg);
end

function plot_comparative_metric_bars(proposed, pureBTD, bca, cfg, outDir)
names = {};
vals = [];
fits = [];
if ~isempty(proposed)
    names{end+1} = 'Proposed'; %#ok<AGROW>
    vals(end+1) = proposed.metrics.meanRecRel; %#ok<AGROW>
    fits(end+1) = NaN; %#ok<AGROW>
end
if ~isempty(pureBTD)
    names{end+1} = sprintf('Pure BTD L=%d', pureBTD.best.L); %#ok<AGROW>
    vals(end+1) = pureBTD.best.metrics.relEdgeError; %#ok<AGROW>
    fits(end+1) = pureBTD.best.metrics.fit; %#ok<AGROW>
end
if ~isempty(bca)
    names{end+1} = sprintf('BCA L=%d', bca.best.L); %#ok<AGROW>
    vals(end+1) = bca.best.metrics.relEdgeError; %#ok<AGROW>
    fits(end+1) = bca.best.metrics.fit; %#ok<AGROW>
end

fig = figure('Visible','off','Color','w','Position',[80 80 720 420]);
bar(vals);
grid on; box on;
set(gca,'XTick',1:numel(names),'XTickLabel',names);
xtickangle(25);
ylabel('relative edge reconstruction error');
title('Mean reconstruction error comparison', 'FontWeight','bold');
set(gca,'FontSize',12,'LineWidth',1);
save_figure(fig, fullfile(outDir,'comparative_mean_reconstruction_error_bar.png'), cfg);

T = table(names(:), vals(:), fits(:), 'VariableNames', {'method','relEdgeError','fit'});
writetable(T, fullfile(outDir,'comparative_metric_table.csv'));
end

function plot_comparative_clean_reference(Yclean, Yobs, proposed, pureBTD, bca, N, idx_i, idx_j, cfg, outDir)
% Compare each method against clean dense clipped synthetic sequence too.
rows = {};
if ~isempty(proposed)
    Yhat = max(proposed.model.A * proposed.model.Clist{1}.',0);
    metObs = compute_edge_reconstruction_metrics(Yobs,Yhat);
    metClean = compute_edge_reconstruction_metrics(Yclean,Yhat);
    rows(end+1,:) = {'Proposed', NaN, metObs.relEdgeError, metClean.relEdgeError, metObs.fit, metClean.fit}; %#ok<AGROW>
end
if ~isempty(pureBTD)
    metObs = compute_edge_reconstruction_metrics(Yobs,pureBTD.best.Yhat);
    metClean = compute_edge_reconstruction_metrics(Yclean,pureBTD.best.Yhat);
    rows(end+1,:) = {'Pure LL1-BTD', pureBTD.best.L, metObs.relEdgeError, metClean.relEdgeError, metObs.fit, metClean.fit}; %#ok<AGROW>
end
if ~isempty(bca)
    metObs = compute_edge_reconstruction_metrics(Yobs,bca.best.Yhat);
    metClean = compute_edge_reconstruction_metrics(Yclean,bca.best.Yhat);
    rows(end+1,:) = {'Zhu/BCA sym-BTD', bca.best.L, metObs.relEdgeError, metClean.relEdgeError, metObs.fit, metClean.fit}; %#ok<AGROW>
end

Ttab = cell2table(rows, 'VariableNames', {'method','L','relErrObserved','relErrClean','fitObserved','fitClean'});
writetable(Ttab, fullfile(outDir,'comparative_observed_and_clean_reference_metrics.csv'));

% Plot clean vs observed only for visual reference.
T = size(Yobs,2);
sel = unique(round(linspace(1,T,min(6,T))));
K = numel(sel);
ord = get_sector_order_for_plot(N,cfg);
cm = get_graph_colormap(cfg,256);
vals = [Yclean(:,sel); Yobs(:,sel)];
pos = vals(vals>0);
if isempty(pos), vmax=1; else
    vmax = prctile(pos, cfg.adjPercentileForCaxis);
    vmax = max(vmax, max(pos)*0.1);
end

fig = figure('Visible','off','Color','w','Position',[40 40 260*K 470]);
tiledlayout(2,K,'TileSpacing','compact','Padding','compact');
for kk=1:K
    t=sel(kk);
    M=vec_to_symmat(Yclean(:,t),N,idx_i,idx_j); M=M(ord,ord);
    nexttile; imagesc(M); axis image off; colormap(gca,cm); caxis([0 vmax]); draw_sector_guides(gca,cfg,N);
    title(sprintf('clean t=%d',t),'FontSize',10);
end
for kk=1:K
    t=sel(kk);
    M=vec_to_symmat(Yobs(:,t),N,idx_i,idx_j); M=M(ord,ord);
    nexttile; imagesc(M); axis image off; colormap(gca,cm); caxis([0 vmax]); draw_sector_guides(gca,cfg,N);
    title(sprintf('observed sparse t=%d',t),'FontSize',10);
end
cb=colorbar; cb.Layout.Tile='east'; cb.Label.String='edge weight';
sgtitle('Clean clipped sequence vs observed sparse sequence', 'FontWeight','bold');
save_figure(fig, fullfile(outDir,'clean_reference_vs_observed_sparse_slices.png'), cfg);
end

function plot_proposed_true_template_comparison(model, trueData, N, idx_i, idx_j, cfg, outDir)
if ~isfield(trueData,'Atrue') || isempty(trueData.Atrue)
    return;
end
Atrue = trueData.Atrue;
Rtrue = size(Atrue,3);
Rlearn = cfg.R;
ord = get_sector_order_for_plot(N,cfg);
cm = get_graph_colormap(cfg,256);

fig = figure('Visible','off','Color','w','Position',[40 40 max(1200,260*max(Rtrue,Rlearn)) 720]);
tiledlayout(2,max(Rtrue,Rlearn),'TileSpacing','compact','Padding','compact');

for r=1:max(Rtrue,Rlearn)
    nexttile;
    if r <= Rtrue
        M = Atrue(:,:,r); M=M(ord,ord);
        pos=M(M>0);
        if isempty(pos), vmax=1; else, vmax=max(prctile(pos,99.7),max(pos)*0.2); end
        imagesc(M); axis image off; colormap(gca,cm); caxis([0 vmax]); draw_sector_guides(gca,cfg,N);
        title(sprintf('true A_%d',r));
    else
        axis off;
    end
end
for r=1:max(Rtrue,Rlearn)
    nexttile;
    if r <= Rlearn
        M = vec_to_symmat(model.A(:,r),N,idx_i,idx_j); M=M(ord,ord);
        pos=M(M>0);
        if isempty(pos), vmax=1; else, vmax=max(prctile(pos,99.7),max(pos)*0.2); end
        imagesc(M); axis image off; colormap(gca,cm); caxis([0 vmax]); draw_sector_guides(gca,cfg,N);
        title(sprintf('learned A_%d',r));
    else
        axis off;
    end
end
sgtitle('True synthetic templates vs proposed learned templates', 'FontWeight','bold');
save_figure(fig, fullfile(outDir,'true_vs_proposed_learned_templates.png'), cfg);
end

% Small helper because the uploaded plotting code calls this name in draw_sector_guides.
function labels = short_sector_labels(names)
labels = string(names);
labels = shorten_labels(labels);
end



% =========================================================================
% Imported solver/helper functions from your uploaded finance solver.
% Top-level finance loader/default config were replaced above for synthetic v8.
% =========================================================================

function r = make_run(name, modelType, nu, muSmoothC, etaF, lambdaB, muSmoothB, lambdaStar, beta, rhoC, dynHorizons, dynWeights, fullRolloutWeight)
r.runName = name;
r.modelType = modelType;
r.nu = nu;
r.muSmoothC = muSmoothC;
r.etaF = etaF;
r.lambdaB = lambdaB;
r.muSmoothB = muSmoothB;
r.lambdaStar = lambdaStar;
r.beta = beta;
r.rhoC = rhoC;
r.dynHorizons = dynHorizons;
r.dynWeights = dynWeights;
r.fullRolloutWeight = fullRolloutWeight;
end



function cfg = merge_config(baseCfg, runCfg)
cfg = baseCfg;
fn = fieldnames(runCfg);
for k = 1:numel(fn)
    cfg.(fn{k}) = runCfg.(fn{k});
end
end



function cfg = finalize_ridge_weights(cfg, Ylist)
Tminus = zeros(numel(Ylist),1);
for d = 1:numel(Ylist)
    Tminus(d) = max(1, size(Ylist{d},2)-1);
end
TbarMinus = mean(Tminus);

if isempty(cfg.dynHorizons)
    cfg.dynHorizons = 1;
end
if isempty(cfg.dynWeights)
    cfg.dynWeights = cfg.nu;
end
cfg.dynHorizons = cfg.dynHorizons(:).';
cfg.dynWeights = cfg.dynWeights(:).';
if numel(cfg.dynWeights) ~= numel(cfg.dynHorizons)
    error('dynWeights must have the same length as dynHorizons.');
end
cfg.nu = cfg.dynWeights(1); % convenience: one-step weight used for F-ridge scaling/printing

% Removed terms are forced to zero here, even if a run accidentally sets them.
cfg.rhoC = 0.0;      % no C-Frobenius ridge
cfg.muSmoothB = 0.0; % no D2B smoothness

if cfg.nu <= 0 || strcmpi(cfg.modelType, 'reconstruction')
    cfg.lambdaF = 0;
else
    cfg.lambdaF = cfg.etaF * cfg.nu / TbarMinus;
end
if strcmpi(cfg.modelType, 'reconstruction') || strcmpi(cfg.modelType, 'autonomous')
    cfg.lambdaB = 0;
    cfg.muSmoothB = 0;
end
if strcmpi(cfg.modelType, 'reconstruction')
    cfg.dynWeights(:) = 0;
    cfg.fullRolloutWeight = 0;
end
end



function experiments = make_experiments(Yfin, cfg) %#ok<INUSD>
experiments = struct([]);
experiments(end+1).name = 'finance01_baseline_abs_unsigned';
experiments(end).Ylist = {Yfin};
experiments(end).dayNames = {'Finance 01 baseline abs'};
end


function pre = preanalyze_data(Ylist, cfg)
Ycat = [];
for d = 1:numel(Ylist)
    Ycat = [Ycat, Ylist{d}]; %#ok<AGROW>
end
mass = sum(Ycat,1);
pos = Ycat(Ycat>0);
if isempty(pos); pos = 0; end
pre.mass_min = min(mass);
pre.mass_median = median(mass);
pre.mass_mean = mean(mass);
pre.mass_max = max(mass);
pre.edge_pos_min = min(pos);
pre.edge_pos_median = median(pos);
pre.edge_pos_mean = mean(pos);
pre.edge_pos_q995 = quantile(pos, cfg.dataDrivenCapQuantile);
pre.edge_pos_max = max(pos);
pre.suggested_mA = max(cfg.eps, pre.mass_median / max(cfg.dataDrivenTargetCoeffSum, cfg.eps));
rawCap = cfg.dataDrivenCapMultiplier * pre.edge_pos_q995;
capMin = cfg.dataDrivenCapMinRatio * pre.suggested_mA;
capMax = cfg.dataDrivenCapMaxRatio * pre.suggested_mA;
pre.suggested_uA = min(max(rawCap, capMin), capMax);
pre.rawCapFromQuantile = rawCap;
pre.capMin = capMin;
pre.capMax = capMax;
end



function write_preanalysis(path, pre, cfg)
fid = fopen(path, 'w');
fprintf(fid, 'Data preanalysis for financial unsigned temporal adjacency\n\n');
fprintf(fid, 'Template scale mode: %s\n', cfg.templateScaleMode);
fprintf(fid, 'Fixed mA/uA in config: mA=%.12e, uA=%.12e\n\n', cfg.mA, cfg.uA);
fprintf(fid, 'Snapshot total mass statistics:\n');
fprintf(fid, '  min     %.12e\n', pre.mass_min);
fprintf(fid, '  median  %.12e\n', pre.mass_median);
fprintf(fid, '  mean    %.12e\n', pre.mass_mean);
fprintf(fid, '  max     %.12e\n\n', pre.mass_max);
fprintf(fid, 'Positive observed edge-weight statistics:\n');
fprintf(fid, '  min     %.12e\n', pre.edge_pos_min);
fprintf(fid, '  median  %.12e\n', pre.edge_pos_median);
fprintf(fid, '  mean    %.12e\n', pre.edge_pos_mean);
fprintf(fid, '  q%.4f %.12e\n', cfg.dataDrivenCapQuantile, pre.edge_pos_q995);
fprintf(fid, '  max     %.12e\n\n', pre.edge_pos_max);
fprintf(fid, 'Suggested data-driven feasibility:\n');
fprintf(fid, '  suggested mA %.12e\n', pre.suggested_mA);
fprintf(fid, '  raw cap from high quantile %.12e\n', pre.rawCapFromQuantile);
fprintf(fid, '  cap lower/upper bounds %.12e / %.12e\n', pre.capMin, pre.capMax);
fprintf(fid, '  suggested uA %.12e\n', pre.suggested_uA);
fclose(fid);
end


function plot_data_preanalysis(Ylist, cfg, savePath)
fig = figure('Visible','off','Color','w','Position',[80 80 1100 380]);
hold on;
for d = 1:numel(Ylist)
    T = size(Ylist{d},2);
    x = get_time_axis(T,cfg);
    plot(x, sum(Ylist{d},1), 'LineWidth', 2.5);
end
grid on; box on;
xlabel('snapshot'); ylabel('total edge mass');
title('Fitted target total adjacency mass over time');
legend(arrayfun(@(d)sprintf('Sequence %d', d), 1:numel(Ylist), 'UniformOutput', false), 'Location','best');
format_time_axis(gca, size(Ylist{1},2), cfg);
set(gca,'FontSize',12,'LineWidth',1);
save_figure(fig, savePath, cfg);
end


function plot_finance_sector_legend(meta, savePath, cfg)
try
    names = meta.sectorNames;
    colors = meta.sectorColors;
    if isempty(names) || isempty(colors); return; end
    n = numel(names);
    fig = figure('Visible','off','Color','w','Position',[80 80 900 max(260,35*n+80)]);
    axis off; hold on;
    for k = 1:n
        y = n-k+1;
        rectangle('Position',[0.05 y-0.35 0.08 0.55], 'FaceColor', colors(k,:), 'EdgeColor','none');
        text(0.16, y-0.08, char(names(k)), 'FontSize',12, 'Interpreter','none');
    end
    xlim([0 1]); ylim([0 n+1]);
    title('GICS sector legend for sector-sorted finance plots', 'FontWeight','bold');
    save_figure(fig, savePath, cfg);
catch ME
    warning('Could not save sector legend: %s', ME.message);
end
end



function matFile = resolve_finance01_saved_mat(cfg)
% Resolve the exact saved preprocessing MAT file. This prevents the previous
% problem where a recursive search could accidentally pick a different MAT.
if ~isempty(cfg.financeMatFile)
    matFile = cfg.financeMatFile;
    if ~isfile(matFile)
        error('cfg.financeMatFile was set but does not exist:\n  %s', matFile);
    end
    return;
end

root = cfg.financePreprocessDir;
if isfolder(root)
    preprocessDir = root;
else
    % Try to find the timestamped directory below the current working tree.
    D = dir(fullfile(pwd, '**', root));
    D = D([D.isdir]);
    if isempty(D)
        error(['Cannot find preprocessing directory "%s" under pwd:\n  %s\n', ...
               'Set cfg.financePreprocessDir to the absolute path of finance_preprocessing_comparison_20260516_012500.'], root, pwd);
    end
    preprocessDir = fullfile(D(1).folder, D(1).name);
end

matFile = fullfile(preprocessDir, cfg.financeMethodSubdir, 'adjacency_sequence.mat');
if ~isfile(matFile)
    error(['Cannot find the exact saved 01_baseline_abs adjacency file:\n  %s\n', ...
           'Expected structure: <preprocessDir>/01_baseline_abs/adjacency_sequence.mat'], matFile);
end
end



function [Y, N, idx_i, idx_j, meta] = load_saved_finance01_edge_sequence(matFile)
% Load exactly the adjacency_sequence.mat saved by build_finance_preprocessing_comparison.m.
S = load(matFile);
required = {'Y','idx_i','idx_j'};
for q = 1:numel(required)
    if ~isfield(S, required{q})
        error('Saved preprocessing MAT is missing required variable "%s":\n  %s', required{q}, matFile);
    end
end

Y = double(S.Y);
Y(~isfinite(Y)) = 0;
Y = max(Y, 0);  % 01_baseline_abs is unsigned by construction

[E,T] = size(Y);
Nfloat = (1 + sqrt(1 + 8*E))/2;
N = round(Nfloat);
if abs(N - Nfloat) > 1e-8
    error('Loaded Y has E=%d rows, not N*(N-1)/2.', E);
end

idx_i = double(S.idx_i(:));
idx_j = double(S.idx_j(:));
if numel(idx_i) ~= E || numel(idx_j) ~= E
    error('idx_i/idx_j length does not match number of edge rows in Y.');
end

meta = struct();
meta.sourceMatFile = matFile;
meta.N = N;
meta.E = E;
meta.T = T;
meta.methodName = '01_baseline_abs';
meta.snapshotLabels = "m=" + string((1:T).');
meta.tickers = strings(0,1);
meta.sectorLabels = strings(N,1);
meta.sectorKnown = true(N,1);
meta.sectorOrder = [];
meta.sectorNames = strings(0,1);
meta.sectorBoundaries = [];
meta.sectorBlockMid = [];
meta.sectorColors = [];

if isfield(S,'tickers');         meta.tickers = string(S.tickers(:)); end
if isfield(S,'sectorLabels');    meta.sectorLabels = string(S.sectorLabels(:)); end
if isfield(S,'sectorKnown');     meta.sectorKnown = logical(S.sectorKnown(:)); end
if isfield(S,'sectorOrder');     meta.sectorOrder = double(S.sectorOrder(:)); end
if isfield(S,'sectorNames');     meta.sectorNames = string(S.sectorNames(:)); end
if isfield(S,'sectorBoundaries');meta.sectorBoundaries = double(S.sectorBoundaries(:)); end
if isfield(S,'sectorBlockMid');  meta.sectorBlockMid = double(S.sectorBlockMid(:)); end

% If the saved file did not include midpoints/boundaries, reconstruct them
% from the saved sector labels and sector order.
if isempty(meta.sectorNames) || isempty(meta.sectorBoundaries) || isempty(meta.sectorBlockMid)
    [ord, names, boundaries, mid] = make_sector_order_with_midpoints_local(meta.sectorLabels);
    if isempty(meta.sectorOrder); meta.sectorOrder = ord; end
    meta.sectorNames = names;
    meta.sectorBoundaries = boundaries;
    meta.sectorBlockMid = mid;
end
if isempty(meta.sectorOrder)
    [meta.sectorOrder, meta.sectorNames, meta.sectorBoundaries, meta.sectorBlockMid] = make_sector_order_with_midpoints_local(meta.sectorLabels);
end
if isempty(meta.sectorColors)
    meta.sectorColors = generate_sector_colors_local(max(1,numel(meta.sectorNames)));
end

if isfield(S,'diagT') && istable(S.diagT)
    dt = S.diagT;
    try
        if any(strcmp(dt.Properties.VariableNames,'mid_date'))
            meta.snapshotLabels = string(dt.mid_date);
        elseif any(strcmp(dt.Properties.VariableNames,'window_id'))
            meta.snapshotLabels = "m=" + string(dt.window_id);
        end
    catch
    end
elseif isfield(S,'mid_date')
    try
        meta.snapshotLabels = string(S.mid_date(:));
    catch
    end
end
if numel(meta.snapshotLabels) ~= T
    meta.snapshotLabels = "m=" + string((1:T).');
end

% Verify density is consistent with the saved 01 preprocessing.
dens = sum(Y > 1e-12, 1)/E;
fprintf('Saved 01_baseline_abs density: mean %.4f, min %.4f, max %.4f\n', mean(dens), min(dens), max(dens));
fprintf('Loaded sector order from saved preprocessing file; plots will be sorted by sector.\n');
end



function [order, sectorNames, boundaries, blockMid] = make_sector_order_with_midpoints_local(sectorLabels)
labs = string(sectorLabels(:));
labs(labs == "") = "Unknown";
[sectorNames, ~, gid] = unique(labs, 'stable');
[gid_sorted, order] = sort(gid, 'ascend');
nS = numel(sectorNames);
boundaries = [];
blockMid = zeros(nS, 1);
for k = 1:nS
    idx_k = find(gid_sorted == k);
    if ~isempty(idx_k)
        blockMid(k) = (idx_k(1) + idx_k(end))/2;
        if k < nS
            boundaries(end+1) = idx_k(end) + 0.5; %#ok<AGROW>
        end
    end
end
end



function C = generate_sector_colors_local(n)
if n <= 7
    C = lines(n);
else
    C_base = lines(7);
    nExtra = n - 7;
    C_extra = hsv(nExtra + 1);
    C_extra = C_extra(1:nExtra, :);
    C = [C_base; C_extra];
end
end



function X = load_temporal_network(matFile)
S = load(matFile);
fields = fieldnames(S);

if isfield(S, 'W_Cube2')
    raw = S.W_Cube2;
else
    raw = [];
    for k = 1:numel(fields)
        val = S.(fields{k});
        if iscell(val) || (isnumeric(val) && ndims(val) >= 2)
            raw = val;
            fprintf('Using variable %s from %s\n', fields{k}, matFile);
            break;
        end
    end
    if isempty(raw)
        error('No usable temporal adjacency variable found in %s.', matFile);
    end
end

if iscell(raw)
    T = numel(raw);
    X0 = double(raw{1});
    [N1,N2] = size(X0);
    if N1 ~= N2
        error('Cell entries are not square adjacency matrices.');
    end
    X = zeros(N1,N2,T);
    for t = 1:T
        Xt = double(raw{t});
        if ~isequal(size(Xt), [N1,N2])
            error('Cell entry %d has inconsistent size.', t);
        end
        X(:,:,t) = clean_adjacency(Xt);
    end
elseif isnumeric(raw)
    raw = double(raw);
    sz = size(raw);
    if ndims(raw) == 3 && sz(1) == sz(2)
        X = zeros(sz(1), sz(2), sz(3));
        for t = 1:sz(3)
            X(:,:,t) = clean_adjacency(raw(:,:,t));
        end
    elseif ndims(raw) == 3 && sz(2) == sz(3)
        X = zeros(sz(2), sz(3), sz(1));
        for t = 1:sz(1)
            X(:,:,t) = clean_adjacency(squeeze(raw(t,:,:)));
        end
    else
        error('Numeric variable has unsupported shape: %s.', mat2str(sz));
    end
else
    error('Unsupported data type in %s.', matFile);
end
end



function Xt = clean_adjacency(Xt)
Xt(~isfinite(Xt)) = 0;
Xt = (Xt + Xt.')/2;
Xt(1:size(Xt,1)+1:end) = 0;
Xt(Xt < 0 & Xt > -1e-12) = 0;
if any(Xt(:) < -1e-10)
    warning('Detected genuinely negative entries. This unsigned solver clips them to zero.');
    Xt = max(Xt,0);
end
end



function [idx_i, idx_j] = upper_tri_indices(N)
mask = triu(true(N),1);
[idx_i, idx_j] = find(mask);
end



function Y = tensor_to_edge_matrix(X, idx_i, idx_j)
[~,~,T] = size(X);
E = numel(idx_i);
Y = zeros(E,T);
linIdx = sub2ind([size(X,1), size(X,2)], idx_i, idx_j);
for t = 1:T
    Xt = X(:,:,t);
    Y(:,t) = Xt(linIdx);
end
end



function M = vec_to_symmat(a, N, idx_i, idx_j)
M = zeros(N,N);
lin1 = sub2ind([N,N], idx_i, idx_j);
lin2 = sub2ind([N,N], idx_j, idx_i);
M(lin1) = a;
M(lin2) = a;
end



function a = symmat_to_vec(M, idx_i, idx_j)
N = size(M,1);
linIdx = sub2ind([N,N], idx_i, idx_j);
a = M(linIdx);
end

% =====================================================================
% Training
% =====================================================================


function model = train_progression_model(Ylist, N, idx_i, idx_j, cfg, runName, outDir)
[A, Clist, F, Blist] = initialize_model_nmf(Ylist, N, idx_i, idx_j, cfg);
[obj, terms] = objective_all(Ylist, A, Clist, F, Blist, N, idx_i, idx_j, cfg);

hist.obj = zeros(cfg.maxOuter+1,1);
hist.rec = zeros(cfg.maxOuter+1,1);
hist.spec = zeros(cfg.maxOuter+1,1);
hist.overlap = zeros(cfg.maxOuter+1,1);
hist.dyn = zeros(cfg.maxOuter+1,1);
hist.smoothC = zeros(cfg.maxOuter+1,1);
hist.cRidge = zeros(cfg.maxOuter+1,1);
hist.fRidge = zeros(cfg.maxOuter+1,1);
hist.bRidge = zeros(cfg.maxOuter+1,1);
hist.bSmooth = zeros(cfg.maxOuter+1,1);
hist.obj(1) = obj;
hist.rec(1) = terms.rec;
hist.spec(1) = terms.spec;
hist.overlap(1) = terms.overlap;
hist.dyn(1) = terms.dyn;
hist.smoothC(1) = terms.smoothC;
hist.cRidge(1) = terms.cRidge;
hist.fRidge(1) = terms.fRidge;
hist.bRidge(1) = terms.bRidge;
hist.bSmooth(1) = terms.bSmooth;

fprintf('Initial objective %.6e | rec %.3e spec %.3e overlap %.3e dyn %.3e smoothC %.3e bR %.3e bS %.3e\n', ...
    obj, terms.rec, terms.spec, terms.overlap, terms.dyn, terms.smoothC, terms.bRidge, terms.bSmooth);

for outer = 1:cfg.maxOuter
    oldObj = obj;

    % A block.
    for sweep = 1:cfg.aSweepsPerOuter
        for r = 1:cfg.R
            [A, obj] = update_single_template_A(Ylist, A, Clist, F, Blist, r, obj, N, idx_i, idx_j, cfg);
        end
    end

    % C block.
    for d = 1:numel(Ylist)
        for cstep = 1:cfg.cStepsPerOuter
            [Clist{d}, obj] = update_single_C(Ylist, A, Clist, F, Blist, d, obj, N, idx_i, idx_j, cfg);
        end
    end

    % F block. For pure one-step, this uses closed-form ridge.
    % For multi-horizon losses, this uses gradient + Armijo, starting from current F.
    if is_one_step_only(cfg)
        F = update_F_shared(Clist, Blist, cfg);
    elseif has_dynamics(cfg) && ~strcmpi(cfg.modelType, 'reconstruction')
        F = update_F_shared_multihorizon_current(Clist, Blist, F, cfg);
    else
        F = eye(cfg.R);
    end

    % B block.
    Blist = update_B_all(Clist, F, cfg);

    [obj, terms] = objective_all(Ylist, A, Clist, F, Blist, N, idx_i, idx_j, cfg);

    hist.obj(outer+1) = obj;
    hist.rec(outer+1) = terms.rec;
    hist.spec(outer+1) = terms.spec;
    hist.overlap(outer+1) = terms.overlap;
    hist.dyn(outer+1) = terms.dyn;
    hist.smoothC(outer+1) = terms.smoothC;
    hist.cRidge(outer+1) = terms.cRidge;
    hist.fRidge(outer+1) = terms.fRidge;
    hist.bRidge(outer+1) = terms.bRidge;
    hist.bSmooth(outer+1) = terms.bSmooth;

    relDrop = (oldObj - obj)/max(1,abs(oldObj));
    if mod(outer, cfg.printEvery)==0
        fprintf('[%s] outer %03d | obj %.6e | relDrop %.3e | rec %.3e dyn %.3e bR %.3e bS %.3e rhoF %.3g\n', ...
            runName, outer, obj, relDrop, terms.rec, terms.dyn, terms.bRidge, terms.bSmooth, max(abs(eig(F))));
    end

    if outer >= cfg.minOuter && abs(relDrop) < cfg.objRelTol
        fprintf('Stopping by relative objective tolerance at outer=%d.\n', outer);
        hist = trim_history(hist, outer+1);
        break;
    end

    if outer == cfg.maxOuter
        hist = trim_history(hist, outer+1);
    end

    if mod(outer, 15)==0
        save(fullfile(outDir, sprintf('checkpoint_outer_%03d.mat', outer)), 'A', 'Clist', 'F', 'Blist', 'hist', 'cfg', '-v7.3');
    end
end

model.A = A;
model.Clist = Clist;
model.F = F;
model.Blist = Blist;
model.hist = hist;
model.runName = runName;
[model.finalObj, model.finalTerms] = objective_all(Ylist, A, Clist, F, Blist, N, idx_i, idx_j, cfg);
end



function hist = trim_history(hist, len)
fn = fieldnames(hist);
for k = 1:numel(fn)
    hist.(fn{k}) = hist.(fn{k})(1:len);
end
end

% =====================================================================
% Initialization
% =====================================================================


function [A, Clist, F, Blist] = initialize_model_nmf(Ylist, N, idx_i, idx_j, cfg)
R = cfg.R;
D = numel(Ylist);
Ycat = [];
Tlist = zeros(D,1);
for d = 1:D
    Ycat = [Ycat, max(Ylist{d},0)]; %#ok<AGROW>
    Tlist(d) = size(Ylist{d},2);
end
[E,Tcat] = size(Ycat);

posVals = Ycat(Ycat>0);
if isempty(posVals)
    scale = 1e-3;
else
    scale = max(mean(posVals), cfg.eps);
end
W = scale * (0.5 + rand(E,R));
H = max(0.1, mean(sum(Ycat,1))/max(cfg.mA,cfg.eps)) * (0.5 + rand(R,Tcat));

for it = 1:cfg.nmfIters
    W = W .* ((Ycat*H.') ./ max(W*(H*H.'), cfg.initEps));
    W = max(W, cfg.initEps);

    H = H .* ((W.'*Ycat) ./ max((W.'*W)*H, cfg.initEps));
    H = max(H, cfg.initEps);
end

A = zeros(E,R);
for r = 1:R
    A(:,r) = project_capped_simplex(W(:,r), cfg.mA, cfg.uA);
end

% Refit coefficients after projecting A.
H = max(H, cfg.initEps);
AtY = A.'*Ycat;
AtA = A.'*A;
rhoCcat = cfg.rhoC/(max(1,Tcat)*R);
for it = 1:cfg.initCRefineIters
    H = H .* (AtY ./ max(AtA*H + rhoCcat*H, cfg.initEps));
    H = max(H, cfg.initEps);
end
Ccat = H.';

Clist = cell(D,1);
pos = 1;
for d = 1:D
    Td = Tlist(d);
    Clist{d} = Ccat(pos:pos+Td-1,:);
    pos = pos + Td;
end

Blist = make_zero_Blist(Clist, R);
if cfg.nu <= 0 || strcmpi(cfg.modelType, 'reconstruction')
    F = eye(R);
else
    F = update_F_shared(Clist, Blist, cfg);
    Blist = update_B_all(Clist, F, cfg);
    if ~is_one_step_only(cfg) && has_dynamics(cfg)
        F = update_F_shared_multihorizon_current(Clist, Blist, F, cfg);
        Blist = update_B_all(Clist, F, cfg);
    end
end
end



function Blist = make_zero_Blist(Clist, R)
Blist = cell(numel(Clist),1);
for d = 1:numel(Clist)
    T = size(Clist{d},1);
    Blist{d} = zeros(max(T-1,0), R);
end
end

% =====================================================================
% Objective and terms
% =====================================================================


function [obj, terms] = objective_all(Ylist, A, Clist, F, Blist, N, idx_i, idx_j, cfg)
R = cfg.R;
terms.rec = 0;
terms.dyn = 0;
terms.smoothC = 0;
terms.cRidge = 0;
terms.bRidge = 0;
terms.bSmooth = 0;

for d = 1:numel(Ylist)
    Y = Ylist{d};
    C = Clist{d};
    B = Blist{d};
    T = size(C,1);
    RY = A*C.' - Y;
    terms.rec = terms.rec + 0.5*sum(RY(:).^2);

    if has_dynamics(cfg) && T >= 2
        terms.dyn = terms.dyn + multihorizon_dyn_loss(C, F, B, cfg);
    end

    terms.smoothC = terms.smoothC + smooth2_loss_C(C, cfg);
    terms.cRidge = terms.cRidge + 0; % removed: no C-Frobenius ridge
    [br, bs] = B_regularization_terms(B, cfg);
    terms.bRidge = terms.bRidge + br;
    terms.bSmooth = terms.bSmooth + bs;
end

terms.spec = 0;
for r = 1:R
    Mr = vec_to_symmat(A(:,r), N, idx_i, idx_j);
    ev = eig((Mr+Mr.')/2);
    terms.spec = terms.spec + cfg.lambdaStar*sum(abs(ev));
end

terms.overlap = 0;
for r = 1:R
    for s = r+1:R
        terms.overlap = terms.overlap + cfg.beta*(A(:,r).'*A(:,s));
    end
end

terms.fRidge = cfg.lambdaF/2*sum(F(:).^2);
obj = terms.rec + terms.dyn + terms.smoothC + terms.cRidge + terms.spec + terms.overlap + terms.fRidge + terms.bRidge + terms.bSmooth;
end



function tf = has_dynamics(cfg)
tf = any(cfg.dynWeights > 0) || cfg.fullRolloutWeight > 0;
end



function val = multihorizon_dyn_loss(C, F, B, cfg)
T = size(C,1);
val = 0;
for hidx = 1:numel(cfg.dynHorizons)
    k = cfg.dynHorizons(hidx);
    w = cfg.dynWeights(hidx);
    if w <= 0 || T <= k; continue; end
    E = multistep_residual(C, F, B, k);
    val = val + w/(2*(T-k))*sum(E(:).^2);
end
if cfg.fullRolloutWeight > 0 && T >= 2
    Croll = rollout_C_learnedB(C(1,:), F, B, T);
    Efull = Croll(2:end,:) - C(2:end,:);
    val = val + cfg.fullRolloutWeight/(2*(T-1))*sum(Efull(:).^2);
end
end



function E = multistep_residual(C, F, B, k)
T = size(C,1);
Fpows = precompute_F_powers(F, k);
Pred = C(1:T-k,:)*Fpows{k+1};
for j = 0:k-1
    Pred = Pred + B(1+j:T-k+j,:)*Fpows{k-j};
end
E = Pred - C(1+k:T,:);
end



function Fpows = precompute_F_powers(F, kmax)
R = size(F,1);
Fpows = cell(kmax+1,1);
Fpows{1} = eye(R);
for p = 1:kmax
    Fpows{p+1} = Fpows{p}*F;
end
end



function val = smooth2_loss_C(C, cfg)
T = size(C,1);
if cfg.muSmoothC <= 0 || T < 3
    val = 0; return;
end
S2 = C(3:end,:) - 2*C(2:end-1,:) + C(1:end-2,:);
val = cfg.muSmoothC/(2*(T-2))*sum(S2(:).^2);
end



function [ridgeVal, smoothVal] = B_regularization_terms(B, cfg)
% B ridge is kept.  D2B smoothness is intentionally removed.
ridgeVal = cfg.lambdaB/2*sum(B(:).^2);
smoothVal = 0;
end

% =====================================================================
% A-update
% =====================================================================


function [A, currentObj] = update_single_template_A(Ylist, A, Clist, F, Blist, r, currentObj, N, idx_i, idx_j, cfg) %#ok<INUSD>
aOld = A(:,r);
b = sum(A,2) - A(:,r);

g = cfg.beta*b;
lip = 0;
for d = 1:numel(Ylist)
    Y = Ylist{d};
    C = Clist{d};
    c = C(:,r);
    Rfull = Y - A*C.';
    Rr = Rfull + A(:,r)*c.';
    g = g + (norm(c)^2)*A(:,r) - Rr*c;
    lip = lip + norm(c)^2;
end

alpha0 = min(cfg.alphaAMax, 1/max(lip, cfg.eps));
alpha = alpha0;
accepted = false;

for bt = 1:cfg.aBacktrackMax
    v = aOld - alpha*g;
    aTrial = prox_spectral_capped_admm(v, N, idx_i, idx_j, alpha, cfg.lambdaStar, cfg.mA, cfg.uA, cfg);

    Atrial = A;
    Atrial(:,r) = aTrial;
    [trialObj, ~] = objective_all(Ylist, Atrial, Clist, F, Blist, N, idx_i, idx_j, cfg);
    dec = cfg.armijoSigma/(2*alpha)*sum((aTrial-aOld).^2);

    if trialObj <= currentObj - dec || trialObj <= currentObj + 1e-10
        A = Atrial;
        currentObj = trialObj;
        accepted = true;
        break;
    end
    alpha = cfg.backtrackTau*alpha;
    if alpha < cfg.alphaAMin
        break;
    end
end

if ~accepted
    A(:,r) = aOld;
end
end

% =====================================================================
% Spectral + capped-simplex prox via inner ADMM
% =====================================================================


function a = prox_spectral_capped_admm(v, N, idx_i, idx_j, alpha, lambdaStar, mA, uA, cfg)
if lambdaStar <= 0
    a = project_capped_simplex(v, mA, uA);
    return;
end

rho = cfg.admmRhoScale/max(alpha, cfg.eps);
a = project_capped_simplex(v, mA, uA);
X = vec_to_symmat(a, N, idx_i, idx_j);
Udual = zeros(N,N);
Mprev = X;

for it = 1:cfg.admmMaxIter
    H = vec_to_symmat(a, N, idx_i, idx_j) - Udual;
    H = (H + H.')/2;
    [Q,D] = eig(H);
    d = diag(D);
    shrink = sign(d).*max(abs(d) - lambdaStar/rho, 0);
    X = Q*diag(shrink)*Q.';
    X = (X + X.')/2;

    Qmat = X + Udual;
    q = symmat_to_vec(Qmat, idx_i, idx_j);
    w = ((1/alpha)*v + 2*rho*q) / ((1/alpha) + 2*rho);
    aNew = project_capped_simplex(w, mA, uA);
    Mnew = vec_to_symmat(aNew, N, idx_i, idx_j);

    Udual = Udual + X - Mnew;

    primal = norm(X - Mnew, 'fro')/max(1, norm(Mnew,'fro'));
    dual = rho*norm(Mnew - Mprev, 'fro')/max(1, norm(Udual,'fro'));

    a = aNew;
    Mprev = Mnew;
    if primal < cfg.admmTol && dual < 10*cfg.admmTol
        break;
    end
end
end



function a = project_capped_simplex(w, mass, cap)
w = double(w(:));
E = numel(w);
if mass < -1e-12 || mass > E*cap + 1e-12
    error('Infeasible capped simplex: mass %.4g, cap %.4g, E %d.', mass, cap, E);
end
mass = min(max(mass,0), E*cap);

lo = min(w) - cap;
hi = max(w);
for it = 1:100
    theta = 0.5*(lo+hi);
    a = min(cap, max(w - theta, 0));
    s = sum(a);
    if s > mass
        lo = theta;
    else
        hi = theta;
    end
    if abs(s-mass) <= 1e-12*max(1,mass)
        break;
    end
end
theta = 0.5*(lo+hi);
a = min(cap, max(w - theta, 0));
diffMass = mass - sum(a);
if abs(diffMass) > 1e-10
    free = find(a > 1e-10 & a < cap-1e-10);
    if ~isempty(free)
        a(free) = a(free) + diffMass/numel(free);
        a = min(cap, max(a,0));
    end
end
end

% =====================================================================
% C-update
% =====================================================================


function [Cnew, currentObj] = update_single_C(Ylist, A, Clist, F, Blist, d, currentObj, N, idx_i, idx_j, cfg)
C = Clist{d};
Y = Ylist{d};
B = Blist{d};
T = size(C,1);
R = size(C,2);

Grad = grad_C_single(Y, A, C, F, B, cfg);

lipRec = norm(A.'*A, 2);
lipDyn = estimate_dyn_lip_C(F, T, cfg);
lipSmooth = cfg.muSmoothC * 16/max(1,T-2);
lipRidge = 0; % removed: no C-Frobenius ridge
alpha = min(cfg.alphaCMax, 1/max(lipRec+lipDyn+lipSmooth+lipRidge, cfg.eps));
accepted = false;

for bt = 1:cfg.cBacktrackMax
    Ctrial = max(C - alpha*Grad, 0);
    ClistTrial = Clist;
    ClistTrial{d} = Ctrial;
    [trialObj, ~] = objective_all(Ylist, A, ClistTrial, F, Blist, N, idx_i, idx_j, cfg);
    dec = cfg.armijoSigma/(2*alpha)*sum((Ctrial(:)-C(:)).^2);

    if trialObj <= currentObj - dec || trialObj <= currentObj + 1e-10
        Cnew = Ctrial;
        currentObj = trialObj;
        accepted = true;
        break;
    end
    alpha = cfg.backtrackTau*alpha;
    if alpha < cfg.alphaCMin
        break;
    end
end

if ~accepted
    Cnew = C;
end
end



function Grad = grad_C_single(Y, A, C, F, B, cfg)
T = size(C,1);
R = size(C,2);
RY = A*C.' - Y;
Grad = RY.'*A;

if T >= 2 && has_dynamics(cfg)
    Grad = Grad + grad_C_multihorizon(C, F, B, cfg);
end

Grad = Grad + grad_C_smooth2(C, cfg);
% Removed C-Frobenius ridge: no cfg.rhoC/(T*R)*C term.
end



function Gdyn = grad_C_multihorizon(C, F, B, cfg)
T = size(C,1); R = size(C,2);
Gdyn = zeros(T,R);
if T < 2; return; end
kmax = max([cfg.dynHorizons(:); 1]);
if cfg.fullRolloutWeight > 0
    kmax = max(kmax, T-1);
end
Fpows = precompute_F_powers(F, kmax);

for hidx = 1:numel(cfg.dynHorizons)
    k = cfg.dynHorizons(hidx);
    w = cfg.dynWeights(hidx);
    if w <= 0 || T <= k; continue; end
    alpha = w/(T-k);
    E = multistep_residual(C, F, B, k);
    Gdyn(1:T-k,:) = Gdyn(1:T-k,:) + alpha*(E*Fpows{k+1}.');
    Gdyn(1+k:T,:) = Gdyn(1+k:T,:) - alpha*E;
end

if cfg.fullRolloutWeight > 0 && T >= 2
    alpha = cfg.fullRolloutWeight/(T-1);
    Croll = rollout_C_learnedB(C(1,:), F, B, T);
    Efull = Croll(2:end,:) - C(2:end,:);
    kfull = T-1;
    Fpfull = precompute_F_powers(F, kfull);
    for q = 1:kfull
        Gdyn(1,:) = Gdyn(1,:) + alpha*(Efull(q,:)*Fpfull{q+1}.');
        Gdyn(q+1,:) = Gdyn(q+1,:) - alpha*Efull(q,:);
    end
end
end



function Gs = grad_C_smooth2(C, cfg)
T = size(C,1); R = size(C,2);
Gs = zeros(T,R);
if cfg.muSmoothC <= 0 || T < 3
    return;
end
S2 = C(3:end,:) - 2*C(2:end-1,:) + C(1:end-2,:);
a = cfg.muSmoothC/(T-2);
Gs(1:end-2,:) = Gs(1:end-2,:) + a*S2;
Gs(2:end-1,:) = Gs(2:end-1,:) - 2*a*S2;
Gs(3:end,:)   = Gs(3:end,:)   + a*S2;
end




function L = estimate_dyn_lip_C(F, T, cfg)
L = 0;
if T < 2 || ~has_dynamics(cfg); return; end
kmax = max([cfg.dynHorizons(:); 1]);
Fpows = precompute_F_powers(F, kmax);
for hidx = 1:numel(cfg.dynHorizons)
    k = cfg.dynHorizons(hidx);
    w = cfg.dynWeights(hidx);
    if w <= 0 || T <= k; continue; end
    alpha = w/(T-k);
    L = L + alpha*(norm(Fpows{k+1},2)+1)^2;
end
if cfg.fullRolloutWeight > 0
    % Conservative bound for dependence on C_1 and C_{q+1}.
    S = 0;
    for q = 1:T-1
        if q <= numel(Fpows)-1
            Fq = Fpows{q+1};
        else
            Fq = F^q;
        end
        S = S + norm(Fq,2)^2 + 1;
    end
    L = L + cfg.fullRolloutWeight/max(1,T-1)*S;
end
end

% =====================================================================
% F and B updates
% =====================================================================


function F = update_F_shared(Clist, Blist, cfg)
R = size(Clist{1},2);
if ~has_dynamics(cfg) || strcmpi(cfg.modelType, 'reconstruction')
    F = eye(R);
    return;
end

% Closed-form one-step ridge. For multi-horizon runs this is used only as
% an initialization/fallback; the outer loop then refines F by gradient+Armijo.
S1 = zeros(R,R); S2 = zeros(R,R);
for d = 1:numel(Clist)
    C = Clist{d}; B = Blist{d}; T = size(C,1);
    if T < 2; continue; end
    Cm = C(1:T-1,:); Cp = C(2:T,:);
    w = max(cfg.dynWeights(1), cfg.eps)/(T-1);
    S1 = S1 + w*(Cm.'*Cm);
    S2 = S2 + w*(Cm.'*(Cp - B));
end
F = (S1 + cfg.lambdaF*eye(R)) \ S2;
end



function tf = is_one_step_only(cfg)
tf = numel(cfg.dynHorizons)==1 && cfg.dynHorizons(1)==1 && cfg.fullRolloutWeight <= 0;
end



function Fnew = update_F_shared_multihorizon_current(Clist, Blist, F, cfg)
Fnew = F;
for step = 1:cfg.fStepsPerOuter
    [subObj, G] = F_subproblem_obj_grad(Clist, Blist, Fnew, cfg);
    gnorm2 = sum(G(:).^2);
    if gnorm2 < 1e-18; break; end
    alpha = min(cfg.alphaFMax, 1/max(1, sqrt(gnorm2)));
    accepted = false;
    for bt = 1:cfg.fBacktrackMax
        Ftrial = Fnew - alpha*G;
        subTrial = F_subproblem_obj(Clist, Blist, Ftrial, cfg);
        if subTrial <= subObj - cfg.armijoSigma*alpha*gnorm2 || subTrial <= subObj + 1e-12
            Fnew = Ftrial;
            accepted = true;
            break;
        end
        alpha = cfg.backtrackTau*alpha;
        if alpha < cfg.alphaFMin; break; end
    end
    if ~accepted; break; end
end
end



function val = F_subproblem_obj(Clist, Blist, F, cfg)
val = cfg.lambdaF/2*sum(F(:).^2);
for d = 1:numel(Clist)
    val = val + multihorizon_dyn_loss(Clist{d}, F, Blist{d}, cfg);
end
end



function [val, G] = F_subproblem_obj_grad(Clist, Blist, F, cfg)
val = cfg.lambdaF/2*sum(F(:).^2);
G = cfg.lambdaF*F;
for d = 1:numel(Clist)
    C = Clist{d}; B = Blist{d}; T = size(C,1);
    if T < 2; continue; end
    [vd, gd] = dyn_loss_gradF_single(C, F, B, cfg);
    val = val + vd;
    G = G + gd;
end
end



function [val, G] = dyn_loss_gradF_single(C, F, B, cfg)
R = size(C,2); T = size(C,1);
G = zeros(R,R); val = 0;
kmax = max([cfg.dynHorizons(:); 1]);
Fpows = precompute_F_powers(F, max(kmax,T-1));
for hidx = 1:numel(cfg.dynHorizons)
    k = cfg.dynHorizons(hidx); w = cfg.dynWeights(hidx);
    if w <= 0 || T <= k; continue; end
    alpha = w/(T-k);
    E = multistep_residual(C, F, B, k);
    val = val + alpha/2*sum(E(:).^2);
    X = C(1:T-k,:);
    G = G + alpha*grad_X_F_power(X, E, Fpows, k);
    for j = 0:k-1
        m = k-1-j;
        if m <= 0; continue; end
        Xb = B(1+j:T-k+j,:);
        G = G + alpha*grad_X_F_power(Xb, E, Fpows, m);
    end
end
if cfg.fullRolloutWeight > 0 && T >= 2
    alpha = cfg.fullRolloutWeight/(T-1);
    Croll = rollout_C_learnedB(C(1,:), F, B, T);
    Efull = Croll(2:end,:) - C(2:end,:);
    val = val + alpha/2*sum(Efull(:).^2);
    for q = 1:T-1
        E = Efull(q,:);
        Xc = C(1,:);
        G = G + alpha*grad_X_F_power(Xc, E, Fpows, q);
        for j = 0:q-1
            m = q-1-j;
            if m <= 0; continue; end
            Xb = B(1+j,:);
            G = G + alpha*grad_X_F_power(Xb, E, Fpows, m);
        end
    end
end
end



function G = grad_X_F_power(X, E, Fpows, m)
R = size(Fpows{1},1);
G = zeros(R,R);
if m <= 0; return; end
XTE = X.'*E;
for p = 0:m-1
    G = G + Fpows{p+1}.' * XTE * Fpows{m-p}.';
end
end



function Blist = update_B_all(Clist, F, cfg)
R = size(Clist{1},2);
Blist = cell(numel(Clist),1);
for d = 1:numel(Clist)
    C = Clist{d}; T = size(C,1); n = max(T-1,0);
    if n == 0 || ~has_dynamics(cfg) || ~strcmpi(cfg.modelType, 'learnedB')
        Blist{d} = zeros(n,R);
        continue;
    end
    Blist{d} = solve_B_multihorizon(C, F, cfg);
end
end



function B = solve_B_multihorizon(C, F, cfg)
T = size(C,1); R = size(C,2); n = T-1;
NR = n*R;
H = cfg.lambdaB*eye(NR);
rhs = zeros(NR,1);
% Removed D2B smoothness: no kron(I, D2'*D2) term is added here.
for hidx = 1:numel(cfg.dynHorizons)
    k = cfg.dynHorizons(hidx); w = cfg.dynWeights(hidx);
    if w <= 0 || T <= k; continue; end
    alpha = w/(T-k);
    [Kmat, target] = build_B_operator_multistep(C, F, k);
    H = H + alpha*(Kmat.'*Kmat);
    rhs = rhs + alpha*(Kmat.'*target(:));
end
if cfg.fullRolloutWeight > 0 && T >= 2
    alpha = cfg.fullRolloutWeight/(T-1);
    [Kmat, target] = build_B_operator_full(C, F);
    H = H + alpha*(Kmat.'*Kmat);
    rhs = rhs + alpha*(Kmat.'*target(:));
end
b = H \ rhs;
B = reshape(b, [n, R]);
end



function [Kmat, target] = build_B_operator_multistep(C, F, k)
T = size(C,1); R = size(C,2); n = T-1; mrows = T-k;
Fpows = precompute_F_powers(F, k);
target = C(1+k:T,:) - C(1:T-k,:)*Fpows{k+1};
Kmat = zeros(mrows*R, n*R);
for t = 1:mrows
    for q = 1:R
        row = t + (q-1)*mrows;
        for j = 0:k-1
            s = t+j;
            P = Fpows{k-j}; % F^(k-1-j), because cell index exponent+1
            for p = 1:R
                col = s + (p-1)*n;
                Kmat(row,col) = Kmat(row,col) + P(p,q);
            end
        end
    end
end
end











function plot_autonomous_only_rollout(C, F, B, cfg, dayName, savePath)
% Compare discovered C with three rollouts:
%   - autonomous-only  : iterate c_{t+1} = c_t F      (no B)
%   - one-step B-forced: c_{t+1} = c_t F + B_t        (already in code)
%   - full B-rollout   : iterate c_{t+1} = c_t F + B_t starting from c_1
% This directly tests whether F alone can reproduce regime sequence.

T = size(C,1); R = size(C,2);

% Autonomous-only: zero-out B
Cauto = rollout_C_learnedB(C(1,:), F, zeros(size(B)), T);

% Full B-rollout (matches the curve in the discovered/1step/Brollout plot)
Croll = rollout_C_learnedB(C(1,:), F, B, T);

% One-step B-forced (defined for t = 2..T)
C1pred = NaN(T, R);
if T >= 2
    C1pred(2:T,:) = C(1:T-1,:)*F + B;
end

scale = max(abs([C(:); Cauto(:); Croll(:); C1pred(isfinite(C1pred)); cfg.eps]));
x = get_time_axis(T, cfg);

fig = figure('Visible','off','Color','w','Position',[80 80 1200 320*R]);
tiledlayout(R, 1, 'TileSpacing','compact','Padding','compact');
for r = 1:R
    nexttile; hold on;
    plot(x, C(:,r)/scale,     '-',  'LineWidth', 2.8);
    plot(x, Cauto(:,r)/scale, '-.', 'LineWidth', 2.6);
    plot(x, Croll(:,r)/scale, '--', 'LineWidth', 2.2);
    plot(x, C1pred(:,r)/scale,':',  'LineWidth', 2.0);
    grid on; box on;
    ylabel(sprintf('c_%d / common |max|', r));
    title(sprintf('%s component %d: discovered, autonomous-only (B=0), full B-rollout, one-step B', ...
        dayName, r), 'Interpreter','none','FontWeight','bold');
    if r == 1
        legend({'discovered C', ...
                'autonomous-only rollout (B \equiv 0)', ...
                'full B-rollout from c_1', ...
                'one-step C_t F + B_t'}, 'Location','best');
    end
    format_time_axis(gca, T, cfg);
    set(gca,'FontSize',11,'LineWidth',1);
end
xlabel('snapshot');
save_figure(fig, savePath, cfg);
end









function [Kmat, target] = build_B_operator_full(C, F)
T = size(C,1); R = size(C,2); n = T-1;
Fpows = precompute_F_powers(F, n);
target = zeros(n,R);
for qstep = 1:n
    target(qstep,:) = C(qstep+1,:) - C(1,:)*Fpows{qstep+1};
end
Kmat = zeros(n*R, n*R);
for qstep = 1:n
    for q = 1:R
        row = qstep + (q-1)*n;
        for j = 0:qstep-1
            s = 1+j;
            P = Fpows{qstep-j}; % F^(qstep-1-j)
            for p = 1:R
                col = s + (p-1)*n;
                Kmat(row,col) = Kmat(row,col) + P(p,q);
            end
        end
    end
end
end



function D2 = second_diff_matrix(n)
D2 = zeros(max(n-2,0), n);
for i = 1:n-2
    D2(i,i) = 1;
    D2(i,i+1) = -2;
    D2(i,i+2) = 1;
end
end

% =====================================================================
% Metrics, sorting, plotting, diagnostics
% =====================================================================


function metrics = compute_all_metrics(model, Ylist, cfg) %#ok<INUSD>
D = numel(Ylist);
recVals = nan(D,1);
dynFullVals = nan(D,1);
dynAutoVals = nan(D,1);
rollVals = nan(D,1);
forcingVals = nan(D,1);
bRelVals = nan(D,1);
multiVals = nan(D,1);
for d = 1:D
    Y = Ylist{d}; C = model.Clist{d}; B = model.Blist{d}; T = size(C,1);
    recVals(d) = norm(Y - model.A*C.', 'fro')/max(norm(Y,'fro'), eps);
    if T >= 2
        Cm = C(1:T-1,:); Cp = C(2:T,:);
        autoPart = Cm*model.F;
        forcePart = B;
        dynFullVals(d) = norm(Cp - autoPart - forcePart, 'fro')/max(norm(Cp,'fro'), eps);
        dynAutoVals(d) = norm(Cp - autoPart, 'fro')/max(norm(Cp,'fro'), eps);
        denom = norm(autoPart,'fro') + norm(forcePart,'fro');
        forcingVals(d) = norm(forcePart,'fro')/max(denom, eps);
        bRelVals(d) = norm(B,'fro')/max(norm(Cp,'fro'), eps);
        multiVals(d) = multihorizon_metric(C, model.F, B, cfg);
    end
    Croll = rollout_C_learnedB(C(1,:), model.F, B, T);
    rollVals(d) = norm(Croll-C,'fro')/max(norm(C,'fro'), eps);
end
metrics.meanRecRel = nanmean_local(recVals);
metrics.meanDynFullRel = nanmean_local(dynFullVals);
metrics.meanDynAutoOnlyRel = nanmean_local(dynAutoVals);
metrics.meanFullRolloutRel = nanmean_local(rollVals);
metrics.meanMultiHorizonRel = nanmean_local(multiVals);
metrics.meanForcingFrac = nanmean_local(forcingVals);
metrics.meanBRelRms = nanmean_local(bRelVals);
metrics.rhoF = max(abs(eig(model.F)));
end



function v = multihorizon_metric(C, F, B, cfg)
T = size(C,1);
num = 0; den = 0;
for hidx = 1:numel(cfg.dynHorizons)
    k = cfg.dynHorizons(hidx);
    if T <= k; continue; end
    E = multistep_residual(C, F, B, k);
    num = num + sum(E(:).^2);
    den = den + sum(sum(C(1+k:T,:).^2));
end
if den <= eps
    v = NaN;
else
    v = sqrt(num/den);
end
end


function model = sort_components_by_coefficient_peak(model, Ylist, N, idx_i, idx_j, cfg)
R = cfg.R;
Call = [];
for d = 1:numel(model.Clist)
    C = model.Clist{d};
    Cn = C ./ max(max(C,[],1), cfg.eps);
    Call = [Call; Cn]; %#ok<AGROW>
end
peakIdx = zeros(1,R);
for r = 1:R
    [~,peakIdx(r)] = max(Call(:,r));
end
[~,p] = sort(peakIdx, 'ascend');

model.A = model.A(:,p);
for d = 1:numel(model.Clist)
    model.Clist{d} = model.Clist{d}(:,p);
    model.Blist{d} = model.Blist{d}(:,p);
end
model.F = model.F(p,p);
[model.finalObj, model.finalTerms] = objective_all(Ylist, model.A, model.Clist, model.F, model.Blist, N, idx_i, idx_j, cfg);
model.permutation = p;
end



function plot_model_outputs(model, Ylist, N, idx_i, idx_j, cfg, dayNames, outDir)
if ~exist(outDir,'dir'); mkdir(outDir); end
plot_objective_history(model, outDir, cfg);
plot_templates_clean(model, N, idx_i, idx_j, cfg, outDir);
plot_F_and_theta_diagnostics(model, cfg, outDir);

for d = 1:numel(model.Clist)
    C = model.Clist{d};
    B = model.Blist{d};
    Y = Ylist{d};
    dayTag = sanitize_name(dayNames{d});
    plot_coefficients_time(C, cfg, dayNames{d}, fullfile(outDir, sprintf('coefficients_%s.png', dayTag)));
    plot_learnedB_rollout_time(C, model.F, B, cfg, dayNames{d}, fullfile(outDir, sprintf('C_time_discovered_1step_Brollout_%s.png', dayTag)));
    plot_autonomous_only_rollout(C, model.F, B, cfg, dayNames{d}, fullfile(outDir, sprintf('C_time_autonomous_only_%s.png', dayTag)));
    plot_C_pairwise_projection(C, model.F, B, cfg, dayNames{d}, fullfile(outDir, sprintf('C_pairwise_projection_%s.png', dayTag)));
    plot_C_pca_projection(C, model.F, B, cfg, dayNames{d}, fullfile(outDir, sprintf('C_PCA12_projection_%s.png', dayTag)));
    plot_forcing_fraction_time(C, model.F, B, cfg, dayNames{d}, fullfile(outDir, sprintf('forcing_fraction_%s.png', dayTag)));
    plot_B_decomposition(C, model.F, B, cfg, dayNames{d}, fullfile(outDir, sprintf('B_decomposition_%s.png', dayTag)));
    plot_B_only(B, cfg, dayNames{d}, fullfile(outDir, sprintf('learned_B_%s.png', dayTag)));
    plot_true_vs_reconstructed_slices(Y, model.A, C, N, idx_i, idx_j, cfg, dayNames{d}, fullfile(outDir, sprintf('true_vs_pred_adjacencies_%s.png', dayTag)));
    if isfield(cfg,'plotSoftThresholdPrediction') && cfg.plotSoftThresholdPrediction
        plot_true_vs_reconstructed_soft_slices(Y, model.A, C, N, idx_i, idx_j, cfg, dayNames{d}, fullfile(outDir, sprintf('true_vs_pred_softsupport_%s.png', dayTag)));
    end
    if isfield(cfg,'plotTopKPredictedSupport') && cfg.plotTopKPredictedSupport
        plot_true_vs_reconstructed_topk_slices(Y, model.A, C, N, idx_i, idx_j, cfg, dayNames{d}, fullfile(outDir, sprintf('true_vs_pred_topKsupport_%s.png', dayTag)));
    end
    if isfield(cfg,'plotMultiStepLocalDiagnostics') && cfg.plotMultiStepLocalDiagnostics
        plot_multistep_local_prediction_error(C, model.F, B, cfg, dayNames{d}, fullfile(outDir, sprintf('multistep_local_errors_%s.png', dayTag)));
    end
end
write_diagnostics_text(model, Ylist, N, idx_i, idx_j, cfg, dayNames, outDir);
end


function plot_objective_history(model, outDir, cfg)
fig = figure('Visible','off','Color','w','Position',[100 100 1350 520]);
tiledlayout(1,2,'TileSpacing','compact','Padding','compact');
nexttile;
plot(0:numel(model.hist.obj)-1, model.hist.obj, 'LineWidth', 2.5);
grid on; box on;
xlabel('outer iteration'); ylabel('objective'); title('Total objective');
set(gca,'FontSize',12,'LineWidth',1);

nexttile;
semilogy(0:numel(model.hist.rec)-1, model.hist.rec + eps, 'LineWidth', 2.0); hold on;
semilogy(0:numel(model.hist.spec)-1, model.hist.spec + eps, 'LineWidth', 2.0);
semilogy(0:numel(model.hist.overlap)-1, model.hist.overlap + eps, 'LineWidth', 2.0);
semilogy(0:numel(model.hist.dyn)-1, model.hist.dyn + eps, 'LineWidth', 2.0);
semilogy(0:numel(model.hist.smoothC)-1, model.hist.smoothC + eps, 'LineWidth', 2.0);
semilogy(0:numel(model.hist.cRidge)-1, model.hist.cRidge + eps, 'LineWidth', 2.0);
semilogy(0:numel(model.hist.fRidge)-1, model.hist.fRidge + eps, 'LineWidth', 2.0);
semilogy(0:numel(model.hist.bRidge)-1, model.hist.bRidge + eps, 'LineWidth', 2.0);
semilogy(0:numel(model.hist.bSmooth)-1, model.hist.bSmooth + eps, 'LineWidth', 2.0);
grid on; box on;
xlabel('outer iteration'); ylabel('term value'); title('Objective terms');
legend({'rec','spectral','overlap','dyn','smoothC','C ridge','F ridge','B ridge','B smooth'}, 'Location','best');
set(gca,'FontSize',12,'LineWidth',1);
save_figure(fig, fullfile(outDir, 'objective_history_clean.png'), cfg);
end



function plot_templates_clean(model, N, idx_i, idx_j, cfg, outDir)
R = cfg.R;
cm = get_graph_colormap(cfg, 256);
ord = get_sector_order_for_plot(N, cfg);
fig = figure('Visible','off','Color','w','Position',[80 80 max(1200,260*R) 540]);
tiledlayout(1,R,'TileSpacing','compact','Padding','compact');
for r = 1:R
    Mr = vec_to_symmat(model.A(:,r), N, idx_i, idx_j);
    Mr = Mr(ord, ord);
    pos = Mr(Mr>0);
    if isempty(pos)
        vmax = 1;
    else
        vmax = prctile(pos, cfg.templatePercentileForCaxis);
        vmax = max(vmax, max(pos)*0.2);
    end
    nexttile;
    imagesc(Mr); axis image;
    colormap(gca, cm); caxis([0 vmax]);
    draw_sector_guides(gca, cfg, N);
    cb = colorbar; cb.Label.String = 'edge weight';
    title(sprintf('Template A_%d', r), 'FontWeight','bold');
    xlabel('sector-sorted node j'); ylabel('sector-sorted node i');
    set(gca,'FontSize',11,'LineWidth',1);
end
sgtitle(sprintf('%s | learned latent templates | sector-sorted', strrep(model.runName,'_','\_')), 'FontWeight','bold');
save_figure(fig, fullfile(outDir, 'learned_templates_sectorblue.png'), cfg);
end



function plot_coefficients_time(C, cfg, dayName, savePath)
T = size(C,1); R = size(C,2);
x = get_time_axis(T,cfg);
fig = figure('Visible','off','Color','w','Position',[80 80 1100 380]);
hold on;
for r = 1:R
    cr = C(:,r);
    cr = cr / max(max(cr), cfg.eps);
    plot(x, cr, 'LineWidth', 2.8);
end
grid on; box on;
xlabel('snapshot'); ylabel('normalized coefficient');
title(sprintf('%s discovered coefficients C', dayName), 'Interpreter','none','FontWeight','bold');
legend(arrayfun(@(r)sprintf('c_%d discovered',r), 1:R, 'UniformOutput', false), 'Location','best');
format_time_axis(gca, T, cfg);
set(gca,'FontSize',13,'LineWidth',1);
save_figure(fig, savePath, cfg);
end


function plot_learnedB_rollout_time(C, F, B, cfg, dayName, savePath)
T = size(C,1); R = size(C,2);
Croll = rollout_C_learnedB(C(1,:), F, B, T);
C1pred = NaN(T,R);
if T >= 2
    C1pred(2:T,:) = C(1:T-1,:)*F + B;
end
scale = max(abs([C(:); Croll(:); C1pred(isfinite(C1pred)); cfg.eps]));
x = get_time_axis(T,cfg);
fig = figure('Visible','off','Color','w','Position',[80 80 1200 320*R]);
tiledlayout(R,1,'TileSpacing','compact','Padding','compact');
for r = 1:R
    nexttile; hold on;
    plot(x, C(:,r)/scale, '-', 'LineWidth', 2.8);
    plot(x, Croll(:,r)/scale, '--', 'LineWidth', 2.4);
    plot(x, C1pred(:,r)/scale, ':', 'LineWidth', 2.6);
    grid on; box on;
    ylabel(sprintf('c_%d / common |max|', r));
    title(sprintf('%s component %d: discovered, full B-rollout, one-step B prediction', dayName, r), 'Interpreter','none','FontWeight','bold');
    if r == 1
        legend({'discovered C','full rollout from c_1 using B(t)','one-step C_t F + B_t'}, 'Location','best');
    end
    format_time_axis(gca, T, cfg);
    set(gca,'FontSize',11,'LineWidth',1);
end
xlabel('snapshot');
save_figure(fig, savePath, cfg);
end


function plot_C_pairwise_projection(C, F, B, cfg, dayName, savePath)
R = size(C,2);
if R < 2; return; end
T = size(C,1);
Croll = rollout_C_learnedB(C(1,:), F, B, T);
C1pred = NaN(T,R);
if T >= 2
    C1pred(2:T,:) = C(1:T-1,:)*F + B;
end

pairs = nchoosek(1:R,2);
P = size(pairs,1);
ncols = min(3, P);
nrows = ceil(P/ncols);
fig = figure('Visible','off','Color','w','Position',[60 60 430*ncols 390*nrows]);
tiledlayout(nrows,ncols,'TileSpacing','compact','Padding','compact');
for pp = 1:P
    i = pairs(pp,1); j = pairs(pp,2);
    nexttile; hold on;
    plot(C(:,i), C(:,j), '-o', 'LineWidth', 2.0, 'MarkerSize', 3);
    plot(Croll(:,i), Croll(:,j), '--s', 'LineWidth', 1.7, 'MarkerSize', 3);
    plot(C1pred(:,i), C1pred(:,j), ':^', 'LineWidth', 1.7, 'MarkerSize', 3);
    scatter(C(1,i), C(1,j), 60, 'filled', 'Marker','o');
    scatter(C(end,i), C(end,j), 60, 'filled', 'Marker','d');
    grid on; box on;
    xlabel(sprintf('c_%d',i)); ylabel(sprintf('c_%d',j));
    title(sprintf('C pair (%d,%d)', i, j), 'FontWeight','bold');
    if pp == 1
        legend({'discovered C','full B-rollout','one-step B-forced','start','end'}, 'Location','best');
    end
    set(gca,'FontSize',10,'LineWidth',1);
end
sgtitle(sprintf('%s pairwise latent coefficient projections', dayName), 'Interpreter','none','FontWeight','bold');
save_figure(fig, savePath, cfg);
end



function plot_C_pca_projection(C, F, B, cfg, dayName, savePath)
R = size(C,2);
if R < 2; return; end
T = size(C,1);
Croll = rollout_C_learnedB(C(1,:), F, B, T);
C1pred = NaN(T,R);
if T >= 2
    C1pred(2:T,:) = C(1:T-1,:)*F + B;
end

Xall = [C; Croll; C1pred(isfinite(C1pred(:,1)),:)];
mu = mean(Xall,1);
Xc = Xall - mu;
[~,~,V] = svd(Xc, 'econ');
if size(V,2) < 2
    return;
end
P = V(:,1:2);
Zc = (C - mu)*P;
Zr = (Croll - mu)*P;
Zp = (C1pred - mu)*P;

fig = figure('Visible','off','Color','w','Position',[80 80 760 660]);
plot(Zc(:,1), Zc(:,2), '-o', 'LineWidth', 2.4, 'MarkerSize', 4); hold on;
plot(Zr(:,1), Zr(:,2), '--s', 'LineWidth', 2.0, 'MarkerSize', 4);
plot(Zp(:,1), Zp(:,2), ':^', 'LineWidth', 2.0, 'MarkerSize', 4);
scatter(Zc(1,1), Zc(1,2), 90, 'filled', 'Marker','o');
scatter(Zc(end,1), Zc(end,2), 90, 'filled', 'Marker','d');
scatter(Zr(end,1), Zr(end,2), 90, 'filled', 'Marker','s');
grid on; box on;
xlabel('PC 1 of coefficient trajectory'); ylabel('PC 2 of coefficient trajectory');
title(sprintf('%s PCA(1,2) projection: discovered C vs learned-B rollout', dayName), 'Interpreter','none','FontWeight','bold');
legend({'discovered C path','full rollout from c_1 using B(t)','one-step B-forced points','discovered start','discovered end','rollout end'}, 'Location','best');
set(gca,'FontSize',12,'LineWidth',1);
save_figure(fig, savePath, cfg);
end



function plot_forcing_fraction_time(C, F, B, cfg, dayName, savePath)
if size(C,1) < 2 || isempty(B); return; end
Tminus = size(C,1)-1;
autoPart = C(1:end-1,:)*F;
frac = zeros(Tminus,1);
for t = 1:Tminus
    frac(t) = norm(B(t,:),2) / max(norm(autoPart(t,:),2) + norm(B(t,:),2), cfg.eps);
end
x = transition_time_axis(Tminus,cfg);
fig = figure('Visible','off','Color','w','Position',[80 80 900 640]);
plot(x, frac, 'LineWidth', 2.4);
grid on; box on;
xlabel('transition snapshot'); ylabel('||B_t||/(||c_tF||+||B_t||)');
title(sprintf('%s forcing fraction over time', dayName), 'Interpreter','none','FontWeight','bold');
format_time_axis(gca, Tminus+1, cfg);
set(gca,'FontSize',13,'LineWidth',1);
save_figure(fig, savePath, cfg);
end



function plot_C_phase_learnedB(C, F, B, cfg, dayName, savePath)
% Backward-compatible wrapper. For R>2, pairwise projections are generated.
plot_C_pairwise_projection(C, F, B, cfg, dayName, savePath);
end


function plot_B_decomposition(C, F, B, cfg, dayName, savePath)
if size(C,1) < 2; return; end
Cm = C(1:end-1,:);
Cp = C(2:end,:);
autoPart = Cm*F;
forcePart = B;
fullPred = autoPart + forcePart;
Tminus = size(Cm,1);
x = transition_time_axis(Tminus,cfg);
R = size(C,2);
scale = max(abs([Cp(:); autoPart(:); forcePart(:); fullPred(:); cfg.eps]));
fig = figure('Visible','off','Color','w','Position',[80 80 1250 330*R]);
tiledlayout(R,1,'TileSpacing','compact','Padding','compact');
for r = 1:R
    nexttile; hold on;
    plot(x, Cp(:,r)/scale, '-', 'LineWidth', 2.5);
    plot(x, autoPart(:,r)/scale, '--', 'LineWidth', 2.2);
    plot(x, forcePart(:,r)/scale, ':', 'LineWidth', 2.5);
    plot(x, fullPred(:,r)/scale, '-.', 'LineWidth', 2.2);
    grid on; box on;
    ylabel(sprintf('mode %d / scale', r));
    title(sprintf('%s mode %d transition decomposition', dayName, r), 'Interpreter','none','FontWeight','bold');
    if r == 1
        legend({'target C_{t+1}','auto part C_t F','learned forcing B_t','sum C_tF+B_t'}, 'Location','best');
    end
    format_time_axis(gca, Tminus+1, cfg);
    set(gca,'FontSize',11,'LineWidth',1);
end
xlabel('transition snapshot');
save_figure(fig, savePath, cfg);
end


function plot_B_only(B, cfg, dayName, savePath)
if isempty(B); return; end
n = size(B,1); R = size(B,2);
x = transition_time_axis(n,cfg);
fig = figure('Visible','off','Color','w','Position',[80 80 1100 380]);
hold on;
for r = 1:R
    plot(x, B(:,r), 'LineWidth', 2.6);
end
grid on; box on;
xlabel('transition snapshot'); ylabel('B forcing value');
title(sprintf('%s learned external forcing B(t,:)', dayName), 'Interpreter','none','FontWeight','bold');
legend(arrayfun(@(r)sprintf('B(:,%d)', r), 1:R, 'UniformOutput', false), 'Location','best');
format_time_axis(gca, n+1, cfg);
set(gca,'FontSize',12,'LineWidth',1);
save_figure(fig, savePath, cfg);
end


function Croll = rollout_C_learnedB(c0, F, B, T)
R = numel(c0);
Croll = zeros(T,R);
Croll(1,:) = c0(:).';
for t = 1:T-1
    if isempty(B)
        force = zeros(1,R);
    else
        force = B(t,:);
    end
    Croll(t+1,:) = Croll(t,:)*F + force;
end
end



function plot_true_vs_reconstructed_slices(Y, A, C, N, idx_i, idx_j, cfg, dayName, savePath)
T = size(Y,2);
Yhat = max(A*C.', 0);
sel = unique(round(linspace(1,T,min(6,T))));
K = numel(sel);
cm = get_graph_colormap(cfg, 256);
ord = get_sector_order_for_plot(N, cfg);
vals = [Y(:,sel); Yhat(:,sel)];
pos = vals(vals>0);
if isempty(pos)
    vmax = 1;
else
    vmax = prctile(pos, cfg.adjPercentileForCaxis);
    vmax = max(vmax, max(pos)*0.1);
end
fig = figure('Visible','off','Color','w','Position',[40 40 265*K 620]);
tiledlayout(2,K,'TileSpacing','compact','Padding','compact');
for kk = 1:K
    t = sel(kk);
    Mt = vec_to_symmat(Y(:,t), N, idx_i, idx_j);
    Mt = Mt(ord, ord);
    nexttile;
    imagesc(Mt); axis image off;
    colormap(gca, cm); caxis([0 vmax]);
    draw_sector_guides(gca, cfg, N);
    title(sprintf('obs t=%d\n%s', t, time_label(t,T,cfg)), 'FontSize',10);
end
for kk = 1:K
    t = sel(kk);
    Mp = vec_to_symmat(Yhat(:,t), N, idx_i, idx_j);
    Mp = Mp(ord, ord);
    nexttile;
    imagesc(Mp); axis image off;
    colormap(gca, cm); caxis([0 vmax]);
    draw_sector_guides(gca, cfg, N);
    title(sprintf('A c_t pred\nt=%d', t), 'FontSize',10);
end
cb = colorbar;
cb.Layout.Tile = 'east';
cb.Label.String = 'edge weight';
sgtitle(sprintf('%s observed adjacency vs A c_t reconstruction | sector-sorted | blue/parula scale', dayName), 'Interpreter','none','FontWeight','bold');
save_figure(fig, savePath, cfg);
end




function plot_true_vs_reconstructed_soft_slices(Y, A, C, N, idx_i, idx_j, cfg, dayName, savePath)
% Softer diagnostic than same-density top-K.  It keeps prediction entries
% that are either above a relative fraction of the snapshot maximum or above
% a positive-value quantile. This is only for visualization; training still
% uses the raw continuous AC' reconstruction.
T = size(Y,2);
Yhat = max(A*C.', 0);
sel = unique(round(linspace(1,T,min(6,T))));
K = numel(sel);
cm = get_graph_colormap(cfg, 256);
ord = get_sector_order_for_plot(N, cfg);
vals = [Y(:,sel); Yhat(:,sel)];
pos = vals(vals>0);
if isempty(pos)
    vmax = 1;
else
    vmax = prctile(pos, cfg.adjPercentileForCaxis);
    vmax = max(vmax, max(pos)*0.1);
end
relThr = cfg.softThresholdRel;
qThr = cfg.softThresholdQuantile;
fig = figure('Visible','off','Color','w','Position',[40 40 265*K 620]);
tiledlayout(2,K,'TileSpacing','compact','Padding','compact');
for kk = 1:K
    t = sel(kk);
    Mt = vec_to_symmat(Y(:,t), N, idx_i, idx_j);
    Mt = Mt(ord, ord);
    nexttile;
    imagesc(Mt); axis image off;
    colormap(gca, cm); caxis([0 vmax]);
    draw_sector_guides(gca, cfg, N);
    title(sprintf('obs\nt=%d', t), 'FontSize',10);
end
for kk = 1:K
    t = sel(kk);
    yh = Yhat(:,t);
    posh = yh(yh > cfg.zeroTol);
    if isempty(posh)
        thr = inf;
    else
        thr = min(relThr*max(posh), quantile(posh, qThr));
    end
    yh_soft = yh;
    yh_soft(yh_soft < thr) = 0;
    Mp = vec_to_symmat(yh_soft, N, idx_i, idx_j);
    Mp = Mp(ord, ord);
    nexttile;
    imagesc(Mp); axis image off;
    colormap(gca, cm); caxis([0 vmax]);
    draw_sector_guides(gca, cfg, N);
    title(sprintf('soft pred\nt=%d', t), 'FontSize',10);
end
cb = colorbar;
cb.Layout.Tile = 'east';
cb.Label.String = 'edge weight';
sgtitle(sprintf('%s observed adjacency vs soft-thresholded A c_t prediction | sector-sorted', dayName), 'Interpreter','none','FontWeight','bold');
save_figure(fig, savePath, cfg);
end



function plot_multistep_local_prediction_error(C, F, B, cfg, dayName, savePath)
% Plots local k-step prediction errors used by the multi-horizon objective.
% Unlike full rollout, each horizon starts from the learned C_t at every t.
T = size(C,1);
if T < 3 || isempty(cfg.dynHorizons); return; end
ks = cfg.dynHorizons(:).';
valid = ks < T;
ks = ks(valid);
if isempty(ks); return; end
medErr = nan(numel(ks),1);
meanErr = nan(numel(ks),1);
for ii = 1:numel(ks)
    k = ks(ii);
    E = multistep_residual(C, F, B, k);
    target = C(1+k:T,:);
    rowErr = sqrt(sum(E.^2,2)) ./ max(sqrt(sum(target.^2,2)), cfg.eps);
    medErr(ii) = median(rowErr,'omitnan');
    meanErr(ii) = mean(rowErr,'omitnan');
end
fig = figure('Visible','off','Color','w','Position',[80 80 820 420]);
plot(ks, medErr, '-o', 'LineWidth', 2.5, 'MarkerSize', 7); hold on;
plot(ks, meanErr, '--s', 'LineWidth', 2.2, 'MarkerSize', 7);
grid on; box on;
xlabel('local rollout horizon k');
ylabel('relative local k-step error');
title(sprintf('%s local multi-step prediction error: C_t -> C_{t+k}', dayName), 'Interpreter','none','FontWeight','bold');
legend({'median over starting times','mean over starting times'}, 'Location','best');
set(gca,'FontSize',12,'LineWidth',1);
save_figure(fig, savePath, cfg);
end



function plot_true_vs_reconstructed_topk_slices(Y, A, C, N, idx_i, idx_j, cfg, dayName, savePath)
% Diagnostic only: threshold the continuous prediction at the SAME number
% of nonzero edges as the observed 01_baseline_abs graph at each snapshot.
% This does not change training; it checks whether AC' ranks the right edges.
T = size(Y,2);
Yhat = max(A*C.', 0);
sel = unique(round(linspace(1,T,min(6,T))));
K = numel(sel);
cm = get_graph_colormap(cfg, 256);
ord = get_sector_order_for_plot(N, cfg);
vals = Y(:,sel);
pos = vals(vals>0);
if isempty(pos)
    vmax = 1;
else
    vmax = prctile(pos, cfg.adjPercentileForCaxis);
    vmax = max(vmax, max(pos)*0.1);
end
fig = figure('Visible','off','Color','w','Position',[40 40 265*K 620]);
tiledlayout(2,K,'TileSpacing','compact','Padding','compact');
for kk = 1:K
    t = sel(kk);
    Mt = vec_to_symmat(Y(:,t), N, idx_i, idx_j);
    Mt = Mt(ord, ord);
    nexttile;
    imagesc(Mt); axis image off;
    colormap(gca, cm); caxis([0 vmax]);
    draw_sector_guides(gca, cfg, N);
    title(sprintf('obs support\nt=%d', t), 'FontSize',10);
end
for kk = 1:K
    t = sel(kk);
    Kobs = nnz(Y(:,t) > cfg.zeroTol);
    yh = keep_top_k_vector(Yhat(:,t), Kobs);
    Mp = vec_to_symmat(yh, N, idx_i, idx_j);
    Mp = Mp(ord, ord);
    nexttile;
    imagesc(Mp); axis image off;
    colormap(gca, cm); caxis([0 vmax]);
    draw_sector_guides(gca, cfg, N);
    title(sprintf('pred top-%d edges\nt=%d', Kobs, t), 'FontSize',10);
end
cb = colorbar;
cb.Layout.Tile = 'east';
cb.Label.String = 'edge weight';
sgtitle(sprintf('%s observed support vs thresholded A c_t prediction | same density | sector-sorted', dayName), 'Interpreter','none','FontWeight','bold');
save_figure(fig, savePath, cfg);
end



function vtop = keep_top_k_vector(v, K)
v = max(v(:), 0);
vtop = zeros(size(v));
if K <= 0 || isempty(v); return; end
K = min(K, numel(v));
[~,ord] = sort(v, 'descend');
keep = ord(1:K);
vtop(keep) = v(keep);
end



function ord = get_sector_order_for_plot(N, cfg)
ord = (1:N).';
try
    if isfield(cfg,'financeMeta') && isfield(cfg.financeMeta,'sectorOrder') && numel(cfg.financeMeta.sectorOrder)==N
        ord = double(cfg.financeMeta.sectorOrder(:));
    end
catch
    ord = (1:N).';
end
end



function cm = get_graph_colormap(cfg, n)
if nargin < 2; n = 256; end
name = 'parula';
try
    if isfield(cfg,'adjColormapName'); name = cfg.adjColormapName; end
catch
end
switch lower(name)
    case 'parula'
        cm = parula(n);
    case 'turbo'
        cm = turbo(n);
    case 'hot'
        cm = hot(n);
    otherwise
        cm = parula(n);
end
end



function draw_sector_guides(ax, cfg, N)
% Draw sector boundaries on sector-sorted axes. This keeps the plot close to
% the blue preprocessing figures while avoiding fragile nested strip axes.
try
    if isfield(cfg,'drawSectorBoundaries') && ~cfg.drawSectorBoundaries
        return;
    end
    if ~(isfield(cfg,'financeMeta') && isfield(cfg.financeMeta,'sectorBoundaries'))
        return;
    end
    bounds = cfg.financeMeta.sectorBoundaries;
    if isempty(bounds); return; end
    %axes(ax); %#ok<LAXES>
    hold(ax, 'on');
    for b = reshape(bounds,1,[])
        plot(ax, [b b], [0.5 N+0.5], 'k-', 'LineWidth', 0.6);
        plot(ax, [0.5 N+0.5], [b b], 'k-', 'LineWidth', 0.6);
    end
    xlim(ax, [0.5 N+0.5]); ylim(ax, [0.5 N+0.5]);
    if isfield(cfg,'drawSectorTicks') && cfg.drawSectorTicks && isfield(cfg.financeMeta,'sectorBlockMid')
        mids = cfg.financeMeta.sectorBlockMid;
        labels = short_sector_labels(cfg.financeMeta.sectorNames);
        set(ax, 'XTick', mids, 'YTick', mids, 'XTickLabel', labels, 'YTickLabel', labels);
        xtickangle(ax, 45);
    end
catch ME
    warning('Could not draw sector guides: %s', ME.message);
end
end



function plot_F_and_theta_diagnostics(model, cfg, outDir)
F = model.F;
R = size(F,1);
dt = cfg.dtHoursForTheta;
[eigF, Theta, eigTheta] = compute_theta_from_F(F, dt);

fig = figure('Visible','off','Color','w','Position',[80 80 1180 430]);
tiledlayout(1,3,'TileSpacing','compact','Padding','compact');
nexttile;
imagesc(F); axis image; colorbar;
title('Learned F'); xlabel('to mode'); ylabel('from mode');
set(gca,'XTick',1:R,'YTick',1:R,'FontSize',12,'LineWidth',1);

nexttile;
plot_unit_circle(); hold on;
scatter(real(eigF), imag(eigF), 90, 'x', 'LineWidth', 2.8);
grid on; axis equal; box on;
xlabel('Real'); ylabel('Imag'); title(sprintf('Eigenvalues of F, rho=%.3g', max(abs(eigF))));

nexttile;
if all(isfinite(Theta(:)))
    imagesc(real(Theta)); axis image; colorbar;
    title('Real(Theta)=Real(logm(F)/dt)'); xlabel('to mode'); ylabel('from mode');
    set(gca,'XTick',1:R,'YTick',1:R,'FontSize',12,'LineWidth',1);
else
    text(0.1,0.5,'Theta unavailable','FontSize',14); axis off;
end
sgtitle('Progressor diagnostics: F and continuous generator', 'FontWeight','bold');
save_figure(fig, fullfile(outDir, 'F_theta_diagnostics.png'), cfg);

fig = figure('Visible','off','Color','w','Position',[80 80 560 450]);
scatter(real(eigTheta), imag(eigTheta), 90, 'x', 'LineWidth', 2.8); hold on;
yline(0,'--'); xline(0,'--'); grid on; box on;
xlabel('Real'); ylabel('Imag'); title('Eigenvalues of Theta = logm(F)/dt');
set(gca,'FontSize',12,'LineWidth',1);
save_figure(fig, fullfile(outDir, 'theta_eigenvalues.png'), cfg);
end



function [eigF, Theta, eigTheta] = compute_theta_from_F(F, dt)
eigF = eig(F);
try
    Theta = logm(F)/dt;
    eigTheta = eig(Theta);
catch
    Theta = NaN(size(F));
    eigTheta = NaN(size(eigF));
end
end



function plot_unit_circle()
th = linspace(0,2*pi,400);
plot(cos(th), sin(th), 'k--', 'LineWidth', 1.0);
xline(0,'k:'); yline(0,'k:');
end



function write_diagnostics_text(model, Ylist, N, idx_i, idx_j, cfg, dayNames, outDir) %#ok<INUSD>
F = model.F;
[eigF, Theta, eigTheta] = compute_theta_from_F(F, cfg.dtHoursForTheta);
metrics = compute_all_metrics(model, Ylist, cfg);

fid = fopen(fullfile(outDir, 'diagnostics.txt'), 'w');
fprintf(fid, 'Run: %s\n', model.runName);
fprintf(fid, 'Model type: %s\n', cfg.modelType);
fprintf(fid, 'Experiment: %s\n\n', model.experimentName);

fprintf(fid, 'Hyperparameters:\n');
fprintf(fid, '  R            %d\n', cfg.R);
fprintf(fid, '  lambdaStar   %.12e\n', cfg.lambdaStar);
fprintf(fid, '  beta         %.12e\n', cfg.beta);
fprintf(fid, '  nu1          %.12e\n', cfg.nu);
fprintf(fid, '  dynHorizons  %s\n', mat2str(cfg.dynHorizons));
fprintf(fid, '  dynWeights   %s\n', mat2str(cfg.dynWeights));
fprintf(fid, '  fullRolloutWeight %.12e\n', cfg.fullRolloutWeight);
fprintf(fid, '  muSmoothC    %.12e\n', cfg.muSmoothC);
fprintf(fid, '  rhoC         %.12e\n', cfg.rhoC);
fprintf(fid, '  etaF         %.12e\n', cfg.etaF);
fprintf(fid, '  lambdaF      %.12e\n', cfg.lambdaF);
fprintf(fid, '  lambdaB      %.12e\n', cfg.lambdaB);
fprintf(fid, '  muSmoothB    %.12e\n', cfg.muSmoothB);
fprintf(fid, '  mA           %.12e\n', cfg.mA);
fprintf(fid, '  uA           %.12e\n\n', cfg.uA);

fprintf(fid, 'Final objective: %.12e\n', model.finalObj);
fprintf(fid, 'Objective terms:\n');
fprintf(fid, '  rec       %.12e\n', model.finalTerms.rec);
fprintf(fid, '  spectral  %.12e\n', model.finalTerms.spec);
fprintf(fid, '  overlap   %.12e\n', model.finalTerms.overlap);
fprintf(fid, '  dyn       %.12e\n', model.finalTerms.dyn);
fprintf(fid, '  smoothC   %.12e\n', model.finalTerms.smoothC);
fprintf(fid, '  cRidge    %.12e\n', model.finalTerms.cRidge);
fprintf(fid, '  fRidge    %.12e\n', model.finalTerms.fRidge);
fprintf(fid, '  bRidge    %.12e\n', model.finalTerms.bRidge);
fprintf(fid, '  bSmooth   %.12e\n\n', model.finalTerms.bSmooth);

fprintf(fid, 'Summary metrics:\n');
fprintf(fid, '  mean relative reconstruction error       %.12e\n', metrics.meanRecRel);
fprintf(fid, '  mean B-forced dynamics relative error    %.12e\n', metrics.meanDynFullRel);
fprintf(fid, '  mean autonomous-only dynamics error      %.12e\n', metrics.meanDynAutoOnlyRel);
fprintf(fid, '  mean full B-rollout relative error       %.12e\n', metrics.meanFullRolloutRel);
fprintf(fid, '  mean multi-horizon relative error       %.12e\n', metrics.meanMultiHorizonRel);
fprintf(fid, '  mean forcing fraction ||B||/(||CF||+||B||) %.12e\n', metrics.meanForcingFrac);
fprintf(fid, '  mean ||B||/||C_+||                       %.12e\n', metrics.meanBRelRms);
fprintf(fid, '  rho(F)                                  %.12e\n\n', metrics.rhoF);

fprintf(fid, 'F matrix:\n');
for i = 1:size(F,1)
    fprintf(fid, '  ');
    fprintf(fid, '% .8e ', F(i,:));
    fprintf(fid, '\n');
end
fprintf(fid, '\nEigenvalues of F:\n');
for i = 1:numel(eigF)
    fprintf(fid, '  % .8e %+.8ei |abs|=%.8e\n', real(eigF(i)), imag(eigF(i)), abs(eigF(i)));
end

fprintf(fid, '\nTheta = logm(F)/dt, dt=%.8f hours:\n', cfg.dtHoursForTheta);
if all(isfinite(Theta(:)))
    for i = 1:size(Theta,1)
        fprintf(fid, '  ');
        for j = 1:size(Theta,2)
            z = Theta(i,j);
            fprintf(fid, '% .8e%+.8ei ', real(z), imag(z));
        end
        fprintf(fid, '\n');
    end
    fprintf(fid, '\nEigenvalues of Theta:\n');
    for i = 1:numel(eigTheta)
        fprintf(fid, '  % .8e %+.8ei\n', real(eigTheta(i)), imag(eigTheta(i)));
    end
else
    fprintf(fid, '  Theta unavailable because logm(F) failed.\n');
end

fprintf(fid, '\nPer-day diagnostics:\n');
for d = 1:numel(Ylist)
    Y = Ylist{d}; C = model.Clist{d}; B = model.Blist{d}; T = size(C,1);
    recRel = norm(Y - model.A*C.', 'fro')/max(norm(Y,'fro'), eps);
    fprintf(fid, '\n%s:\n', dayNames{d});
    fprintf(fid, '  relative reconstruction error        %.8e\n', recRel);
    if T >= 2
        Cm = C(1:T-1,:); Cp = C(2:T,:);
        autoPart = Cm*F;
        dynB = norm(Cp - autoPart - B, 'fro')/max(norm(Cp,'fro'), eps);
        dynAuto = norm(Cp - autoPart, 'fro')/max(norm(Cp,'fro'), eps);
        forcingFrac = norm(B,'fro')/max(norm(autoPart,'fro')+norm(B,'fro'), eps);
        fprintf(fid, '  B-forced one-step dynamics error     %.8e\n', dynB);
        fprintf(fid, '  autonomous-only dynamics error       %.8e\n', dynAuto);
        fprintf(fid, '  forcing fraction                     %.8e\n', forcingFrac);
        fprintf(fid, '  B min/max                            %.8e / %.8e\n', min(B(:)), max(B(:)));
    end
    Croll = rollout_C_learnedB(C(1,:), F, B, T);
    rollRel = norm(Croll-C,'fro')/max(norm(C,'fro'), eps);
    fprintf(fid, '  full B-rollout rel error             %.8e\n', rollRel);
    fprintf(fid, '  discovered C min/max                 %.8e / %.8e\n', min(C(:)), max(C(:)));
    fprintf(fid, '  B-rollout C min/max                  %.8e / %.8e\n', min(Croll(:)), max(Croll(:)));
end

fprintf(fid, '\nTemplate masses/caps/spectral values:\n');
for r = 1:cfg.R
    ar = model.A(:,r);
    Mr = vec_to_symmat(ar, N, idx_i, idx_j);
    ev = eig((Mr+Mr.')/2);
    fprintf(fid, '  A_%d mass %.8f, min %.3e, max %.3e, nuclear %.8e, ranktol1e-8 %d\n', ...
        r, sum(ar), min(ar), max(ar), sum(abs(ev)), sum(abs(ev)>1e-8));
end
fclose(fid);
end



function write_summary_csv(path, rows)
fid = fopen(path, 'w');
fprintf(fid, 'experiment,R,runName,modelType,dynHorizons,dynWeights,fullRolloutWeight,lambdaStar,beta,nu,muSmoothC,rhoC,etaF,lambdaF,lambdaB,muSmoothB,mA,uA,meanRecRel,meanDynBRel,meanDynAutoRel,meanFullBRolloutRel,meanMultiHorizonRel,meanForcingFrac,meanBRelRms,rhoF,finalObj,rec,spectral,overlap,dyn,smoothC,cRidge,fRidge,bRidge,bSmooth\n');
for i = 1:size(rows,1)
    fprintf(fid, '%s,%d,%s,%s,"%s","%s",%.12e,%.12e,%.12e,%.12e,%.12e,%.12e,%.12e,%.12e,%.12e,%.12e,%.12e,%.12e,%.12e,%.12e,%.12e,%.12e,%.12e,%.12e,%.12e,%.12e,%.12e,%.12e,%.12e,%.12e,%.12e,%.12e,%.12e,%.12e,%.12e,%.12e\n', rows{i,:});
end
fclose(fid);
end


function m = nanmean_local(x)
x = x(:);
x = x(~isnan(x));
if isempty(x)
    m = NaN;
else
    m = mean(x);
end
end



function s = sanitize_name(s)
s = regexprep(s, '[^a-zA-Z0-9_\-]', '_');
end



function label = time_label(t,T,cfg)
if isfield(cfg,'snapshotLabels') && numel(cfg.snapshotLabels) >= T
    label = char(cfg.snapshotLabels(t));
else
    label = sprintf('m=%d', t);
end
end



function x = get_time_axis(T,cfg)
if isfield(cfg,'useSnapshotXAxis') && cfg.useSnapshotXAxis
    x = 1:T;
else
    x = linspace(cfg.startHour, cfg.endHour, T);
end
end



function x = transition_time_axis(n,cfg)
xfull = get_time_axis(n+1,cfg);
x = 0.5*(xfull(1:end-1)+xfull(2:end));
end



function format_time_axis(ax,T,cfg)
if nargin < 1 || isempty(ax); ax = gca; end
x = get_time_axis(T,cfg);
nt = min(8,T);
idx = unique(round(linspace(1,T,nt)));
set(ax,'XTick',x(idx));
if isfield(cfg,'snapshotLabels') && numel(cfg.snapshotLabels) >= T
    labs = string(cfg.snapshotLabels(idx));
    if numel(labs) > 0
        labs = shorten_labels(labs);
    end
    set(ax,'XTickLabel',cellstr(labs));
    xtickangle(ax,35);
else
    set(ax,'XTickLabel',cellstr("m=" + string(idx(:))));
end
end



function labs = shorten_labels(labs)
for i = 1:numel(labs)
    s = char(labs(i));
    if numel(s) > 12
        labs(i) = string(s(1:min(10,numel(s))));
    end
end
end


function cm = fire_white_colormap(n)
if nargin < 1; n = 256; end
anchors = [
    1.00 1.00 1.00
    1.00 0.95 0.55
    1.00 0.62 0.00
    0.95 0.05 0.00
    0.25 0.00 0.00
    0.00 0.00 0.00];
x = linspace(0,1,size(anchors,1));
xi = linspace(0,1,n);
cm = zeros(n,3);
for k = 1:3
    cm(:,k) = interp1(x, anchors(:,k), xi, 'linear');
end
end



function save_figure(fig, path, cfg)
set(groot,'DefaultFigureVisible','off');
set(0,'DefaultFigureVisible','off');
try
    exportgraphics(fig, path, 'Resolution', cfg.plotDPI);
catch
    print(fig, path, '-dpng', sprintf('-r%d', cfg.plotDPI));
end
try
    close(fig);
catch
end
drawnow;
close all hidden;
set(groot,'DefaultFigureVisible','off');
set(0,'DefaultFigureVisible','off');
end
