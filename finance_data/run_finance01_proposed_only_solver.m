function run_finance01_proposed_only_solver()
%RUN_FINANCE01_PROPOSED_ONLY_SOLVER
% Financial temporal graph solver using the 01_baseline_abs unsigned
% adjacency sequence. Proposed/DyLNC model only: no BTD baselines,
% no automatic BTD block-rank selection, and no Tensorlab dependency.
%
% This script keeps the same latent-template objective and BCD/inner-ADMM
% solver structure as the uploaded Primary School solver:
%
%   Reconstruction:      Y^(d) ~= A (C^(d))'
%   Learned forcing:     C_+^(d) ~= C_-^(d) F + B^(d)
%
% It uses the already-built unsigned financial adjacency sequence as Y.
% No new objective is introduced for finance; only the input data loader,
% R= sweep, multi-step diagnostics, soft-support plots, and extra R>2 trajectory plots are added.
%
% Expected use:
%   1) Put this script in/near the finance preprocessing output folder.
%   2) Set cfg.financePreprocessDir to the saved preprocessing folder if needed.
%   3) Run:
%      run_finance01_proposed_only_solver
%
% Primary data choice:
%   01_baseline_abs = rolling log-return Pearson correlation -> abs value
%   -> keep the target-density strongest connections, e.g. top-15% if generated with cfg.targetDensity=0.15.

clc; close all force;
set(groot,'DefaultFigureVisible','off');
set(0,'DefaultFigureVisible','off');
rng(23);

baseCfg = default_config();

% -------------------------------------------------------------------------
% Proposed-only run.
% This version removes the post-training BTD block-rank selection and BTD
% baseline training/evaluation. The DyLNC solver and its hyperparameters are
% otherwise kept unchanged.
% -------------------------------------------------------------------------
baseCfg.runBTDBaselines = false;

stamp = datestr(now, 'yyyymmdd_HHMMSS');
outBase = fullfile(pwd, ['finance_proposed_only_' stamp]);
if ~exist(outBase, 'dir'); mkdir(outBase); end

diaryFile = fullfile(outBase, 'run_log.txt');
diary(diaryFile);

fprintf('\n============================================================\n');
fprintf('FINANCE SAVED 01_BASELINE_ABS: PROPOSED-ONLY MULTISTEP DATA-DRIVEN SECTOR-BLUE SOLVER\n');
fprintf('============================================================\n');
fprintf('Output directory:\n  %s\n', outBase);


baseCfg.financeMatFile = resolve_finance01_saved_mat(baseCfg);
fprintf('Finance adjacency MAT, forced from saved preprocessing directory:\n  %s\n', baseCfg.financeMatFile);

[Yfin, N, idx_i, idx_j, financeMeta] = load_saved_finance01_edge_sequence(baseCfg.financeMatFile);
E = size(Yfin,1);
T = size(Yfin,2);

baseCfg.financeMeta = financeMeta;
baseCfg.snapshotLabels = financeMeta.snapshotLabels;
baseCfg.startHour = 1;
baseCfg.endHour = T;
baseCfg.useSnapshotXAxis = true;

fprintf('\nLoaded finance sequence:\n');
fprintf('  N=%d nodes, E=%d upper-triangular edges, T=%d snapshots\n', N, E, T);
fprintf('  Y range=[%.6g, %.6g], mean mass=%.6g, median mass=%.6g\n', ...
    min(Yfin(:)), max(Yfin(:)), mean(sum(Yfin,1)), median(sum(Yfin,1)));
fprintf('  nonzero density mean=%.6g\n', mean(sum(Yfin>baseCfg.zeroTol,1)/E));

pre = preanalyze_data({Yfin}, baseCfg);
write_preanalysis(fullfile(outBase, 'finance01_data_preanalysis.txt'), pre, baseCfg);
plot_data_preanalysis({Yfin}, baseCfg, fullfile(outBase, 'finance01_mass_preanalysis.png'));
plot_finance_sector_legend(financeMeta, fullfile(outBase, 'finance01_sector_legend.png'), baseCfg);

if strcmpi(baseCfg.templateScaleMode, 'data_driven')
    baseCfg.mA = pre.suggested_mA;
    baseCfg.uA = pre.suggested_uA;
    fprintf('Using data-driven template feasibility: mA=%.6g, uA=%.6g\n', baseCfg.mA, baseCfg.uA);
else
    fprintf('Using fixed template feasibility: mA=%.6g, uA=%.6g\n', baseCfg.mA, baseCfg.uA);
    fprintf('Data-driven suggestions saved: suggested mA=%.6g, suggested uA=%.6g\n', pre.suggested_mA, pre.suggested_uA);
end

experiments = make_experiments(Yfin, baseCfg);
runList = make_run_list(baseCfg);

save(fullfile(outBase, 'loaded_finance01_edge_matrix_and_config.mat'), ...
    'Yfin', 'N', 'E', 'T', 'idx_i', 'idx_j', 'baseCfg', 'runList', 'pre', 'financeMeta', '-v7.3');

allModels = cell(numel(baseCfg.RList), numel(experiments), numel(runList));
summaryRows = {};

fprintf('\n=== Running finance experiments ===\n');
fprintf('R values: %s\n', mat2str(baseCfg.RList));
fprintf('Number of data cases: %d\n', numel(experiments));
fprintf('Number of hyperparameter configs per R/data case: %d\n', numel(runList));

for ir = 1:numel(baseCfg.RList)
    cfgR = baseCfg;
    cfgR.R = baseCfg.RList(ir);

    fprintf('\n############################################################\n');
    fprintf('Starting R=%d block\n', cfgR.R);
    fprintf('############################################################\n');

    for eidx = 1:numel(experiments)
        expRoot = fullfile(outBase, experiments(eidx).name, sprintf('R%d', cfgR.R));
        if ~exist(expRoot, 'dir'); mkdir(expRoot); end

        for ridx = 1:numel(runList)
            cfg = merge_config(cfgR, runList(ridx));
            cfg = finalize_ridge_weights(cfg, experiments(eidx).Ylist);

            runTag = sprintf('R%d_%02d_%s', cfg.R, ridx, sanitize_name(cfg.runName));
            runDir = fullfile(expRoot, runTag);
            if ~exist(runDir, 'dir'); mkdir(runDir); end

            fprintf('\n============================================================\n');
            fprintf('R block %d/%d: R=%d\n', ir, numel(baseCfg.RList), cfg.R);
            fprintf('Data case %d/%d: %s\n', eidx, numel(experiments), experiments(eidx).name);
            fprintf('Run %d/%d: %s\n', ridx, numel(runList), cfg.runName);
            fprintf('============================================================\n');
            fprintf('type=%s | lambdaStar=%.3g beta=%.3g nu1=%.3g muC=%.3g rhoC=%.3g\n', ...
                cfg.modelType, cfg.lambdaStar, cfg.beta, cfg.nu, cfg.muSmoothC, cfg.rhoC);
            fprintf('horizons=%s | weights=%s | fullWeight=%.3g\n', ...
                mat2str(cfg.dynHorizons), mat2str(cfg.dynWeights), cfg.fullRolloutWeight);
            fprintf('etaF=%.3g => lambdaF=%.3g | lambdaB=%.3g muB=%.3g | mA=%.3g uA=%.3g\n', ...
                cfg.etaF, cfg.lambdaF, cfg.lambdaB, cfg.muSmoothB, cfg.mA, cfg.uA);

            model = train_progression_model(experiments(eidx).Ylist, N, idx_i, idx_j, cfg, runTag, runDir);
            model = sort_components_by_coefficient_peak(model, experiments(eidx).Ylist, N, idx_i, idx_j, cfg);
            model.runName = cfg.runName;
            model.experimentName = experiments(eidx).name;
            model.cfgUsed = cfg;

            metrics = compute_all_metrics(model, experiments(eidx).Ylist, cfg);
            model.finalMetrics = metrics;

            save(fullfile(runDir, 'trained_model.mat'), 'model', 'cfg', 'metrics', 'financeMeta', '-v7.3');
            plot_model_outputs(model, experiments(eidx).Ylist, N, idx_i, idx_j, cfg, experiments(eidx).dayNames, runDir);
            close all force;
            set(groot,'DefaultFigureVisible','off');
            set(0,'DefaultFigureVisible','off');
            allModels{ir,eidx,ridx} = model;

            summaryRows(end+1,:) = { ... %#ok<AGROW>
                experiments(eidx).name, cfg.R, cfg.runName, cfg.modelType, mat2str(cfg.dynHorizons), mat2str(cfg.dynWeights), cfg.fullRolloutWeight, ...
                cfg.lambdaStar, cfg.beta, cfg.nu, cfg.muSmoothC, cfg.rhoC, cfg.etaF, cfg.lambdaF, cfg.lambdaB, cfg.muSmoothB, ...
                cfg.mA, cfg.uA, metrics.meanRecRel, metrics.meanDynFullRel, metrics.meanDynAutoOnlyRel, metrics.meanFullRolloutRel, metrics.meanMultiHorizonRel, ...
                metrics.meanForcingFrac, metrics.meanBRelRms, metrics.rhoF, model.finalObj, ...
                model.finalTerms.rec, model.finalTerms.spec, model.finalTerms.overlap, model.finalTerms.dyn, ...
                model.finalTerms.smoothC, model.finalTerms.cRidge, model.finalTerms.fRidge, ...
                model.finalTerms.bRidge, model.finalTerms.bSmooth};
        end
    end
end

write_summary_csv(fullfile(outBase, 'summary_all_runs.csv'), summaryRows);
save(fullfile(outBase, 'all_models_summary.mat'), 'allModels', 'baseCfg', 'runList', 'summaryRows', 'pre', 'financeMeta', '-v7.3');

fprintf('\nAll done. Results saved under:\n  %s\n', outBase);
close all force;
set(groot,'DefaultFigureVisible','off');
diary off;
end
function cfg = default_config()
% Latent dimension sweep.
cfg.R = 3;                 % overwritten by cfg.RList
cfg.RList = [4];       % focus on R=5,6,8 for finance

% ---------------------------------------------------------------------
% IMPORTANT DATA SETTING
% ---------------------------------------------------------------------
% This version does NOT recursively grab an arbitrary MAT file. It forces
% the solver to use the already saved preprocessing output:
%
%   finance_preprocessing_comparison_20260516_012500/01_baseline_abs/adjacency_sequence.mat
%
% If the folder is not under your current MATLAB folder, set this to the
% absolute path of finance_preprocessing_comparison_20260516_012500.
cfg.financePreprocessDir = 'finance_preprocessing_comparison_20260606_005315';   %replace it with your generated data 
cfg.financeMethodSubdir  = '01_baseline_abs';
cfg.financeMatFile      = '';  % leave empty; resolved from the two fields above
cfg.preferredMethodName = '01_baseline_abs';

% Keep the same solver/objective geometry.  The scale is fixed as in the
% successful primary-school runs; C absorbs finance scale differences.
cfg.templateScaleMode = 'data_driven'; % 'fixed' or 'data_driven'
cfg.mA = 1.0;
cfg.uA = 0.08;

% Data-driven template suggestion options, saved for reference even when
% cfg.templateScaleMode='fixed'.
cfg.dataDrivenTargetCoeffSum = 1.0;
cfg.dataDrivenCapQuantile = 0.995;
cfg.dataDrivenCapMultiplier = 1.5;
cfg.dataDrivenCapMinRatio = 0.01;
cfg.dataDrivenCapMaxRatio = 0.20;

% Defaults overwritten per run.
cfg.lambdaStar = 2e-2;  % do not make nuclear too strong for sparse finance graphs
cfg.beta       = 1e-1;  % stronger separation than old beta=0.05
cfg.nu         = 3.0e-1;
cfg.muSmoothC  = 1e-2;
cfg.rhoC       = 0.0;   % removed: no C-Frobenius ridge
cfg.etaF       = 5e-1;
cfg.lambdaF    = 1e-3;
cfg.lambdaB    = 5e-2;
cfg.muSmoothB  = 0.0;   % removed: no D2B smoothness

% Multi-horizon learned-B dynamics. These are intentionally slightly less
% aggressive than the previous FIN04. The old dynamics already tracked well;
% now we let reconstruction/template specialization breathe.
cfg.dynHorizons = [1 2 3 5 8 13];
cfg.dynWeights  = [0.30 0.22 0.16 0.10 0.06 0.03];
cfg.fullRolloutWeight = 0.010;

% F gradient steps are only used when horizons include k>1 or full rollout.
cfg.fStepsPerOuter = 14;
cfg.alphaFMax = 1.0;
cfg.alphaFMin = 1e-12;
cfg.fBacktrackMax = 45;

% Finance has one sequence by default.
cfg.experimentScope = 'finance_only';

% Optimization. More iterations because your objective was still descending.
cfg.maxOuter = 650;
cfg.minOuter = 400;
cfg.objRelTol = 5e-11;
cfg.printEvery = 1;

% NMF/initialization.
cfg.nmfIters = 650;
cfg.initCRefineIters = 450;
cfg.initEps = 1e-12;

% A-step / C-step. Same updates, just a little more work per outer loop.
cfg.aSweepsPerOuter = 2;
cfg.alphaAMax = 1.0;
cfg.alphaAMin = 1e-12;
cfg.aBacktrackMax = 18;

% Inner ADMM for spectral/nuclear + capped-simplex prox.
cfg.admmMaxIter = 100;
cfg.admmTol = 3e-5;
cfg.admmRhoScale = 1.0;

% Two-level descent safeguard for the A-template block.
% Level 1: finite-ADMM candidate must not increase the local A-prox
%          surrogate phi_a(a;v,alpha).
% Level 2: accepted template update must pass the existing full-objective
%          Armijo check.  These tolerances are only numerical guards.
cfg.enforceAProxSubproblemDecrease = true;
cfg.aProxSubproblemTol = 1e-12;
cfg.aFullObjectiveTol = 1e-12;

% C-step.
cfg.cStepsPerOuter = 4;
cfg.alphaCMax = 1.0;
cfg.alphaCMin = 1e-12;
cfg.cBacktrackMax = 36;

% Armijo.
cfg.armijoSigma = 1e-4;
cfg.backtrackTau = 0.5;

% Numerical constants.
cfg.eps = 1e-12;
cfg.zeroTol = 1e-12;

% Time settings for plots. Finance uses snapshot index by default.
cfg.useSnapshotXAxis = true;
cfg.snapshotLabels = strings(0,1);
cfg.startHour = 1;
cfg.endHour = 95;
cfg.dtHoursForTheta = 1.0; % one graph step; change if you want real trading-day units.

% Plotting: use blue/green/yellow style like the preprocessing figures.
cfg.templatePercentileForCaxis = 99.7;
cfg.adjPercentileForCaxis = 99.5;
cfg.plotDPI = 220;
cfg.adjColormapName = 'parula';
cfg.drawSectorBoundaries = true;
cfg.drawSectorTicks = false;   % labels can clutter; sector strips are saved separately
cfg.plotTopKPredictedSupport = false;
cfg.plotSoftThresholdPrediction = true;
cfg.softThresholdRel = 0.1;  %0.015         % keep pred edges above 6% of snapshot max
cfg.softThresholdQuantile = 0.85; % 0.55     % also keep values above 75th percentile of positive preds
cfg.plotMultiStepLocalDiagnostics = true;
end
function runList = make_run_list(baseCfg) %#ok<INUSD>
runs = cell(0,1);

% ---------------------------------------------------------------------
% Multi-step-focused finance trials.
%
% Goal after the 15%-density/data-driven-scaling results:
%   - keep the solver/objective unchanged;
%   - make progression close to the learned C through local/multi-step
%     consistency rather than relying mainly on a full rollout from c1;
%   - keep adjacency reconstruction meaningful by not over-constraining C.
%
% Most runs set fullRolloutWeight = 0 and strengthen medium/long horizons.
% A small number of runs include a weak J_full to check whether it improves
% the plotted full B-rollout without over-smoothing the discovered C.
% Removed terms stay removed: rhoC=0 and muSmoothB=0.
%
% Arguments:
%   name, modelType, nu, muSmoothC, etaF, lambdaB, muSmoothB,
%   lambdaStar, beta, rhoC, dynHorizons, dynWeights, fullRolloutWeight
% ---------------------------------------------------------------------

% 


% 1) No full rollout, NUC05/beta05: closest to the current successful family,
% but all long-horizon pressure is carried by multi-step terms.
runs{end+1,1} = make_run('option1', ...
    'learnedB', 0.38, 0.001, 0.50, 0.035, 0.0, 1e-1, 1.15, 0.0, ...
    [1 2 3 5 8 13 18], [0.38 0.36 0.32 0.26 0.20 0.14 0.08], 0.0);






runList = vertcat(runs{:});
end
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
title('Observed total adjacency mass over time');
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
% Two-level descent safeguard for the A-template update.
%
% Level 1 (inner/inexact-solve layer): the finite-ADMM proximal candidate
% must decrease the local A-prox surrogate
%
%   phi_a(a;v,alpha) = (1/(2 alpha))*||a-v||_2^2
%                      + lambdaStar*||M(a)||_* + I_{capped simplex}(a).
%
% This is the surrogate/subproblem decrease required when the exact prox
% solve is replaced by an inexact finite inner algorithm.
%
% Level 2 (outer/objective layer): the same candidate must also satisfy the
% existing Armijo-type decrease check on the full objective J.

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
    [aTrial, ~] = prox_spectral_capped_admm(v, N, idx_i, idx_j, alpha, cfg.lambdaStar, cfg.mA, cfg.uA, cfg);

    % ------------------------------------------------------------------
    % Level 1: local A-prox surrogate decrease.
    % ------------------------------------------------------------------
    phiOld = a_prox_surrogate_phi(aOld,   v, alpha, cfg.lambdaStar, cfg.mA, cfg.uA, N, idx_i, idx_j, cfg);
    phiTry = a_prox_surrogate_phi(aTrial, v, alpha, cfg.lambdaStar, cfg.mA, cfg.uA, N, idx_i, idx_j, cfg);
    proxTol = cfg.aProxSubproblemTol * max(1, abs(phiOld));
    if cfg.enforceAProxSubproblemDecrease && ~(isfinite(phiTry) && phiTry <= phiOld + proxTol)
        alpha = cfg.backtrackTau*alpha;
        if alpha < cfg.alphaAMin
            break;
        end
        continue;
    end

    % ------------------------------------------------------------------
    % Level 2: full-objective Armijo decrease.
    % ------------------------------------------------------------------
    Atrial = A;
    Atrial(:,r) = aTrial;
    [trialObj, ~] = objective_all(Ylist, Atrial, Clist, F, Blist, N, idx_i, idx_j, cfg);
    dec = cfg.armijoSigma/(2*alpha)*sum((aTrial-aOld).^2);
    fullTol = cfg.aFullObjectiveTol * max(1, abs(currentObj));

    if trialObj <= currentObj - dec + fullTol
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
function [a, info] = prox_spectral_capped_admm(v, N, idx_i, idx_j, alpha, lambdaStar, mA, uA, cfg)
% Finite ADMM solver for the A-prox subproblem.
% The returned iterate is the best feasible ADMM iterate encountered with
% respect to the actual prox-surrogate objective phi_a.  The caller then
% checks that this value is no larger than the old block value and also
% checks full-objective Armijo decrease.
info = struct('iters',0, 'primal',NaN, 'dual',NaN, 'bestPhi',Inf, 'finalPhi',Inf);

if lambdaStar <= 0
    a = project_capped_simplex(v, mA, uA);
    info.iters = 0;
    info.bestPhi = a_prox_surrogate_phi(a, v, alpha, lambdaStar, mA, uA, N, idx_i, idx_j, cfg);
    info.finalPhi = info.bestPhi;
    return;
end

rho = cfg.admmRhoScale/max(alpha, cfg.eps);
a = project_capped_simplex(v, mA, uA);
X = vec_to_symmat(a, N, idx_i, idx_j);
Udual = zeros(N,N);
Mprev = X;

bestA = a;
bestPhi = a_prox_surrogate_phi(a, v, alpha, lambdaStar, mA, uA, N, idx_i, idx_j, cfg);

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
    phiNew = a_prox_surrogate_phi(a, v, alpha, lambdaStar, mA, uA, N, idx_i, idx_j, cfg);
    if phiNew < bestPhi
        bestPhi = phiNew;
        bestA = a;
    end

    Mprev = Mnew;
    info.iters = it;
    info.primal = primal;
    info.dual = dual;
    if primal < cfg.admmTol && dual < 10*cfg.admmTol
        break;
    end
end

a = bestA;
info.bestPhi = bestPhi;
info.finalPhi = a_prox_surrogate_phi(a, v, alpha, lambdaStar, mA, uA, N, idx_i, idx_j, cfg);
end

function phi = a_prox_surrogate_phi(a, v, alpha, lambdaStar, mA, uA, N, idx_i, idx_j, cfg)
% Local A-prox surrogate value, including feasibility.
%
% phi(a;v,alpha) = (1/(2 alpha))*||a-v||_2^2
%                  + lambdaStar*||M(a)||_*
%                  + I_{0 <= a <= uA, 1'a = mA}.
a = double(a(:));
v = double(v(:));
if numel(a) ~= numel(v) || alpha <= 0 || ~all(isfinite(a)) || ~all(isfinite(v))
    phi = Inf;
    return;
end

capTol = 1e-9*max(1, abs(uA));
massTol = 1e-9*max(1, abs(mA));
if any(a < -capTol) || any(a > uA + capTol) || abs(sum(a) - mA) > massTol
    phi = Inf;
    return;
end

quad = 0.5/max(alpha,cfg.eps)*sum((a - v).^2);
if lambdaStar > 0
    M = vec_to_symmat(a, N, idx_i, idx_j);
    ev = eig((M+M.')/2);
    spec = lambdaStar*sum(abs(ev));
else
    spec = 0;
end
phi = quad + spec;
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
