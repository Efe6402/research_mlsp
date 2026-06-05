function run_finance01_L37_L50_BTD_only_table()
%RUN_FINANCE01_L37_L50_BTD_ONLY_TABLE
% -------------------------------------------------------------------------
% Purpose
%   Do NOT retrain the proposed model.  This script loads the already saved
%   proposed finance run, then trains only the Tensorlab BTD baselines for
%   two prescribed block ranks:
%       L = 37  -> 90% data-driven energy-rank setting
%       L = 50  -> 95% data-driven energy-rank setting
%
%   It saves a compact table in the same style as the paper table:
%       Dataset | Energy | L_q | Method | Rel. Err. | Hoyer | Nuc. Norm | Cos. Dist.
%
% Expected folders, relative to the current MATLAB working directory:
%   1) Proposed result folder:
%      finance_preprocessing_comparison_Visual20260518_104822_RVary_strong_Beta20260527_151357
%
%   2) Preprocessed finance input folder:
%      finance_preprocessing_comparison_20260518_104822/01_baseline_abs/adjacency_sequence.mat
%
% Tensorlab is required for the BTD baselines.
% -------------------------------------------------------------------------

clc; close all force;
set(groot,'DefaultFigureVisible','off');
set(0,'DefaultFigureVisible','off');
rng(20260530);

%% ============================ CONFIG ====================================
cfg = struct();

% Existing proposed run.  The script only reads this folder.
cfg.proposedDir = fullfile(pwd, ...
    'finance_preprocessing_comparison_Visual20260518_104822_RVary_strong20260603_204158');  %replace with your saved model path 

% Existing 01_baseline_abs preprocessing used as the common fitting target.
cfg.financePreprocessDir = fullfile(pwd, 'finance_preprocessing_comparison_20260518_104822');%replace with your saved data path 
cfg.financeMethodSubdir  = '01_baseline_abs';
cfg.financeMatFile       = fullfile(cfg.financePreprocessDir, cfg.financeMethodSubdir, 'adjacency_sequence.mat');

% Tensorlab path.  Edit this if Tensorlab is not already on your path.
cfg.tensorlabPath = ''; %here is tensorlab path 

% BTD rank settings.
cfg.rankSettings = struct( ...
    'label', {'90%', '95%'}, ...
    'L',     {10, 13}); %10,13 

% Baseline training options.
cfg.baselineRestarts = 2;
cfg.tensorlabMaxIter = 300;
cfg.tensorlabTolFun = 1e-8;
cfg.tensorlabTolX = 1e-8;
cfg.tensorlabCGMaxIter = 250;
cfg.tensorlabDisplay = 0;
cfg.baselineIgnoreDiagonalInFit = true;

% Plot/table options.
cfg.datasetName = 'S&P 500';
cfg.templatePercentileForCaxis = 99.7;
cfg.adjPercentileForCaxis = 99.5;
cfg.adjColormapName = 'parula';
cfg.drawSectorBoundaries = true;
cfg.plotDPI = 220;
cfg.zeroTol = 1e-12;

stamp = datestr(now, 'yyyymmdd_HHMMSS');
outDir = fullfile(pwd, ['finance01_BTD_only_L37_L50_rank90_95_' stamp]);
if ~exist(outDir, 'dir'); mkdir(outDir); end

diary(fullfile(outDir, 'run_log.txt'));
fprintf('\n============================================================\n');
fprintf('FINANCE 01_BASELINE_ABS: BTD-ONLY L=37/L=50 EVALUATION\n');
fprintf('============================================================\n');
fprintf('Output directory:\n  %s\n', outDir);
fprintf('Proposed source directory:\n  %s\n', cfg.proposedDir);
fprintf('Finance MAT target:\n  %s\n', cfg.financeMatFile);

%% ============================ PATH CHECKS ===============================
if ~isfolder(cfg.proposedDir)
    error('Cannot find proposed result folder:\n  %s', cfg.proposedDir);
end
if ~isfile(cfg.financeMatFile)
    error('Cannot find finance adjacency MAT file:\n  %s', cfg.financeMatFile);
end
prepare_tensorlab(cfg);

%% ============================ LOAD DATA =================================
[Yfin, N, idx_i, idx_j, financeMeta] = load_saved_finance01_edge_sequence(cfg.financeMatFile);
E = size(Yfin,1);
T = size(Yfin,2);
cfg.financeMeta = financeMeta;

Xfin = edge_matrix_to_tensor_local(Yfin, N, idx_i, idx_j);
fprintf('\nLoaded finance sequence: N=%d, E=%d, T=%d, mean density=%.4f\n', ...
    N, E, T, mean(sum(Yfin > cfg.zeroTol,1)/E));

%% ===================== LOAD EXISTING PROPOSED MODEL =====================
proposed = load_best_proposed_from_dir(cfg.proposedDir, Yfin, N, idx_i, idx_j);
R = size(proposed.templates, 3);
fprintf('\nUsing proposed model from:\n  %s\n', proposed.modelFile);
fprintf('Detected R=%d from proposed templates. BTD baselines use the same R.\n', R);
fprintf('Proposed relEdgeError=%.6f, fit=%.6f\n', proposed.metrics.relEdgeError, proposed.metrics.fit);

%% =========================== TRAIN BTD MODELS ===========================
rows = {};
allResults = struct();

% Proposed row once, because it is not tied to L.
propDiag = template_summary_diagnostics(proposed.templates);
rows(end+1,:) = {cfg.datasetName, '--', NaN, 'Proposed', ...
    proposed.metrics.relEdgeError, propDiag.meanHoyer, propDiag.meanNuclearNorm, propDiag.meanPairwiseCosineDistance}; %#ok<AGROW>

for q = 1:numel(cfg.rankSettings)
    Lval = cfg.rankSettings(q).L;
    energyLabel = cfg.rankSettings(q).label;
    rankDir = fullfile(outDir, sprintf('energy_%s_L%d', strrep(energyLabel,'%','pct'), Lval));
    if ~exist(rankDir, 'dir'); mkdir(rankDir); end

    fprintf('\n------------------------------------------------------------\n');
    fprintf('Training BTD baselines for Energy=%s, L=%d\n', energyLabel, Lval);
    fprintf('------------------------------------------------------------\n');

    % Classical LL1-BTD.
    pureDir = fullfile(rankDir, sprintf('Classical_LL1_BTD_L%d', Lval));
    if ~exist(pureDir, 'dir'); mkdir(pureDir); end
    pure = run_original_ll1_btd_single(Xfin, Yfin, N, idx_i, idx_j, R, Lval, cfg, pureDir);
    pureDiag = template_summary_diagnostics(pure.templates);
    rows(end+1,:) = {cfg.datasetName, energyLabel, Lval, 'Classical BTD', ...
        pure.metrics.relEdgeError, pureDiag.meanHoyer, pureDiag.meanNuclearNorm, pureDiag.meanPairwiseCosineDistance}; %#ok<AGROW>

    % Symmetric nonnegative BCA-BTD.
    bcaDir = fullfile(rankDir, sprintf('BCA_BTD_L%d', Lval));
    if ~exist(bcaDir, 'dir'); mkdir(bcaDir); end
    bca = run_bca_symmetric_btd_single(Xfin, Yfin, N, idx_i, idx_j, R, Lval, cfg, bcaDir);
    bcaDiag = template_summary_diagnostics(bca.templates);
    rows(end+1,:) = {cfg.datasetName, energyLabel, Lval, 'BCA-BTD', ...
        bca.metrics.relEdgeError, bcaDiag.meanHoyer, bcaDiag.meanNuclearNorm, bcaDiag.meanPairwiseCosineDistance}; %#ok<AGROW>

    % Save comparison objects for this L.
    allResults(q).energyLabel = energyLabel; %#ok<AGROW>
    allResults(q).L = Lval;
    allResults(q).pure = pure;
    allResults(q).bca = bca;

    plot_comparative_reconstruction_slices(Yfin, proposed, pure, bca, N, idx_i, idx_j, cfg, rankDir);
end

%% ========================== SAVE TABLES =================================
Ttab = cell2table(rows, 'VariableNames', ...
    {'Dataset','Energy','L_q','Method','RelErr','Hoyer','NucNorm','CosDist'});

csvPath = fullfile(outDir, 'finance01_rank90_95_BTD_table.csv');
writetable(Ttab, csvPath);

texPath = fullfile(outDir, 'finance01_rank90_95_BTD_table.tex');
write_latex_table(Ttab, texPath);

save(fullfile(outDir, 'finance01_rank90_95_BTD_results.mat'), ...
    'Ttab', 'allResults', 'proposed', 'Yfin', 'Xfin', 'N', 'E', 'T', 'idx_i', 'idx_j', 'cfg', '-v7.3');

fprintf('\nSaved compact comparison table:\n  %s\n  %s\n', csvPath, texPath);
fprintf('\nFinal table:\n');
disp(Ttab);
fprintf('\nDONE.\n');
diary off;
end

%% ========================================================================
%% Tensorlab preparation
%% ========================================================================
function prepare_tensorlab(cfg)
if isfield(cfg,'tensorlabPath') && ~isempty(cfg.tensorlabPath)
    if isfolder(cfg.tensorlabPath)
        addpath(genpath(cfg.tensorlabPath));
        fprintf('Added Tensorlab path:\n  %s\n', cfg.tensorlabPath);
    else
        warning('cfg.tensorlabPath does not exist: %s', cfg.tensorlabPath);
    end
end
if ~(exist('ll1','file') == 2 || exist('ll1_nls','file') == 2)
    error(['Tensorlab LL1 functions were not found. Need ll1 and/or ll1_nls ', ...
           'for Classical LL1-BTD. Set cfg.tensorlabPath.']);
end
missing = {};
if exist('sdf_nls','file') ~= 2; missing{end+1} = 'sdf_nls'; end %#ok<AGROW>
if exist('struct_LL1','file') ~= 2; missing{end+1} = 'struct_LL1'; end %#ok<AGROW>
if exist('struct_nonneg','file') ~= 2; missing{end+1} = 'struct_nonneg'; end %#ok<AGROW>
if ~isempty(missing)
    error('Missing Tensorlab functions for BCA-BTD: %s', strjoin(missing, ', '));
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

%% ========================================================================
%% Load finance target and proposed model
%% ========================================================================
function [Y, N, idx_i, idx_j, meta] = load_saved_finance01_edge_sequence(matFile)
S = load(matFile);
required = {'Y','idx_i','idx_j'};
for q = 1:numel(required)
    if ~isfield(S, required{q})
        error('Saved preprocessing MAT is missing required variable "%s".', required{q});
    end
end
Y = double(S.Y);
Y(~isfinite(Y)) = 0;
Y = max(Y,0);
[E,T] = size(Y); %#ok<ASGLU>
Nfloat = (1 + sqrt(1 + 8*E))/2;
N = round(Nfloat);
if abs(N-Nfloat) > 1e-8
    error('Loaded Y has E=%d rows, not N*(N-1)/2.', E);
end
idx_i = double(S.idx_i(:));
idx_j = double(S.idx_j(:));
meta = struct();
meta.N = N;
meta.E = E;
meta.T = T;
meta.sourceMatFile = matFile;
meta.sectorOrder = (1:N).';
meta.sectorBoundaries = [];
meta.sectorBlockMid = [];
meta.sectorNames = strings(0,1);
if isfield(S,'sectorOrder');      meta.sectorOrder = double(S.sectorOrder(:)); end
if isfield(S,'sectorBoundaries'); meta.sectorBoundaries = double(S.sectorBoundaries(:)); end
if isfield(S,'sectorBlockMid');   meta.sectorBlockMid = double(S.sectorBlockMid(:)); end
if isfield(S,'sectorNames');      meta.sectorNames = string(S.sectorNames(:)); end
end

function proposed = load_best_proposed_from_dir(proposedDir, Yfin, N, idx_i, idx_j)
D = dir(fullfile(proposedDir, '**', 'trained_model.mat'));
if isempty(D)
    error('No trained_model.mat found recursively under proposedDir:\n  %s', proposedDir);
end
bestFile = '';
bestRel = inf;
bestModel = [];
bestCfg = [];
for k = 1:numel(D)
    f = fullfile(D(k).folder, D(k).name);
    try
        S = load(f, 'model', 'cfg', 'metrics');
        if ~isfield(S,'model') || ~isfield(S.model,'A') || ~isfield(S.model,'Clist')
            continue;
        end
        Yhat = max(S.model.A * S.model.Clist{1}.', 0);
        met = compute_edge_reconstruction_metrics(Yfin, Yhat);
        if met.relEdgeError < bestRel
            bestRel = met.relEdgeError;
            bestFile = f;
            bestModel = S.model;
            if isfield(S,'cfg'); bestCfg = S.cfg; else; bestCfg = struct(); end
        end
    catch ME
        warning('Could not inspect proposed model %s: %s', f, ME.message);
    end
end
if isempty(bestFile)
    error('Could not load any valid proposed trained_model.mat under %s.', proposedDir);
end
A = bestModel.A;
R = size(A,2);
templates = zeros(N,N,R);
for r = 1:R
    templates(:,:,r) = vec_to_symmat(A(:,r), N, idx_i, idx_j);
end
Yhat = max(A * bestModel.Clist{1}.',0);
proposed = struct();
proposed.modelFile = bestFile;
proposed.model = bestModel;
proposed.cfg = bestCfg;
proposed.templates = templates;
proposed.Yhat = Yhat;
proposed.metrics = compute_edge_reconstruction_metrics(Yfin, Yhat);
end

%% ========================================================================
%% Classical/original LL1-BTD
%% ========================================================================
function result = run_original_ll1_btd_single(Xfin, Yfin, N, idx_i, idx_j, R, Lval, cfg, outDir)
L = Lval * ones(1,R);
Tfit = tensorlab_fit_data_ignore_diag(Xfin, cfg);
best = [];
bestRel = inf;

fprintf('Classical LL1-BTD: R=%d, L=%d, restarts=%d\n', R, Lval, cfg.baselineRestarts);
for seed = 1:cfg.baselineRestarts
    rng(910000 + 1000*R + 100*Lval + seed);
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
            U0 = ll1_rnd(size(Xfin), L, 'OutputFormat', 'btd');
            [Uhat, output] = ll1_nls(Tfit, U0, opts);
        elseif exist('ll1','file') == 2
            [Uhat, output] = ll1(Tfit, L, 'Initialization', @ll1_rnd, ...
                'Display', cfg.tensorlabDisplay, 'MaxIter', cfg.tensorlabMaxIter, ...
                'TolFun', cfg.tensorlabTolFun, 'TolX', cfg.tensorlabTolX, ...
                'OutputFormat', 'btd');
        else
            error('No Tensorlab LL1 solver found.');
        end

        parsed = parse_original_ll1_btd_solution(Uhat, R, Lval, size(Xfin,3));
        Xhat = reconstruct_from_templates_and_coefficients(parsed.templatesRaw, parsed.C, false);
        Yhat = tensor_to_edge_matrix(Xhat, idx_i, idx_j);
        metrics = compute_edge_reconstruction_metrics(Yfin, Yhat);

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
        warning('Classical LL1-BTD failed for R=%d L=%d seed=%d: %s', R, Lval, seed, ME.message);
        fid = fopen(fullfile(seedDir,'ERROR.txt'),'w');
        fprintf(fid, '%s\n', getReport(ME,'extended','hyperlinks','off'));
        fclose(fid);
    end
end
if isempty(best)
    error('All Classical LL1-BTD restarts failed for R=%d L=%d.', R, Lval);
end
result = best;
save(fullfile(outDir,'best_result.mat'), 'result','-v7.3');
plot_tensor_baseline_outputs(result, Yfin, N, idx_i, idx_j, cfg, outDir);
end

function parsed = parse_original_ll1_btd_solution(Uhat, R, Lval, T)
% Tensorlab BTD format: Uhat{r} = {A_r, B_r, c_r, S_r}.
templates = zeros(size(Uhat{1}{1},1), size(Uhat{1}{2},1), R);
templatesRaw = templates;
C = zeros(T,R);
Ucells = cell(R,1);
Vcells = cell(R,1);
Score = cell(R,1);
for r = 1:R
    Ar = double(Uhat{r}{1});
    Br = double(Uhat{r}{2});
    cr = double(Uhat{r}{3});
    if size(cr,2) > 1; cr = cr(:,1); end
    cr = cr(:);
    if numel(cr) ~= T
        error('Unexpected temporal factor length in LL1 component %d.', r);
    end
    if numel(Uhat{r}) >= 4
        S = double(Uhat{r}{4});
        if ndims(S) == 3; S = S(:,:,1); end
        if isempty(S); S = eye(size(Ar,2), size(Br,2)); end
    else
        S = eye(size(Ar,2), size(Br,2));
    end
    TrRaw = real(Ar*S*Br.');
    TrRaw(~isfinite(TrRaw)) = 0;
    TrRaw(1:size(TrRaw,1)+1:end) = 0;
    TrSym = (TrRaw + TrRaw.')/2;
    TrSym(1:size(TrSym,1)+1:end) = 0;

    templatesRaw(:,:,r) = TrRaw;
    templates(:,:,r) = TrSym;
    C(:,r) = cr;
    Ucells{r} = Ar;
    Vcells{r} = Br;
    Score{r} = S;
end
% Flip for diagnostics/visualization when needed.
for r = 1:R
    vals = templates(:,:,r);
    vals = vals(isfinite(vals));
    if ~isempty(vals) && mean(vals(:)) < 0
        templates(:,:,r) = -templates(:,:,r);
        templatesRaw(:,:,r) = -templatesRaw(:,:,r);
        C(:,r) = -C(:,r);
    end
end
parsed = struct();
parsed.Uhat = Uhat;
parsed.Ucells = Ucells;
parsed.Vcells = Vcells;
parsed.Score = Score;
parsed.templatesRaw = templatesRaw;
parsed.templates = templates;
parsed.C = C;
parsed.L = Lval;
end

%% ========================================================================
%% Symmetric BCA-BTD via Tensorlab SDF
%% ========================================================================
function result = run_bca_symmetric_btd_single(Xfin, Yfin, N, idx_i, idx_j, R, Lval, cfg, outDir)
T = size(Xfin,3);
L = Lval * ones(1,R);
sumL = sum(L);
Tfit = tensorlab_fit_data_ignore_diag(Xfin, cfg);
best = [];
bestRel = inf;

fprintf('BCA symmetric nonnegative BTD: R=%d, L=%d, restarts=%d\n', R, Lval, cfg.baselineRestarts);
for seed = 1:cfg.baselineRestarts
    rng(920000 + 1000*R + 100*Lval + seed);
    seedDir = fullfile(outDir, sprintf('restart_%02d', seed));
    if ~exist(seedDir,'dir'); mkdir(seedDir); end
    try
        LL1 = @(z,task)struct_LL1(z,task,L);
        model = struct;
        model.variables.a = 0.1*randn(N, sumL);
        model.variables.c = 0.1*randn(T, R);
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
        Xhat = reconstruct_from_templates_and_coefficients(parsed.templates, parsed.C, true);
        Yhat = tensor_to_edge_matrix(Xhat, idx_i, idx_j);
        metrics = compute_edge_reconstruction_metrics(Yfin, Yhat);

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
        warning('BCA symmetric BTD failed for R=%d L=%d seed=%d: %s', R, Lval, seed, ME.message);
        fid = fopen(fullfile(seedDir,'ERROR.txt'),'w');
        fprintf(fid, '%s\n', getReport(ME,'extended','hyperlinks','off'));
        fclose(fid);
    end
end
if isempty(best)
    error('All BCA symmetric BTD restarts failed for R=%d L=%d.', R, Lval);
end
result = best;
save(fullfile(outDir,'best_result.mat'), 'result','-v7.3');
plot_tensor_baseline_outputs(result, Yfin, N, idx_i, idx_j, cfg, outDir);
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
parsed.L = Lval;
end

%% ========================================================================
%% Metrics and diagnostics
%% ========================================================================
function metrics = compute_edge_reconstruction_metrics(Y, Yhat)
Rmat = Yhat - Y;
metrics = struct();
metrics.relEdgeError = norm(Rmat,'fro') / max(norm(Y,'fro'), eps);
metrics.fit = 1 - (norm(Rmat,'fro')^2 / max(norm(Y,'fro')^2, eps));
T = size(Y,2);
et = zeros(T,1);
for t = 1:T
    et(t) = norm(Rmat(:,t)) / max(norm(Y(:,t)), eps);
end
metrics.errOverTime = et;
metrics.meanTimeRel = mean(et);
metrics.maxTimeRel = max(et);
metrics.medianTimeRel = median(et);
end

function diag = template_summary_diagnostics(templates)
R = size(templates,3);
vecs = [];
hoyerVals = nan(R,1);
nucVals = nan(R,1);
for r = 1:R
    M = real(templates(:,:,r));
    M(~isfinite(M)) = 0;
    M = abs((M + M.')/2);
    M(1:size(M,1)+1:end) = 0;
    fn = norm(M,'fro');
    if fn > eps
        Mn = M / fn;
    else
        Mn = M;
    end
    v = upper_tri_vec(Mn);
    vecs(:,r) = v / max(norm(v), eps); %#ok<AGROW>
    hoyerVals(r) = hoyer_sparsity(v);
    nucVals(r) = sum(svd(Mn));
end
cosD = [];
for r = 1:R
    for s = r+1:R
        if norm(vecs(:,r)) > eps && norm(vecs(:,s)) > eps
            c = vecs(:,r)' * vecs(:,s);
            c = max(-1,min(1,c));
            cosD(end+1,1) = 1 - c; %#ok<AGROW>
        end
    end
end
diag = struct();
diag.meanHoyer = mean(hoyerVals,'omitnan');
diag.meanNuclearNorm = mean(nucVals,'omitnan');
if isempty(cosD)
    diag.meanPairwiseCosineDistance = NaN;
else
    diag.meanPairwiseCosineDistance = mean(cosD,'omitnan');
end
end

function h = hoyer_sparsity(v)
v = abs(double(v(:)));
v(~isfinite(v)) = 0;
n = numel(v);
if n <= 1 || norm(v,2) <= eps
    h = NaN;
else
    h = (sqrt(n) - norm(v,1)/max(norm(v,2),eps))/(sqrt(n)-1);
    h = max(0,min(1,h));
end
end

function v = upper_tri_vec(M)
mask = triu(true(size(M,1)),1);
v = M(mask);
v(~isfinite(v)) = 0;
v = abs(v(:));
end

%% ========================================================================
%% Tensor/edge conversions
%% ========================================================================
function X = edge_matrix_to_tensor_local(Y, N, idx_i, idx_j)
T = size(Y,2);
X = zeros(N,N,T);
for t = 1:T
    X(:,:,t) = vec_to_symmat(Y(:,t), N, idx_i, idx_j);
end
end

function Xhat = reconstruct_from_templates_and_coefficients(templates, C, forceSymmetric)
if nargin < 3; forceSymmetric = true; end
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
    if forceSymmetric
        Xt = (Xt + Xt.')/2;
    end
    Xt(1:N+1:end) = 0;
    Xhat(:,:,t) = Xt;
end
end

function Y = tensor_to_edge_matrix(X, idx_i, idx_j)
T = size(X,3);
E = numel(idx_i);
Y = zeros(E,T);
for t = 1:T
    Xt = X(:,:,t);
    Y(:,t) = Xt(sub2ind([size(X,1), size(X,2)], idx_i, idx_j));
end
Y(~isfinite(Y)) = 0;
end

function M = vec_to_symmat(a, N, idx_i, idx_j)
M = zeros(N,N);
lin1 = sub2ind([N,N], idx_i, idx_j);
lin2 = sub2ind([N,N], idx_j, idx_i);
M(lin1) = a;
M(lin2) = a;
M(~isfinite(M)) = 0;
M(1:N+1:end) = 0;
end

%% ========================================================================
%% Plots
%% ========================================================================
function plot_tensor_baseline_outputs(result, Yfin, N, idx_i, idx_j, cfg, outDir)
plot_tensor_baseline_templates(result, N, cfg, outDir);
plot_tensor_baseline_coefficients(result, cfg, outDir);
plot_tensor_baseline_error_curve(result, cfg, outDir);
plot_tensor_baseline_reconstruction_slices(result, Yfin, N, idx_i, idx_j, cfg, outDir);
end

function plot_tensor_baseline_templates(result, N, cfg, outDir)
R = size(result.templates,3);
cm = get_graph_colormap(cfg, 256);
ord = get_sector_order_for_plot(N, cfg);
fig = figure('Visible','off','Color','w','Position',[80 80 max(1100,250*R) 420]);
tiledlayout(1,R,'TileSpacing','compact','Padding','compact');
for r = 1:R
    M = abs(result.templates(:,:,r));
    M = M(ord,ord);
    pos = M(M>0 & isfinite(M));
    if isempty(pos), vmax = 1; else, vmax = max(prctile(pos, cfg.templatePercentileForCaxis), max(pos)*0.1); end
    nexttile; imagesc(M); axis image off; colormap(gca,cm); caxis([0 vmax]); colorbar;
    draw_sector_guides(gca, cfg, N);
    title(sprintf('component %d', r), 'FontWeight','bold');
end
sgtitle(sprintf('%s | R=%d L=%d | learned templates', strrep(result.method,'_','\_'), result.R, result.L));
save_figure(fig, fullfile(outDir, 'learned_templates.png'), cfg);
close(fig);
end

function plot_tensor_baseline_coefficients(result, cfg, outDir)
C = result.C;
T = size(C,1);
fig = figure('Visible','off','Color','w','Position',[80 80 1000 420]);
plot(1:T, C, 'LineWidth', 1.8); grid on; box on;
xlabel('snapshot'); ylabel('coefficient');
title(sprintf('%s | R=%d L=%d | temporal coefficients', strrep(result.method,'_','\_'), result.R, result.L));
legend(compose('c_%d',1:size(C,2)), 'Location','best');
save_figure(fig, fullfile(outDir, 'temporal_coefficients.png'), cfg);
close(fig);
end

function plot_tensor_baseline_error_curve(result, cfg, outDir)
fig = figure('Visible','off','Color','w','Position',[80 80 1000 350]);
plot(result.metrics.errOverTime, 'LineWidth', 1.8); grid on; box on;
xlabel('snapshot'); ylabel('relative error');
title(sprintf('%s | R=%d L=%d | temporal reconstruction error', strrep(result.method,'_','\_'), result.R, result.L));
save_figure(fig, fullfile(outDir, 'temporal_error_curve.png'), cfg);
close(fig);
end

function plot_tensor_baseline_reconstruction_slices(result, Yfin, N, idx_i, idx_j, cfg, outDir)
T = size(Yfin,2);
sel = unique(round(linspace(1,T,min(6,T))));
K = numel(sel);
ord = get_sector_order_for_plot(N,cfg);
cm = get_graph_colormap(cfg,256);
vals = [Yfin(:,sel); result.Yhat(:,sel)];
pos = vals(vals>0 & isfinite(vals));
if isempty(pos), vmax = 1; else, vmax = max(prctile(pos,cfg.adjPercentileForCaxis), max(pos)*0.1); end
fig = figure('Visible','off','Color','w','Position',[40 40 250*K 500]);
tiledlayout(2,K,'TileSpacing','compact','Padding','compact');
for kk = 1:K
    t = sel(kk);
    M = vec_to_symmat(Yfin(:,t),N,idx_i,idx_j); M = M(ord,ord);
    nexttile; imagesc(M); axis image off; colormap(gca,cm); caxis([0 vmax]); draw_sector_guides(gca,cfg,N);
    title(sprintf('data t=%d',t),'FontSize',10);
end
for kk = 1:K
    t = sel(kk);
    M = vec_to_symmat(result.Yhat(:,t),N,idx_i,idx_j); M = M(ord,ord);
    nexttile; imagesc(M); axis image off; colormap(gca,cm); caxis([0 vmax]); draw_sector_guides(gca,cfg,N);
    title(sprintf('BTD t=%d',t),'FontSize',10);
end
cb = colorbar; cb.Layout.Tile = 'east'; cb.Label.String = 'edge weight';
sgtitle(sprintf('%s | R=%d L=%d | reconstruction slices', strrep(result.method,'_','\_'), result.R, result.L));
save_figure(fig, fullfile(outDir, 'reconstruction_slices.png'), cfg);
close(fig);
end

function plot_comparative_reconstruction_slices(Yfin, proposed, pure, bca, N, idx_i, idx_j, cfg, outDir)
T = size(Yfin,2);
sel = unique(round(linspace(1,T,min(6,T))));
K = numel(sel);
ord = get_sector_order_for_plot(N,cfg);
cm = get_graph_colormap(cfg,256);
methods = {'Data','Proposed',sprintf('Classical BTD L=%d',pure.L),sprintf('BCA-BTD L=%d',bca.L)};
Yhats = {Yfin, proposed.Yhat, pure.Yhat, bca.Yhat};
vals = [];
for m=1:numel(Yhats); vals = [vals; Yhats{m}(:,sel)]; end %#ok<AGROW>
pos = vals(vals>0 & isfinite(vals));
if isempty(pos), vmax = 1; else, vmax = max(prctile(pos,cfg.adjPercentileForCaxis), max(pos)*0.1); end
fig = figure('Visible','off','Color','w','Position',[20 20 250*K 210*numel(methods)]);
tiledlayout(numel(methods),K,'TileSpacing','compact','Padding','compact');
for m=1:numel(methods)
    for kk=1:K
        t=sel(kk);
        M=vec_to_symmat(Yhats{m}(:,t),N,idx_i,idx_j); M=M(ord,ord);
        nexttile; imagesc(M); axis image off; colormap(gca,cm); caxis([0 vmax]); draw_sector_guides(gca,cfg,N);
        if m==1; title(sprintf('t=%d',t),'FontSize',10); end
        if kk==1
            text(-0.18*N,N/2,methods{m},'Rotation',90,'HorizontalAlignment','center', ...
                'VerticalAlignment','middle','Interpreter','none','FontWeight','bold');
        end
    end
end
cb = colorbar; cb.Layout.Tile = 'east'; cb.Label.String = 'edge weight';
sgtitle('Data vs proposed vs BTD reconstructions', 'FontWeight','bold');
save_figure(fig, fullfile(outDir,'data_proposed_BTD_reconstruction_slices.png'), cfg);
close(fig);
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
if isfield(cfg,'adjColormapName'); name = cfg.adjColormapName; end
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
try
    if isfield(cfg,'drawSectorBoundaries') && ~cfg.drawSectorBoundaries
        return;
    end
    if ~(isfield(cfg,'financeMeta') && isfield(cfg.financeMeta,'sectorBoundaries'))
        return;
    end
    bounds = cfg.financeMeta.sectorBoundaries;
    if isempty(bounds); return; end
    hold(ax,'on');
    for b = reshape(bounds,1,[])
        plot(ax,[b b],[0.5 N+0.5],'k-','LineWidth',0.5);
        plot(ax,[0.5 N+0.5],[b b],'k-','LineWidth',0.5);
    end
    hold(ax,'off');
catch
end
end

function save_figure(fig, path, cfg)
folder = fileparts(path);
if ~isempty(folder) && ~exist(folder,'dir'); mkdir(folder); end
try
    exportgraphics(fig, path, 'Resolution', cfg.plotDPI);
catch
    print(fig, path, '-dpng', sprintf('-r%d', cfg.plotDPI));
end
end

%% ========================================================================
%% LaTeX table writer
%% ========================================================================
function write_latex_table(Ttab, path)
fid = fopen(path, 'w');
if fid < 0
    warning('Could not open LaTeX table path: %s', path);
    return;
end
fprintf(fid, '\\begin{table}[t]\n');
fprintf(fid, '\\centering\n');
fprintf(fid, '\\caption{S\\&P 500 reconstruction and template diagnostics using data-driven BTD block sizes.}\n');
fprintf(fid, '\\label{tab:finance_rank90_95_btd_diagnostics}\n');
fprintf(fid, '\\scriptsize\n');
fprintf(fid, '\\setlength{\\tabcolsep}{2.2pt}\n');
fprintf(fid, '\\renewcommand{\\arraystretch}{0.88}\n');
fprintf(fid, '\\resizebox{\\columnwidth}{!}{%%\n');
fprintf(fid, '\\begin{tabular}{llclcccc}\n');
fprintf(fid, '\\hline\n');
fprintf(fid, 'Dataset & Energy & $L_q$ & Method & Rel. Err. & Hoyer & Nuc. Norm & Cos. Dist. \\\\\n');
fprintf(fid, '\\hline\n');
fprintf(fid, '\\multicolumn{8}{l}{\\textbf{S\\&P 500}} \\\\\n');
fprintf(fid, '\\hline\n');
for i = 1:height(Ttab)
    Ls = '--';
    if ~isnan(Ttab.L_q(i)); Ls = sprintf('%d', Ttab.L_q(i)); end
    fprintf(fid, 'S\\&P 500 & %s & %s & %s & %.4f & %.4f & %.4f & %.4f \\\\\n', ...
        latex_escape(Ttab.Energy{i}), Ls, latex_escape(Ttab.Method{i}), ...
        Ttab.RelErr(i), Ttab.Hoyer(i), Ttab.NucNorm(i), Ttab.CosDist(i));
end
fprintf(fid, '\\hline\n');
fprintf(fid, '\\end{tabular}%%\n');
fprintf(fid, '}\n');
fprintf(fid, '\\end{table}\n');
fclose(fid);
end

function s = latex_escape(s)
s = char(string(s));
s = strrep(s, '&', '\\&');
s = strrep(s, '_', '\\_');
end
