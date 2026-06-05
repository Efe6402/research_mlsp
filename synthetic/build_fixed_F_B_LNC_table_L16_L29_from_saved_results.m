function build_fixed_F_B_LNC_table_L16_L29_from_saved_results()
%BUILD_FIXED_F_B_LNC_TABLE_L16_L29_FROM_SAVED_RESULTS
%
% Purpose
%   Recompute the synthetic fixed-template LNC recovery/reconstruction table
%   from an already-saved result directory, WITHOUT using any v22 data.
%
%   It loads the saved proposed solver and the saved BTD/BCA baseline
%   results for L=16 and L=29 from:
%
%     fixed_templates_F_B_proposed_BTD_BCA_comparison_L90-16_noisyFit_cleanEval_20260603_221504
%
%   and creates CSV files for the table:
%     Method, L, Temp Recon. Err., Nuclear Norm, Rel. MSE to LNC,
%     Within-LNC Cos. Dist., Cross-LNC Cos. Dist., Hoyer.
%
% Usage
%   Put this file in the parent folder of the saved result directory, or any
%   folder above it. Then run:
%
%     build_fixed_F_B_LNC_table_L16_L29_from_saved_results
%
%   If auto-search fails, set cfg.resultRootDir below to the absolute path.
%
% Outputs
%   <resultRoot>/LNC_table_L16_L29_from_saved_results_<timestamp>/
%       LNC_table_numeric.csv
%       LNC_table_formatted.csv
%       LNC_table_latex.tex
%       LNC_table_per_component.csv
%       LNC_table_workspace.mat
%
% Notes
%   - Temp Recon. Err. is taken from the saved temporal reconstruction
%     metric of each method, evaluated against the saved clean target when
%     that is what the comparison run used.
%   - Template diagnostics are computed after individual Frobenius
%     normalization of every true/learned template matrix:
%         A_r <- A_r / ||A_r||_F.
%   - Learned templates are matched to true templates by minimum normalized
%     relative MSE. Sign flips are allowed for classical BTD because LL1-BTD
%     has sign/scale ambiguity.

clc; close all force;

%% ============================ USER SETTINGS =============================
cfg = struct();

cfg.resultRootName = ...
    'fixed_templates_F_B_proposed_BTD_BCA_comparison_'; %replace it with your saved model file name 

% Leave empty for auto-search. Or set absolute path, for example:
% cfg.resultRootDir = '';
cfg.resultRootDir = '';

% The saved BTD block ranks to include in the table.
cfg.LList = [16 29];

% Matching / diagnostic conventions.
cfg.allowSignFlipForMatching = true;
cfg.crossUseAbsCosine = false;   % 1-cos, not 1-|cos|, matching the earlier table

% Output.
cfg.outputPrefix = 'LNC_table_L16_L29_from_saved_results';
cfg.numDecimals = 4;
cfg.tempReconDecimals = 6;

%% ========================== RESOLVE AND LOAD ============================
resultRoot = resolve_result_root(cfg);
stamp = datestr(now, 'yyyymmdd_HHMMSS');
outDir = fullfile(resultRoot, [cfg.outputPrefix '_' stamp]);
if ~exist(outDir,'dir'); mkdir(outDir); end

diary(fullfile(outDir,'run_log.txt'));
fprintf('\n============================================================\n');
fprintf('LNC table from saved fixed F+B results, L=16 and L=29\n');
fprintf('============================================================\n');
fprintf('Result root:\n  %s\n', resultRoot);
fprintf('Output directory:\n  %s\n', outDir);

allResultsFile = fullfile(resultRoot, 'all_results.mat');
loadedFile     = fullfile(resultRoot, 'loaded_synthetic_data_for_comparison.mat');

if ~isfile(allResultsFile)
    error('Cannot find all_results.mat in result root:\n  %s', allResultsFile);
end
Sall = load(allResultsFile);

Sloaded = struct();
if isfile(loadedFile)
    Sloaded = load(loadedFile);
else
    warning('loaded_synthetic_data_for_comparison.mat not found. Will rely on all_results.mat and recursive files.');
end

trueData = get_true_data(Sall, Sloaded, resultRoot);
[N, idx_i, idx_j, AtrueMats] = get_true_templates_and_geometry(trueData, Sloaded);
AtrueMats = clean_template_stack(AtrueMats);
Rtrue = size(AtrueMats,3);
AtrueEdges = mats_to_edges(AtrueMats, idx_i, idx_j);

fprintf('Loaded true templates: N=%d, E=%d, R=%d\n', N, numel(idx_i), Rtrue);
fprintf('Requested baseline L values: %s\n', mat2str(cfg.LList));

% Evaluation target if available. This is only used as fallback for temporal
% reconstruction error if saved metrics are missing.
Yeval = [];
if isfield(Sloaded,'Yeval')
    Yeval = double(Sloaded.Yeval);
elseif isfield(Sloaded,'Yclean') && ~isempty(Sloaded.Yclean)
    Yeval = double(Sloaded.Yclean);
elseif isfield(Sloaded,'Yobs')
    Yeval = double(Sloaded.Yobs);
end

%% ============================ BUILD METHODS =============================
methods = struct('methodName',{},'L',{},'Amats',{},'tempReconErr',{},'sourceFile',{},'allowSignFlip',{});

% 1) True generated.
methods(end+1) = make_method_record('True generated', NaN, AtrueMats, 0.0, 'ground_truth', false); %#ok<AGROW>

% 2) DyLNC / proposed.
[propMats, propTempErr, propSource] = load_proposed_from_saved_results(Sall, resultRoot, N, idx_i, idx_j, Yeval);
methods(end+1) = make_method_record('DyLNC', NaN, propMats, propTempErr, propSource, false); %#ok<AGROW>

% 3--6) Classical BTD and BCA BTD for L=16 and L=29.
for li = 1:numel(cfg.LList)
    Lval = cfg.LList(li);

    [btdMats, btdTempErr, btdSource] = load_baseline_by_L(Sall, resultRoot, 'pure', Lval, N, idx_i, idx_j, Yeval);
    methods(end+1) = make_method_record('Classical BTD', Lval, btdMats, btdTempErr, btdSource, true); %#ok<AGROW>

    [bcaMats, bcaTempErr, bcaSource] = load_baseline_by_L(Sall, resultRoot, 'bca', Lval, N, idx_i, idx_j, Yeval);
    methods(end+1) = make_method_record('BCA BTD', Lval, bcaMats, bcaTempErr, bcaSource, false); %#ok<AGROW>
end

%% ============================== ANALYZE =================================
summaryRows = {};
formattedRows = {};
perRows = {};

for mi = 1:numel(methods)
    m = methods(mi);
    fprintf('\nAnalyzing %s, L=%s\n', m.methodName, L_to_string(m.L));

    stats = analyze_method_against_true(AtrueMats, m.Amats, idx_i, idx_j, cfg, m.allowSignFlip);

    summaryRows(end+1,:) = { ...
        char(m.methodName), L_to_table_value(m.L), m.tempReconErr, ...
        stats.nuclearMean, stats.nuclearStd, ...
        stats.relMSEMean, stats.relMSEStd, ...
        stats.withinCosMean, stats.withinCosStd, ...
        stats.crossCosMean, stats.crossCosStd, ...
        stats.hoyerMean, stats.hoyerStd, ...
        char(m.sourceFile)}; %#ok<AGROW>

    formattedRows(end+1,:) = { ...
        char(m.methodName), L_to_string(m.L), ...
        sprintf(['%0.' num2str(cfg.tempReconDecimals) 'f'], m.tempReconErr), ...
        format_mean_std(stats.nuclearMean, stats.nuclearStd, cfg.numDecimals), ...
        format_mean_std(stats.relMSEMean, stats.relMSEStd, cfg.numDecimals), ...
        format_mean_std(stats.withinCosMean, stats.withinCosStd, cfg.numDecimals), ...
        format_mean_std(stats.crossCosMean, stats.crossCosStd, cfg.numDecimals), ...
        format_mean_std(stats.hoyerMean, stats.hoyerStd, cfg.numDecimals)}; %#ok<AGROW>

    for r = 1:numel(stats.perComponent)
        pc = stats.perComponent(r);
        perRows(end+1,:) = { ...
            char(m.methodName), L_to_table_value(m.L), r, pc.matchedTrue, pc.matchingSign, ...
            pc.relMSE, pc.withinCosDist, pc.nuclearNorm, pc.hoyer, char(m.sourceFile)}; %#ok<AGROW>
    end
end

Tnum = cell2table(summaryRows, 'VariableNames', { ...
    'Method','L','TempReconErr', ...
    'NuclearNormMean','NuclearNormStd', ...
    'RelMSEtoLNCMean','RelMSEtoLNCStd', ...
    'WithinLNCCosDistMean','WithinLNCCosDistStd', ...
    'CrossLNCCosDistMean','CrossLNCCosDistStd', ...
    'HoyerMean','HoyerStd', 'SourceFile'});

Tfmt = cell2table(formattedRows, 'VariableNames', { ...
    'Method','L','TempReconErr','NuclearNorm','RelMSEtoLNC', ...
    'WithinLNCCosDist','CrossLNCCosDist','Hoyer'});

Tper = cell2table(perRows, 'VariableNames', { ...
    'Method','L','LearnedComponent','MatchedTrueComponent','MatchingSign', ...
    'RelMSEtoLNC','WithinLNCCosDist','NuclearNorm','Hoyer','SourceFile'});

numericCsv   = fullfile(outDir, 'LNC_table_numeric.csv');
formattedCsv = fullfile(outDir, 'LNC_table_formatted.csv');
perCsv       = fullfile(outDir, 'LNC_table_per_component.csv');
latexPath    = fullfile(outDir, 'LNC_table_latex.tex');
workspaceMat = fullfile(outDir, 'LNC_table_workspace.mat');

writetable(Tnum, numericCsv);
writetable(Tfmt, formattedCsv);
writetable(Tper, perCsv);
write_latex_table(Tfmt, latexPath);

save(workspaceMat, 'Tnum','Tfmt','Tper','methods','trueData','cfg','resultRoot','AtrueMats','AtrueEdges','idx_i','idx_j','-v7.3');

fprintf('\nDONE. Saved:\n');
fprintf('  %s\n', numericCsv);
fprintf('  %s\n', formattedCsv);
fprintf('  %s\n', perCsv);
fprintf('  %s\n', latexPath);
fprintf('  %s\n', workspaceMat);

diary off;
end

%% ========================================================================
% Loading helpers
%% ========================================================================
function resultRoot = resolve_result_root(cfg)
if isfield(cfg,'resultRootDir') && ~isempty(cfg.resultRootDir)
    resultRoot = cfg.resultRootDir;
    if ~isfolder(resultRoot)
        error('cfg.resultRootDir does not exist:\n  %s', resultRoot);
    end
    return;
end

candidates = { ...
    fullfile(pwd, cfg.resultRootName), ...
    fullfile(fileparts(pwd), cfg.resultRootName)};
for i = 1:numel(candidates)
    if isfolder(candidates{i})
        resultRoot = candidates{i};
        return;
    end
end

D = dir(fullfile(pwd, '**', cfg.resultRootName));
D = D([D.isdir]);
if ~isempty(D)
    resultRoot = fullfile(D(1).folder, D(1).name);
    return;
end

D = dir(fullfile(fileparts(pwd), '**', cfg.resultRootName));
D = D([D.isdir]);
if ~isempty(D)
    resultRoot = fullfile(D(1).folder, D(1).name);
    return;
end

error(['Could not find result folder:\n  %s\n', ...
       'Set cfg.resultRootDir to the absolute path.'], cfg.resultRootName);
end

function trueData = get_true_data(Sall, Sloaded, resultRoot)
if isfield(Sloaded,'trueData')
    trueData = Sloaded.trueData;
elseif isfield(Sall,'trueData')
    trueData = Sall.trueData;
else
    % Fallback: search loaded_synthetic_data_for_comparison recursively.
    D = dir(fullfile(resultRoot,'**','loaded_synthetic_data_for_comparison.mat'));
    for i = 1:numel(D)
        S = load(fullfile(D(i).folder,D(i).name), 'trueData');
        if isfield(S,'trueData')
            trueData = S.trueData;
            return;
        end
    end
    error('Could not find trueData in saved result files.');
end
end

function [N, idx_i, idx_j, AtrueMats] = get_true_templates_and_geometry(trueData, Sloaded)
if isfield(trueData,'N')
    N = double(trueData.N);
elseif isfield(Sloaded,'N')
    N = double(Sloaded.N);
else
    error('Cannot find N.');
end

if isfield(trueData,'idx_i') && isfield(trueData,'idx_j')
    idx_i = double(trueData.idx_i(:));
    idx_j = double(trueData.idx_j(:));
elseif isfield(Sloaded,'idx_i') && isfield(Sloaded,'idx_j')
    idx_i = double(Sloaded.idx_i(:));
    idx_j = double(Sloaded.idx_j(:));
else
    [idx_i, idx_j] = upper_tri_indices(N);
end

if isfield(trueData,'Atrue')
    AtrueMats = double(trueData.Atrue);
elseif isfield(trueData,'A_true')
    A = double(trueData.A_true);
    if ndims(A) == 3
        AtrueMats = A;
    else
        AtrueMats = edges_to_mats(A, N, idx_i, idx_j);
    end
elseif isfield(trueData,'Aedges')
    AtrueMats = edges_to_mats(double(trueData.Aedges), N, idx_i, idx_j);
elseif isfield(trueData,'A1_mat') && isfield(trueData,'A2_mat')
    AtrueMats = cat(3, double(trueData.A1_mat), double(trueData.A2_mat));
else
    error('Cannot find true template matrices in trueData.');
end
end

function rec = make_method_record(name, L, Amats, tempReconErr, sourceFile, allowSignFlip)
rec = struct();
rec.methodName = char(name);
rec.L = L;
rec.Amats = clean_template_stack(Amats);
rec.tempReconErr = double(tempReconErr);
rec.sourceFile = char(sourceFile);
rec.allowSignFlip = logical(allowSignFlip);
end

function [Amats, tempErr, sourceFile] = load_proposed_from_saved_results(Sall, resultRoot, N, idx_i, idx_j, Yeval)
model = [];
metrics = [];
sourceFile = '';

if isfield(Sall,'proposed') && isstruct(Sall.proposed)
    if isfield(Sall.proposed,'model') && ~isempty(Sall.proposed.model)
        model = Sall.proposed.model;
        sourceFile = fullfile(resultRoot,'all_results.mat');
    end
    if isfield(Sall.proposed,'metrics')
        metrics = Sall.proposed.metrics;
    end
end

% Recursive fallback.
if isempty(model)
    D = dir(fullfile(resultRoot, '**', 'trained_model.mat'));
    bestScore = inf;
    for i = 1:numel(D)
        ff = fullfile(D(i).folder,D(i).name);
        try
            S = load(ff, 'model', 'metrics');
            if ~isfield(S,'model') || ~isfield(S.model,'A')
                continue;
            end
            score = inf;
            if isfield(S,'metrics') && isfield(S.metrics,'meanRecRel')
                score = double(S.metrics.meanRecRel);
            elseif isfield(S.model,'finalMetrics') && isfield(S.model.finalMetrics,'meanRecRel')
                score = double(S.model.finalMetrics.meanRecRel);
            end
            if score < bestScore
                bestScore = score;
                model = S.model;
                if isfield(S,'metrics'); metrics = S.metrics; else; metrics = []; end
                sourceFile = ff;
            end
        catch
        end
    end
end

if isempty(model) || ~isfield(model,'A')
    error('Could not load proposed/DyLNC model from saved results.');
end

Amats = edges_to_mats(double(model.A), N, idx_i, idx_j);
tempErr = get_proposed_temp_recon_err(model, metrics, Yeval);
end

function tempErr = get_proposed_temp_recon_err(model, metrics, Yeval)
tempErr = NaN;
if isstruct(metrics) && isfield(metrics,'meanRecRel')
    tempErr = double(metrics.meanRecRel);
elseif isfield(model,'finalMetrics') && isfield(model.finalMetrics,'meanRecRel')
    tempErr = double(model.finalMetrics.meanRecRel);
elseif isfield(model,'fitTargetMetrics') && isfield(model.fitTargetMetrics,'meanRecRel')
    tempErr = double(model.fitTargetMetrics.meanRecRel);
end

if ~isfinite(tempErr) && ~isempty(Yeval) && isfield(model,'A') && isfield(model,'Clist') && ~isempty(model.Clist)
    Yhat = double(model.A) * double(model.Clist{1}).';
    tempErr = rel_fro_error(Yeval, Yhat);
end
if ~isfinite(tempErr)
    warning('Could not determine proposed Temp Recon. Err.; setting NaN.');
end
end

function [Amats, tempErr, sourceFile] = load_baseline_by_L(Sall, resultRoot, whichBaseline, Lval, N, idx_i, idx_j, Yeval)
res = [];
sourceFile = '';

% 1) Try all_results.mat sweep structs.
if strcmpi(whichBaseline,'pure')
    possibleSweepNames = {'pureBTD','pure_original_LL1_BTD'};
else
    possibleSweepNames = {'bca','Zhu_BCA_symmetric_BTD','Zhu_BCA_symmetric_nonnegative_BTD'};
end
for k = 1:numel(possibleSweepNames)
    nm = possibleSweepNames{k};
    if isfield(Sall,nm)
        [resCandidate, ok] = find_result_in_sweep(Sall.(nm), Lval);
        if ok
            res = resCandidate;
            sourceFile = fullfile(resultRoot,'all_results.mat');
            break;
        end
    end
end

% 2) Recursive fallback into best_result.mat files.
if isempty(res)
    D = dir(fullfile(resultRoot, '**', 'best_result.mat'));
    bestScore = inf;
    for i = 1:numel(D)
        ff = fullfile(D(i).folder, D(i).name);
        folderLower = lower(D(i).folder);
        if strcmpi(whichBaseline,'pure')
            if ~(contains(folderLower,'pure') || contains(folderLower,'ll1'))
                continue;
            end
        else
            if ~(contains(folderLower,'bca') || contains(folderLower,'symmetric'))
                continue;
            end
        end
        try
            S = load(ff);
            if isfield(S,'result')
                cand = S.result;
            elseif isfield(S,'seedResult')
                cand = S.seedResult;
            else
                continue;
            end
            if ~isfield(cand,'L') || double(cand.L) ~= double(Lval)
                continue;
            end
            score = inf;
            if isfield(cand,'metrics') && isfield(cand.metrics,'relEdgeError')
                score = double(cand.metrics.relEdgeError);
            end
            if score < bestScore
                bestScore = score;
                res = cand;
                sourceFile = ff;
            end
        catch
        end
    end
end

if isempty(res) || ~isfield(res,'templates')
    error('Could not find %s baseline result with L=%d and templates.', whichBaseline, Lval);
end

Amats = clean_template_stack(double(res.templates));
if size(Amats,1) ~= N || size(Amats,2) ~= N
    error('Loaded %s L=%d templates are %dx%d, expected %dx%d.', whichBaseline, Lval, size(Amats,1), size(Amats,2), N, N);
end

tempErr = get_baseline_temp_recon_err(res, Yeval, idx_i, idx_j);
end

function [res, ok] = find_result_in_sweep(sw, Lval)
res = [];
ok = false;
if ~isstruct(sw)
    return;
end
if isfield(sw,'results') && iscell(sw.results)
    for i = 1:numel(sw.results)
        cand = sw.results{i};
        if isempty(cand) || ~isstruct(cand)
            continue;
        end
        if isfield(cand,'L') && double(cand.L) == double(Lval)
            res = cand;
            ok = true;
            return;
        end
    end
end
% fallback: maybe best is this L
if isfield(sw,'best') && isstruct(sw.best) && isfield(sw.best,'L') && double(sw.best.L) == double(Lval)
    res = sw.best;
    ok = true;
end
end

function tempErr = get_baseline_temp_recon_err(res, Yeval, idx_i, idx_j)
tempErr = NaN;
if isfield(res,'metrics') && isfield(res.metrics,'relEdgeError')
    tempErr = double(res.metrics.relEdgeError);
elseif isfield(res,'finalMetrics') && isfield(res.finalMetrics,'relEdgeError')
    tempErr = double(res.finalMetrics.relEdgeError);
end
if ~isfinite(tempErr) && ~isempty(Yeval)
    if isfield(res,'Yhat')
        tempErr = rel_fro_error(Yeval, double(res.Yhat));
    elseif isfield(res,'Xhat')
        Yhat = tensor_to_edges(double(res.Xhat), idx_i, idx_j);
        tempErr = rel_fro_error(Yeval, Yhat);
    end
end
if ~isfinite(tempErr)
    warning('Could not determine baseline Temp Recon. Err.; setting NaN.');
end
end

%% ========================================================================
% Metric computation
%% ========================================================================
function stats = analyze_method_against_true(AtrueMats, AlearnMats, idx_i, idx_j, cfg, allowSignFlip)
AtrueNorm = normalize_template_mats_by_frobenius(AtrueMats);
AlearnNorm = normalize_template_mats_by_frobenius(AlearnMats);

Tedges = mats_to_edges(AtrueNorm, idx_i, idx_j);
Ledges = mats_to_edges(AlearnNorm, idx_i, idx_j);

Rtrue = size(Tedges,2);
Rlearn = size(Ledges,2);
isTrue = isequal(size(Tedges),size(Ledges)) && norm(Tedges-Ledges,'fro') <= 1e-12;

if isTrue
    assign = (1:Rtrue).';
    signVec = ones(Rtrue,1);
else
    cfg2 = cfg;
    cfg2.allowSignFlipForMatching = allowSignFlip && cfg.allowSignFlipForMatching;
    [assign, signVec] = match_templates_by_frob_normalized_error(Tedges, Ledges, cfg2);
end

% Sign-adjust learned normalized templates for matched comparisons.  Also
% apply signs to all matched learned components before cross-template metrics.
AlearnNormSigned = AlearnNorm;
LedgesSigned = Ledges;
for r = 1:numel(assign)
    s = assign(r);
    AlearnNormSigned(:,:,s) = signVec(r) * AlearnNormSigned(:,:,s);
    LedgesSigned(:,s) = signVec(r) * LedgesSigned(:,s);
end

nuc = zeros(Rlearn,1);
hoyer = zeros(Rlearn,1);
for s = 1:Rlearn
    nuc(s) = nuclear_norm_safe(AlearnNormSigned(:,:,s));
    hoyer(s) = hoyer_sparsity(abs(LedgesSigned(:,s)));
end

relMSE = nan(numel(assign),1);
withinCos = nan(numel(assign),1);
per = repmat(struct('matchedTrue',NaN,'matchingSign',NaN,'relMSE',NaN,'withinCosDist',NaN,'nuclearNorm',NaN,'hoyer',NaN), Rlearn, 1);

for s = 1:Rlearn
    per(s).nuclearNorm = nuc(s);
    per(s).hoyer = hoyer(s);
end

for r = 1:numel(assign)
    s = assign(r);
    a = Tedges(:,r);
    b = LedgesSigned(:,s);
    relMSE(r) = sum((a-b).^2) / max(sum(a.^2), eps);
    withinCos(r) = 1 - cosine_similarity(a,b);

    per(s).matchedTrue = r;
    per(s).matchingSign = signVec(r);
    per(s).relMSE = relMSE(r);
    per(s).withinCosDist = withinCos(r);
end

if isTrue
    relMSE(:) = 0;
    withinCos(:) = 0;
    for s = 1:Rlearn
        per(s).relMSE = 0;
        per(s).withinCosDist = 0;
        per(s).matchedTrue = s;
        per(s).matchingSign = 1;
    end
end

crossDist = pairwise_cross_template_distances(LedgesSigned, cfg.crossUseAbsCosine);

stats = struct();
stats.nuclearMean = mean_omitnan(nuc);
stats.nuclearStd  = std_omitnan(nuc);
stats.relMSEMean = mean_omitnan(relMSE);
stats.relMSEStd  = std_omitnan(relMSE);
stats.withinCosMean = mean_omitnan(withinCos);
stats.withinCosStd  = std_omitnan(withinCos);
stats.crossCosMean = mean_omitnan(crossDist);
stats.crossCosStd  = std_omitnan(crossDist);
stats.hoyerMean = mean_omitnan(hoyer);
stats.hoyerStd  = std_omitnan(hoyer);
stats.perComponent = per;
end

function [assign, signVec] = match_templates_by_frob_normalized_error(Tedges, Ledges, cfg)
Rtrue = size(Tedges,2);
Rlearn = size(Ledges,2);
Ruse = min(Rtrue, Rlearn);

cost = inf(Ruse, Rlearn);
signMat = ones(Ruse, Rlearn);
for r = 1:Ruse
    a = Tedges(:,r);
    for s = 1:Rlearn
        b = Ledges(:,s);
        sig = 1;
        if cfg.allowSignFlipForMatching && dot(a,b) < 0
            sig = -1;
        end
        signMat(r,s) = sig;
        cost(r,s) = sum((a - sig*b).^2) / max(sum(a.^2), eps);
    end
end

if Rlearn <= 8
    P = perms(1:Rlearn);
    bestVal = inf;
    bestAssign = [];
    for i = 1:size(P,1)
        p = P(i,1:Ruse);
        val = 0;
        for r = 1:Ruse
            val = val + cost(r,p(r));
        end
        if val < bestVal
            bestVal = val;
            bestAssign = p(:);
        end
    end
    assign = bestAssign;
else
    assign = zeros(Ruse,1);
    used = false(1,Rlearn);
    for r = 1:Ruse
        c = cost(r,:);
        c(used) = inf;
        [~,s] = min(c);
        assign(r) = s;
        used(s) = true;
    end
end

signVec = ones(Ruse,1);
for r = 1:Ruse
    signVec(r) = signMat(r, assign(r));
end
end

function d = pairwise_cross_template_distances(Aedges, useAbs)
R = size(Aedges,2);
if R < 2
    d = NaN;
    return;
end
vals = zeros(R*(R-1)/2,1);
kk = 0;
for i = 1:R-1
    for j = i+1:R
        kk = kk + 1;
        c = cosine_similarity(Aedges(:,i), Aedges(:,j));
        if useAbs
            c = abs(c);
        end
        vals(kk) = 1 - c;
    end
end
d = vals;
end

function c = cosine_similarity(a,b)
a = double(a(:)); b = double(b(:));
na = norm(a); nb = norm(b);
if na <= eps || nb <= eps
    c = NaN;
else
    c = dot(a,b)/(na*nb);
end
end

function h = hoyer_sparsity(x)
x = abs(double(x(:)));
n = numel(x);
if n <= 1 || norm(x,2) <= eps
    h = NaN;
    return;
end
h = (sqrt(n) - norm(x,1)/norm(x,2))/(sqrt(n)-1);
h = min(max(h,0),1);
end

function n = nuclear_norm_safe(M)
s = svd(double(M));
n = sum(abs(s));
end

function Mnorm = normalize_template_mats_by_frobenius(M)
M = clean_template_stack(M);
R = size(M,3);
Mnorm = zeros(size(M));
for r = 1:R
    nr = norm(M(:,:,r),'fro');
    if ~isfinite(nr) || nr <= eps
        Mnorm(:,:,r) = M(:,:,r);
    else
        Mnorm(:,:,r) = M(:,:,r)/nr;
    end
end
end

%% ========================================================================
% Template conversion / numeric helpers
%% ========================================================================
function M = clean_template_stack(Min)
Min = double(Min);
if ndims(Min) == 2
    Min = reshape(Min, size(Min,1), size(Min,2), 1);
end
[N,~,R] = size(Min);
M = zeros(N,N,R);
for r = 1:R
    X = double(Min(:,:,r));
    X(~isfinite(X)) = 0;
    X = 0.5*(X + X.');
    X(1:N+1:end) = 0;
    M(:,:,r) = X;
end
end

function [idx_i, idx_j] = upper_tri_indices(N)
mask = triu(true(N),1);
[idx_i, idx_j] = find(mask);
end

function Amats = edges_to_mats(Aedges, N, idx_i, idx_j)
Aedges = double(Aedges);
R = size(Aedges,2);
Amats = zeros(N,N,R);
for r = 1:R
    Amats(:,:,r) = vec_to_symmat(Aedges(:,r), N, idx_i, idx_j);
end
Amats = clean_template_stack(Amats);
end

function Aedges = mats_to_edges(Amats, idx_i, idx_j)
Amats = clean_template_stack(Amats);
R = size(Amats,3);
E = numel(idx_i);
Aedges = zeros(E,R);
for r = 1:R
    Aedges(:,r) = symmat_to_vec(Amats(:,:,r), idx_i, idx_j);
end
end

function M = vec_to_symmat(a, N, idx_i, idx_j)
M = zeros(N,N);
lin1 = sub2ind([N,N], idx_i, idx_j);
lin2 = sub2ind([N,N], idx_j, idx_i);
M(lin1) = a;
M(lin2) = a;
M(1:N+1:end) = 0;
end

function a = symmat_to_vec(M, idx_i, idx_j)
lin = sub2ind(size(M), idx_i, idx_j);
a = M(lin);
end

function Y = tensor_to_edges(X, idx_i, idx_j)
T = size(X,3);
E = numel(idx_i);
Y = zeros(E,T);
for t = 1:T
    Y(:,t) = symmat_to_vec(X(:,:,t), idx_i, idx_j);
end
end

function e = rel_fro_error(Y, Yhat)
Y = double(Y); Yhat = double(Yhat);
T = min(size(Y,2), size(Yhat,2));
E = min(size(Y,1), size(Yhat,1));
Y = Y(1:E,1:T); Yhat = Yhat(1:E,1:T);
e = norm(Y - Yhat, 'fro') / max(norm(Y,'fro'), eps);
end

function m = mean_omitnan(x)
x = x(:);
x = x(isfinite(x));
if isempty(x)
    m = NaN;
else
    m = mean(x);
end
end

function s = std_omitnan(x)
x = x(:);
x = x(isfinite(x));
if numel(x) <= 1
    s = 0;
else
    s = std(x,0);
end
end

function s = format_mean_std(mu, sd, nd)
if ~isfinite(mu)
    s = 'NaN';
elseif ~isfinite(sd) || abs(sd) < 1e-14
    s = sprintf(['%0.' num2str(nd) 'f'], mu);
else
    s = sprintf(['%0.' num2str(nd) 'f ± %0.' num2str(nd) 'f'], mu, sd);
end
end

function s = L_to_string(L)
if isnan(L)
    s = '-';
else
    s = sprintf('%d', round(L));
end
end

function v = L_to_table_value(L)
if isnan(L)
    v = NaN;
else
    v = double(L);
end
end

%% ========================================================================
% LaTeX output
%% ========================================================================
function write_latex_table(Tfmt, latexPath)
fid = fopen(latexPath,'w');
if fid < 0
    warning('Could not open LaTeX output path:\n  %s', latexPath);
    return;
end
cleanup = onCleanup(@() fclose(fid));

fprintf(fid, '%% Auto-generated by build_fixed_F_B_LNC_table_L16_L29_from_saved_results.m\n');
fprintf(fid, '\\begin{table}[t]\n');
fprintf(fid, '\\centering\n');
fprintf(fid, '\\caption{LNC recovery and reconstruction metrics for synthetic data.}\n');
fprintf(fid, '\\label{tab:synthetic_lnc_recovery_reconstruction}\n');
fprintf(fid, '\\scriptsize\n');
fprintf(fid, '\\setlength{\\tabcolsep}{2.2pt}\n');
fprintf(fid, '\\renewcommand{\\arraystretch}{0.92}\n');
fprintf(fid, '\\resizebox{\\columnwidth}{!}{%%\n');
fprintf(fid, '\\begin{tabular}{llcccccc}\n');
fprintf(fid, '\\hline\n');
fprintf(fid, 'Method & $L$ & Temp Recon. Err. & Nuclear Norm & Rel. MSE to LNC & Within-LNC Cos. Dist. & Cross-LNC Cos. Dist. & Hoyer \\\\ \n');
fprintf(fid, '\\hline\n');
for i = 1:height(Tfmt)
    fprintf(fid, '%s & %s & %s & %s & %s & %s & %s & %s \\\\ \n', ...
        latex_escape(Tfmt.Method{i}), ...
        latex_escape(Tfmt.L{i}), ...
        latex_escape(Tfmt.TempReconErr{i}), ...
        latex_escape(Tfmt.NuclearNorm{i}), ...
        latex_escape(Tfmt.RelMSEtoLNC{i}), ...
        latex_escape(Tfmt.WithinLNCCosDist{i}), ...
        latex_escape(Tfmt.CrossLNCCosDist{i}), ...
        latex_escape(Tfmt.Hoyer{i}));
end
fprintf(fid, '\\hline\n');
fprintf(fid, '\\end{tabular}%%\n');
fprintf(fid, '}\n');
fprintf(fid, '\\end{table}\n');
end

function y = latex_escape(x)
y = char(x);
y = strrep(y, '\', '\textbackslash{}');
y = strrep(y, '_', '\_');
y = strrep(y, '%', '\%');
y = strrep(y, '&', '\&');
y = strrep(y, '#', '\#');
y = strrep(y, '$', '\$');
y = strrep(y, '{', '\{');
y = strrep(y, '}', '\}');
y = strrep(y, '±', '$\pm$');
end
