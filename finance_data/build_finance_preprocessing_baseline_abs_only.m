%% build_finance_preprocessing_comparison.m
% =========================================================================
% Comprehensive comparison of preprocessing methods for financial signed-to-
% unsigned correlation adjacency sequences. All variants produce UNSIGNED
% (|corr|-based) adjacencies with the same target density so the comparison
% is apples-to-apples.
%
% Methods compared (each in its own subfolder + diagnostics + plots):
%   01_baseline_abs        : |Pearson corr|, keep top-E edges to target density
%   02_mantegna_mst        : MST on Mantegna distance d_ij = sqrt(2*(1-rho_ij))
%   03_mantegna_densified  : MST + extra edges by |rho| until target density
%   04_mp_filtered         : Marchenko-Pastur RMT cleaning, then |corr|, threshold
%   05_detone_1pc          : Remove top-1 eigencomponent (market mode), then |.|, threshold
%   06_detone_2pc          : Remove top-2 eigencomponents, then |.|, threshold
%   07_detone_3pc          : Remove top-3 eigencomponents, then |.|, threshold
%
% Sector annotations on adjacency plots: stocks are sorted by GICS sector,
% with sector boundary lines drawn on the heatmap, sector tick labels along
% the axes, AND colored sector strips on the top and left of each heatmap.
% A separate sector-legend figure is also saved.
%
% Per-window diagnostics:
%   - density, isolated-node fraction, largest-connected-component fraction
%   - unsigned Newman modularity using GICS sector as ground truth
%   - within-sector vs between-sector mean edge weight ratio
%   - consecutive-window cosine similarity (temporal smoothness)
%   - consecutive support Jaccard (edge-set stability)
%
% Expected folder structure (same as your previous scripts):
%   <scriptDir>/
%       build_finance_preprocessing_comparison.m
%       stocks/
%           sp500-data-2016-2020_converted.csv
%           SP500-sectors.csv
%
% Output: timestamped folder finance_preprocessing_comparison_<stamp>/ in
%   <scriptDir>, containing one subfolder per method plus cross-method
%   summary CSV, comparison plot, and recommendation report.
% =========================================================================

clear; clc; close all;

%% ============================ USER CONFIG ===============================
cfg = struct();

scriptDir = fileparts(mfilename('fullpath'));
if isempty(scriptDir); scriptDir = pwd; end
cfg.stocksDir = fullfile(scriptDir, 'stocks');
cfg.priceCsv  = fullfile(cfg.stocksDir, 'sp500-data-2016-2020_converted.csv');
cfg.sectorCsv = fullfile(cfg.stocksDir, 'SP500-sectors.csv');

% Universe
cfg.numStocks       = 100;
cfg.firstColumnIsDateOrIndex = true;

% Rolling-window settings (use the setting your sweep already recommended)
cfg.windowLength    = 60; %60   % L: trading days inside one correlation window
cfg.stepSize        = 10; %10  % s: step between windows
cfg.corrType        = 'Pearson';

% Sparsification target (used by all density-based methods)
cfg.targetDensity   = 0.15; %0.10

% Plotting / output
cfg.numSnapshotPlots = 6;
cfg.plotQuantileAbs  = 0.99;
cfg.saveDPI          = 200;

% Methods to run.
% GitHub / paper-reproducibility version:
% keep only the baseline absolute-correlation preprocessing used by the
% downstream finance DyLNC experiments.
%
% This preserves the exact same generation rule for 01_baseline_abs:
%   |Pearson corr|, keep top-E edges to the target density.
cfg.methods = {
    '01_baseline_abs'};

%% =========================== OUTPUT SETUP ===============================
stamp = datestr(now, 'yyyymmdd_HHMMSS');
outBase = fullfile(scriptDir, ['finance_preprocessing_comparison_' stamp]);
if ~exist(outBase, 'dir'); mkdir(outBase); end

diaryFile = fullfile(outBase, 'run_log.txt');
diary(diaryFile);

fprintf('\n============================================================\n');
fprintf('FINANCIAL PREPROCESSING COMPARISON\n');
fprintf('============================================================\n');
fprintf('Output directory:\n  %s\n', outBase);
fprintf('Stocks directory:\n  %s\n', cfg.stocksDir);
fprintf('L=%d, s=%d, target density=%.3f, p=%d\n', ...
    cfg.windowLength, cfg.stepSize, cfg.targetDensity, cfg.numStocks);

assert(isfolder(cfg.stocksDir), 'Cannot find stocks folder: %s', cfg.stocksDir);
assert(isfile(cfg.priceCsv),    'Cannot find price CSV: %s', cfg.priceCsv);
assert(isfile(cfg.sectorCsv),   'Cannot find sector CSV: %s', cfg.sectorCsv);

%% ============================ LOAD DATA =================================
fprintf('\nReading price CSV...\n');
Traw = readtable(cfg.priceCsv, 'VariableNamingRule', 'preserve');
[priceDates, priceTable] = split_price_csv_table(Traw, cfg.firstColumnIsDateOrIndex);
tickersAll = string(priceTable.Properties.VariableNames);
Praw = table_to_numeric_matrix(priceTable);

validStock = all(isfinite(Praw),1) & all(Praw > 0,1);
numValid = nnz(validStock);
fprintf('Valid complete positive-price stocks: %d / %d\n', numValid, size(Praw,2));

if numValid < cfg.numStocks
    warning('Only %d valid stocks. Reducing numStocks from %d to %d.', ...
        numValid, cfg.numStocks, numValid);
    cfg.numStocks = numValid;
end

P = Praw(:, validStock);
tickersValid = tickersAll(validStock);
P = P(:, 1:cfg.numStocks);
tickers = tickersValid(1:cfg.numStocks);
p = cfg.numStocks;
fprintf('Selected p=%d stocks.\n', p);
fprintf('First tickers: %s ...\n', strjoin(tickers(1:min(15,p)), ', '));

%% =========================== LOAD SECTORS ==============================
[sectorLabels, sectorKnown] = load_sector_labels(cfg.sectorCsv, tickers);
fprintf('Known GICS sectors: %d / %d\n', nnz(sectorKnown), p);
[sectorOrder, sectorNames, sectorBoundaries, sectorBlockMid] = ...
    make_sector_order_with_midpoints(sectorLabels);
fprintf('Distinct sectors among selected stocks: %d\n', numel(sectorNames));
for k = 1:numel(sectorNames)
    fprintf('  %2d) %s  (%d stocks)\n', k, sectorNames(k), nnz(sectorLabels == sectorNames(k)));
end
sectorColors = generate_sector_colors(numel(sectorNames));

%% ============================ LOG RETURNS ==============================
fprintf('\nComputing daily log returns...\n');
logReturns = diff(log(P), 1, 1);
returnDates = priceDates(2:end);
goodRow = all(isfinite(logReturns),2);
if nnz(~goodRow) > 0
    fprintf('Dropping %d return rows with non-finite values.\n', nnz(~goodRow));
    logReturns = logReturns(goodRow,:);
    returnDates = returnDates(goodRow);
end
Treturn = size(logReturns,1);
fprintf('Returns: %d trading days x %d stocks\n', Treturn, p);
fprintf('Return date range: %s to %s\n', string(returnDates(1)), string(returnDates(end)));

%% =================== PRECOMPUTE ROLLING CORRELATIONS ====================
L = cfg.windowLength;
s = cfg.stepSize;
Tgraph = floor((Treturn - L)/s) + 1;
[idx_i, idx_j] = find(triu(true(p),1));
E = numel(idx_i);
targetEdges = round(cfg.targetDensity * E);
fprintf('\nTgraph=%d  E=%d  target edges = %d (density %.3f)\n', ...
    Tgraph, E, targetEdges, cfg.targetDensity);

fprintf('Computing rolling Pearson correlation for each window...\n');
C_seq    = zeros(p, p, Tgraph);
mid_date = NaT(Tgraph,1);
for m = 1:Tgraph
    st = 1 + (m-1)*s;
    en = st + L - 1;
    md = floor((st+en)/2);
    Xwin = logReturns(st:en, :);
    C = corr(Xwin, 'Type', cfg.corrType, 'Rows', 'pairwise');
    C(~isfinite(C)) = 0;
    C(1:p+1:end) = 1;
    C = 0.5*(C + C');
    C_seq(:,:,m) = C;
    mid_date(m)  = returnDates(md);
end

%% =========================== RUN EACH METHOD ============================
results = struct();
for k = 1:numel(cfg.methods)
    methodName = cfg.methods{k};
    fprintf('\n------------------------------------------------------------\n');
    fprintf('Method %d/%d : %s\n', k, numel(cfg.methods), methodName);
    fprintf('------------------------------------------------------------\n');
    methodDir = fullfile(outBase, methodName);
    if ~exist(methodDir, 'dir'); mkdir(methodDir); end

    [Y, diagT] = run_method(methodName, C_seq, idx_i, idx_j, p, L, ...
        targetEdges, sectorLabels, sectorKnown, mid_date);

    % Save raw arrays
    save(fullfile(methodDir, 'adjacency_sequence.mat'), ...
        'Y', 'idx_i', 'idx_j', 'tickers', 'sectorLabels', 'sectorKnown', ...
        'sectorOrder', 'sectorNames', 'sectorBoundaries', 'sectorBlockMid', ...
        'diagT', 'cfg', 'mid_date', '-v7.3');
    writetable(diagT, fullfile(methodDir, 'window_diagnostics.csv'));

    % Plots
    plot_six_with_sectors(Y, idx_i, idx_j, p, sectorOrder, sectorNames, ...
        sectorBoundaries, sectorBlockMid, sectorColors, diagT, methodName, cfg, ...
        fullfile(methodDir, 'six_snapshots_with_sectors.png'));
    plot_method_timeseries(diagT, methodName, ...
        fullfile(methodDir, 'diagnostic_timeseries.png'));

    results.(matlab.lang.makeValidName(methodName)) = struct( ...
        'name', methodName, 'Y', Y, 'diagT', diagT);

    fprintf('mean density=%.4f | mean isolated=%.3f | mean modularity=%.4f\n', ...
        mean(diagT.density,'omitnan'), mean(diagT.isolated_frac,'omitnan'), ...
        mean(diagT.modularity,'omitnan'));
    fprintf('mean within/between=%.3f | mean consec cosine=%.3f | mean support Jaccard=%.3f\n', ...
        mean(diagT.within_over_between,'omitnan'), ...
        mean(diagT.consec_cosine,'omitnan'), mean(diagT.support_jaccard,'omitnan'));
end

%% ====================== CROSS-METHOD COMPARISON ========================
fprintf('\n============================================================\n');
fprintf('CROSS-METHOD COMPARISON\n');
fprintf('============================================================\n');

methodNames = cfg.methods;
nM = numel(methodNames);
crossSummary = table();
crossSummary.method                   = methodNames(:);
crossSummary.mean_density             = zeros(nM,1);
crossSummary.mean_isolated_frac       = zeros(nM,1);
crossSummary.mean_largest_comp_frac   = zeros(nM,1);
crossSummary.mean_modularity          = zeros(nM,1);
crossSummary.mean_within_over_between = zeros(nM,1);
crossSummary.mean_consec_cosine       = zeros(nM,1);
crossSummary.mean_support_jaccard     = zeros(nM,1);

for k = 1:nM
    field = matlab.lang.makeValidName(methodNames{k});
    d = results.(field).diagT;
    crossSummary.mean_density(k)             = mean(d.density,'omitnan');
    crossSummary.mean_isolated_frac(k)       = mean(d.isolated_frac,'omitnan');
    crossSummary.mean_largest_comp_frac(k)   = mean(d.largest_comp_frac,'omitnan');
    crossSummary.mean_modularity(k)          = mean(d.modularity,'omitnan');
    crossSummary.mean_within_over_between(k) = mean(d.within_over_between,'omitnan');
    crossSummary.mean_consec_cosine(k)       = mean(d.consec_cosine,'omitnan');
    crossSummary.mean_support_jaccard(k)     = mean(d.support_jaccard,'omitnan');
end

writetable(crossSummary, fullfile(outBase, 'cross_method_summary.csv'));
save(fullfile(outBase, 'all_results.mat'), 'results', 'crossSummary', 'cfg', ...
    'sectorLabels', 'sectorOrder', 'sectorNames', 'sectorBoundaries', ...
    'sectorBlockMid', 'sectorColors', 'tickers', 'mid_date', '-v7.3');

plot_cross_method_comparison(crossSummary, ...
    fullfile(outBase, 'cross_method_comparison.png'));
plot_cross_method_timeseries(results, methodNames, ...
    fullfile(outBase, 'cross_method_timeseries.png'));
save_sector_legend(sectorNames, sectorColors, ...
    fullfile(outBase, 'sector_legend.png'), cfg.saveDPI);

write_recommendation_report(crossSummary, cfg, ...
    fullfile(outBase, 'recommendation_report.txt'));

fprintf('\n=== DONE ===\n');
fprintf('Per-method outputs in:\n  %s\n', outBase);
fprintf('Cross-method summary CSV:\n  %s\n', fullfile(outBase, 'cross_method_summary.csv'));
fprintf('Comparison plot:\n  %s\n', fullfile(outBase, 'cross_method_comparison.png'));
fprintf('Report:\n  %s\n', fullfile(outBase, 'recommendation_report.txt'));
disp(crossSummary);

diary off;

%% =========================================================================
%% LOCAL FUNCTIONS
%% =========================================================================

% -------------------------- Data loading helpers -------------------------
function [dateVec, priceTable] = split_price_csv_table(T, firstColumnIsDateOrIndex)
    if firstColumnIsDateOrIndex && width(T) >= 2
        rawDate = T{:,1};
        priceTable = T(:,2:end);
    else
        rawDate = [];
        priceTable = T;
    end
    n = height(T);
    dateVec = parse_or_make_dates(rawDate, n);
    keep = true(1,width(priceTable));
    for j = 1:width(priceTable)
        v = priceTable{:,j};
        if iscell(v) || isstring(v) || ischar(v)
            nums = str2double(string(v));
            if all(isnan(nums)); keep(j) = false; end
        end
    end
    priceTable = priceTable(:,keep);
end

function dateVec = parse_or_make_dates(rawDate, n)
    if isempty(rawDate)
        dateVec = (datetime(2000,1,1) + caldays(0:n-1))';
        return;
    end
    if isdatetime(rawDate)
        dateVec = rawDate(:); return;
    end
    s = string(rawDate);
    parsed = false;
    fmts = {'yyyy-MM-dd','MM/dd/yyyy','dd-MMM-yyyy','yyyy/MM/dd','dd/MM/yyyy'};
    dateVec = NaT(n,1);
    for k = 1:numel(fmts)
        try
            tmp = datetime(s, 'InputFormat', fmts{k});
            if nnz(~isnat(tmp)) > 0.8*n
                dateVec = tmp; parsed = true; break;
            end
        catch
        end
    end
    if ~parsed
        try
            tmp = datetime(s);
            if nnz(~isnat(tmp)) > 0.8*n
                dateVec = tmp; parsed = true;
            end
        catch
        end
    end
    if ~parsed
        dateVec = (datetime(2000,1,1) + caldays(0:n-1))';
    end
    dateVec = dateVec(:);
end

function X = table_to_numeric_matrix(T)
    n = height(T); m = width(T);
    X = nan(n,m);
    for j = 1:m
        v = T{:,j};
        if isnumeric(v) || islogical(v)
            X(:,j) = double(v);
        elseif iscell(v) || isstring(v) || ischar(v)
            X(:,j) = str2double(string(v));
        elseif isdatetime(v)
            X(:,j) = NaN;
        else
            try, X(:,j) = double(v); catch, X(:,j) = NaN; end
        end
    end
    keep = ~all(isnan(X),1);
    X = X(:,keep);
end

function [sectorLabels, sectorKnown] = load_sector_labels(sectorCsv, tickers)
    S = readtable(sectorCsv, 'VariableNamingRule', 'preserve');
    names = string(S.Properties.VariableNames);
    symCol = find(contains(lower(names), 'symbol'), 1);
    if isempty(symCol); symCol = 1; end
    secCol = find(contains(lower(names), 'gics') & contains(lower(names), 'sector'), 1);
    if isempty(secCol); secCol = find(contains(lower(names), 'sector'), 1); end
    if isempty(secCol); secCol = min(2, width(S)); end
    symbols = string(S{:,symCol});
    sectors = string(S{:,secCol});
    sectorLabels = strings(numel(tickers),1);
    sectorKnown = false(numel(tickers),1);
    for i = 1:numel(tickers)
        hit = find(symbols == tickers(i), 1);
        if ~isempty(hit)
            sectorLabels(i) = sectors(hit);
            sectorKnown(i) = true;
        else
            sectorLabels(i) = "Unknown";
        end
    end
end

function [order, sectorNames, boundaries, blockMid] = make_sector_order_with_midpoints(sectorLabels)
    labs = string(sectorLabels(:));
    labs(labs == "") = "Unknown";
    [sectorNames, ~, gid] = unique(labs, 'stable');
    [gid_sorted, order]   = sort(gid, 'ascend');
    nS = numel(sectorNames);
    boundaries = [];
    blockMid   = zeros(nS, 1);
    for k = 1:nS
        idx_k = find(gid_sorted == k);
        if ~isempty(idx_k)
            blockMid(k) = (idx_k(1) + idx_k(end)) / 2;
            if k < nS
                boundaries(end+1) = idx_k(end) + 0.5; %#ok<AGROW>
            end
        end
    end
end

function C = generate_sector_colors(n)
    if n <= 7
        C = lines(n);
    else
        C_base  = lines(7);
        nExtra  = n - 7;
        C_extra = hsv(nExtra + 1);
        C_extra = C_extra(1:nExtra, :);
        C = [C_base; C_extra];
    end
end

% --------------------------- Method dispatcher ---------------------------
function [Y, diagT] = run_method(methodName, C_seq, idx_i, idx_j, p, L_obs, ...
        targetEdges, sectorLabels, sectorKnown, mid_date)

    Tgraph = size(C_seq, 3);
    E = numel(idx_i);
    Y = zeros(E, Tgraph);

    density            = zeros(Tgraph, 1);
    isolated_frac      = zeros(Tgraph, 1);
    largest_comp_frac  = zeros(Tgraph, 1);
    modularity         = nan(Tgraph, 1);
    within_over_between= nan(Tgraph, 1);
    consec_cosine      = nan(Tgraph, 1);
    support_jaccard    = nan(Tgraph, 1);

    sameKnown = sectorKnown(idx_i) & sectorKnown(idx_j);
    sameSec   = sameKnown & (sectorLabels(idx_i) == sectorLabels(idx_j));
    betSec    = sameKnown & (sectorLabels(idx_i) ~= sectorLabels(idx_j));
    [~,~,comm] = unique(sectorLabels);

    Y_prev = zeros(E,1);
    sup_prev = false(E,1);

    for m = 1:Tgraph
        C = C_seq(:,:,m);

        switch methodName
            case '01_baseline_abs'
                W = abs(C); W(1:p+1:end) = 0;
                W = top_k_edges_from_full(W, targetEdges, idx_i, idx_j);

            case '02_mantegna_mst'
                D = real(sqrt(2*(1 - C))); D(1:p+1:end) = 0;
                W = mst_weights(D, abs(C), idx_i, idx_j, p);

            case '03_mantegna_densified'
                D = real(sqrt(2*(1 - C))); D(1:p+1:end) = 0;
                W_mst = mst_weights(D, abs(C), idx_i, idx_j, p);
                W = densify_with_top_edges(W_mst, abs(C), idx_i, idx_j, targetEdges);

            case '04_mp_filtered'
                C_clean = mp_filter(C, L_obs);
                W = abs(C_clean); W(1:p+1:end) = 0;
                W = top_k_edges_from_full(W, targetEdges, idx_i, idx_j);

            case '05_detone_1pc'
                W = detone_then_threshold(C, 1, targetEdges, idx_i, idx_j, p);

            case '06_detone_2pc'
                W = detone_then_threshold(C, 2, targetEdges, idx_i, idx_j, p);

            case '07_detone_3pc'
                W = detone_then_threshold(C, 3, targetEdges, idx_i, idx_j, p);

            otherwise
                error('Unknown method: %s', methodName);
        end

        y = W(sub2ind([p,p], idx_i, idx_j));
        Y(:,m) = y;

        % ----- Diagnostics -----
        sup = y > 1e-12;
        density(m) = nnz(sup) / E;
        adj = (W > 1e-12); adj(1:p+1:end) = 0;
        node_deg = sum(adj, 2);
        isolated_frac(m) = nnz(node_deg == 0) / p;
        largest_comp_frac(m) = largest_component_fraction(adj);
        modularity(m) = unsigned_modularity(W, comm);
        if any(sameSec) && any(betSec)
            wmean = mean(y(sameSec), 'omitnan');
            bmean = mean(y(betSec),  'omitnan');
            within_over_between(m) = wmean / max(bmean, 1e-12);
        end
        if m > 1
            consec_cosine(m) = cosine_sim(Y_prev, y);
            inter = nnz(sup & sup_prev);
            uni   = nnz(sup | sup_prev);
            if uni > 0; support_jaccard(m) = inter / uni; end
        end

        Y_prev = y; sup_prev = sup;
    end

    diagT = table((1:Tgraph)', mid_date, density, isolated_frac, largest_comp_frac, ...
        modularity, within_over_between, consec_cosine, support_jaccard, ...
        'VariableNames', {'window_id','mid_date','density','isolated_frac', ...
        'largest_comp_frac','modularity','within_over_between', ...
        'consec_cosine','support_jaccard'});
end

% ----------------------- Preprocessing primitives -----------------------
function W = top_k_edges_from_full(W_in, K, idx_i, idx_j)
    p = size(W_in, 1);
    vals = W_in(sub2ind([p,p], idx_i, idx_j));
    pos_mask = vals > 1e-12;
    pos_vals = vals(pos_mask);
    pos_pos  = find(pos_mask);
    actual_K = min(K, numel(pos_vals));
    [~, sortIdx] = sort(pos_vals, 'descend');
    keep_edges = pos_pos(sortIdx(1:actual_K));
    W = zeros(p,p);
    for kk = 1:numel(keep_edges)
        e = keep_edges(kk);
        v = vals(e);
        W(idx_i(e), idx_j(e)) = v;
        W(idx_j(e), idx_i(e)) = v;
    end
end

function W = mst_weights(D, W_orig, idx_i, idx_j, p)
    % Build undirected weighted graph using Mantegna distance and extract MST.
    % Edge weight on the returned adjacency = |corr|, so it is comparable
    % to the other methods which use |corr| weights.
    d_edges = D(sub2ind([p,p], idx_i, idx_j));
    % Guard against negative/NaN that could break minspantree.
    d_edges(~isfinite(d_edges) | d_edges < 0) = max(d_edges(:)) + 1;
    G = graph(idx_i, idx_j, d_edges, p);
    T = minspantree(G);
    edges_mat = T.Edges.EndNodes;
    W = zeros(p, p);
    for kk = 1:size(edges_mat, 1)
        u = edges_mat(kk, 1); v = edges_mat(kk, 2);
        w = W_orig(u, v);
        W(u, v) = w; W(v, u) = w;
    end
end

function W_dense = densify_with_top_edges(W_mst, W_full, idx_i, idx_j, targetEdges)
    p = size(W_mst, 1);
    in_mst = W_mst(sub2ind([p,p], idx_i, idx_j)) > 1e-12;
    extra_needed = targetEdges - nnz(in_mst);
    W_dense = W_mst;
    if extra_needed <= 0; return; end
    vals = W_full(sub2ind([p,p], idx_i, idx_j));
    cand = find(~in_mst);
    [~, sortIdx] = sort(vals(cand), 'descend');
    add_e = cand(sortIdx(1:min(extra_needed, numel(cand))));
    for kk = 1:numel(add_e)
        e = add_e(kk);
        v = vals(e);
        W_dense(idx_i(e), idx_j(e)) = v;
        W_dense(idx_j(e), idx_i(e)) = v;
    end
end

function C_clean = mp_filter(C, L_obs)
    % Replace bulk (noise) eigenvalues with their mean (Laloux et al. 1999
    % style). Signal eigenvalues lie strictly above lambda_+ = (1 + sqrt(p/L))^2.
    % Note: when p > L (our case), the smallest p - L sample eigenvalues are
    % zero. They are absorbed into the bulk and replaced with the bulk mean.
    p = size(C, 1);
    C_sym = 0.5*(C + C');
    [V, Dm] = eig(C_sym);
    eigs_v = real(diag(Dm));
    [eigs_sorted, idx] = sort(eigs_v, 'descend');
    V_sorted = V(:, idx);

    q = p / L_obs;
    lambda_plus = (1 + sqrt(q))^2;
    is_bulk = eigs_sorted < lambda_plus;
    bulk_eigs = eigs_sorted(is_bulk);
    bulk_eigs(bulk_eigs < 0) = 0;
    if isempty(bulk_eigs)
        bulk_mean = 0;
    else
        bulk_mean = mean(bulk_eigs);
    end
    eigs_clean = eigs_sorted;
    eigs_clean(is_bulk) = bulk_mean;
    eigs_clean(eigs_clean < 0) = 0;

    C_clean = V_sorted * diag(eigs_clean) * V_sorted';
    d = sqrt(abs(diag(C_clean)));
    d(d < eps) = eps;
    C_clean = C_clean ./ (d * d');
    C_clean = 0.5*(C_clean + C_clean');
    C_clean(1:p+1:end) = 0;
end

function W = detone_then_threshold(C, k, targetEdges, idx_i, idx_j, p)
    % Remove top-k eigencomponents, renormalize, take |.|, keep top edges.
    C_sym = 0.5*(C + C');
    [V, Dm] = eig(C_sym);
    eigs_v = real(diag(Dm));
    [eigs_sorted, idx] = sort(eigs_v, 'descend');
    V_sorted = V(:, idx);
    eigs_kept = eigs_sorted;
    eigs_kept(1:k) = 0;
    eigs_kept(eigs_kept < 0) = 0;
    C_res = V_sorted * diag(eigs_kept) * V_sorted';
    d = sqrt(abs(diag(C_res)));
    d(d < eps) = eps;
    C_det = C_res ./ (d * d');
    C_det = 0.5*(C_det + C_det');
    C_det(1:p+1:end) = 0;
    W = abs(C_det);
    W = top_k_edges_from_full(W, targetEdges, idx_i, idx_j);
end

% --------------------------- Diagnostic helpers -------------------------
function Q = unsigned_modularity(W, comm)
    % Newman modularity for an unsigned (non-negative) weighted graph.
    %   Q = sum_c [ W_cc / 2m  -  (k_c / 2m)^2 ]
    n = size(W, 1);
    k = sum(W, 2);
    m2 = sum(k);
    if m2 < eps; Q = 0; return; end
    Q = 0;
    uc = unique(comm);
    for i = 1:numel(uc)
        c = uc(i);
        in_c = (comm == c);
        Wcc = sum(sum(W(in_c, in_c)));
        kc  = sum(k(in_c));
        Q = Q + Wcc/m2 - (kc/m2)^2;
    end
end

function c = cosine_sim(a, b)
    den = norm(a) * norm(b);
    if den < eps; c = NaN; else; c = (a(:)' * b(:)) / den; end
end

function frac = largest_component_fraction(adj)
    p = size(adj, 1);
    if p == 0; frac = 0; return; end
    adj_sym = adj | adj';
    G = graph(adj_sym);
    bins = conncomp(G);
    if isempty(bins); frac = 0; return; end
    sz = histcounts(double(bins), 0.5:1:(double(max(bins))+0.5));
    frac = max(sz) / p;
end

% --------------------------- Plotting helpers ---------------------------
function plot_six_with_sectors(Y, idx_i, idx_j, p, sectorOrder, sectorNames, ...
        boundaries, blockMid, sectorColors, diagT, methodName, cfg, savePath)

    Tgraph = size(Y, 2);
    ns = min(cfg.numSnapshotPlots, Tgraph);
    snapIdx = unique(round(linspace(1, Tgraph, ns)));
    while numel(snapIdx) < ns
        snapIdx = unique([snapIdx, Tgraph]);
    end
    snapIdx = snapIdx(1:min(ns, numel(snapIdx)));

    vals = Y(:);
    vals = vals(isfinite(vals) & vals > 0);
    if isempty(vals)
        cmax = 1;
    else
        cmax = quantile(vals, cfg.plotQuantileAbs);
        if isempty(cmax) || ~isfinite(cmax) || cmax <= 0
            cmax = max(vals);
        end
        if isempty(cmax) || cmax <= 0; cmax = 1; end
    end

    nS = numel(sectorNames);
    strip_w = 3.5;  % width (in matrix units) of colored sector strip

    fig = figure('Visible', 'off', 'Color', 'w', 'Position', [50 50 2400 580]);
    tl = tiledlayout(1, numel(snapIdx), 'Padding', 'compact', 'TileSpacing', 'compact');

    for k = 1:numel(snapIdx)
        m = snapIdx(k);
        W = zeros(p, p);
        W(sub2ind([p,p], idx_i, idx_j)) = Y(:, m);
        W = W + W';
        Wp = W(sectorOrder, sectorOrder);

        ax = nexttile;
        hold on;

        % Heatmap (use imagesc so axes match matrix coords)
        imagesc(ax, 1:p, 1:p, Wp);
        colormap(ax, parula(256));
        caxis(ax, [0, cmax]);

        % Colored sector strips along top and left
        for ss = 1:nS
            if ss == 1
                x_start = 0.5;
            else
                x_start = boundaries(ss-1);
            end
            if ss == nS
                x_end = p + 0.5;
            else
                x_end = boundaries(ss);
            end
            % Top strip (just above heatmap)
            patch(ax, [x_start, x_end, x_end, x_start], ...
                  [-strip_w-0.5, -strip_w-0.5, -0.5, -0.5], ...
                  sectorColors(ss,:), 'EdgeColor', 'k', 'LineWidth', 0.3);
            % Left strip (just left of heatmap)
            patch(ax, [-strip_w-0.5, -0.5, -0.5, -strip_w-0.5], ...
                  [x_start, x_start, x_end, x_end], ...
                  sectorColors(ss,:), 'EdgeColor', 'k', 'LineWidth', 0.3);
        end

        % Sector boundary lines on heatmap
        for bb = boundaries
            plot(ax, [0.5, p+0.5], [bb, bb], 'k-', 'LineWidth', 0.4);
            plot(ax, [bb, bb], [0.5, p+0.5], 'k-', 'LineWidth', 0.4);
        end

        hold off;
        set(ax, 'YDir', 'reverse');
        xlim(ax, [-strip_w-1, p+0.5]);
        ylim(ax, [-strip_w-1, p+0.5]);
        axis(ax, 'image');
        axis(ax, 'off');

        title(ax, sprintf('m=%d  |  %s', m, datestr(diagT.mid_date(m), 'yyyy-mm-dd')), ...
            'FontSize', 11, 'FontWeight','bold');
    end

    cb = colorbar;
    cb.Layout.Tile = 'east';
    ylabel(cb, '|weight|', 'FontSize', 10);

    sgtitle(sprintf('%s  |  %d snapshots  |  rows/cols sorted by sector  |  caxis=[0, %.3g]', ...
        strrep(methodName, '_', '\_'), numel(snapIdx), cmax), 'FontWeight', 'bold');

    save_figure(fig, savePath, cfg.saveDPI);
    close(fig);
end

function plot_method_timeseries(diagT, methodName, savePath)
    fig = figure('Visible','off','Color','w','Position',[80 80 1400 900]);
    tiledlayout(3, 2, 'Padding','compact','TileSpacing','compact');
    x = 1:height(diagT);

    nexttile;
    plot(x, diagT.density, 'LineWidth', 1.5); grid on; box on;
    ylabel('density'); xlabel('window'); title('Edge density');

    nexttile;
    plot(x, diagT.isolated_frac, 'LineWidth', 1.5); hold on;
    plot(x, 1 - diagT.largest_comp_frac, 'LineWidth', 1.5);
    grid on; box on;
    ylabel('fraction'); xlabel('window');
    title('Isolated-node fraction and 1 - largest-component fraction');
    legend({'isolated fraction', '1 - largest-comp frac'}, 'Location','best');

    nexttile;
    plot(x, diagT.modularity, 'LineWidth', 1.5); grid on; box on;
    ylabel('modularity'); xlabel('window'); title('Sector-based unsigned modularity');

    nexttile;
    plot(x, diagT.within_over_between, 'LineWidth', 1.5); hold on;
    yline(1, '--');
    grid on; box on;
    ylabel('ratio'); xlabel('window'); title('Within / between sector edge weight ratio');

    nexttile;
    plot(x, diagT.consec_cosine, 'LineWidth', 1.5); grid on; box on;
    ylabel('cosine'); xlabel('window'); title('Consecutive cosine similarity');

    nexttile;
    plot(x, diagT.support_jaccard, 'LineWidth', 1.5); grid on; box on;
    ylabel('Jaccard'); xlabel('window'); title('Consecutive support Jaccard');

    sgtitle(sprintf('Diagnostics: %s', strrep(methodName, '_', '\_')), 'FontWeight', 'bold');
    save_figure(fig, savePath, 200);
    close(fig);
end

function plot_cross_method_comparison(crossSummary, savePath)
    fig = figure('Visible','off','Color','w','Position',[50 50 1700 1050]);
    tiledlayout(3, 3, 'Padding', 'compact', 'TileSpacing', 'compact');

    metrics = {'mean_density','mean_isolated_frac','mean_largest_comp_frac', ...
        'mean_modularity','mean_within_over_between', ...
        'mean_consec_cosine','mean_support_jaccard'};
    titles  = {'Mean density','Mean isolated fraction','Mean largest-component fraction', ...
        'Mean sector modularity','Mean within/between sector ratio', ...
        'Mean consecutive cosine','Mean support Jaccard'};

    cats = categorical(crossSummary.method, crossSummary.method);
    for k = 1:numel(metrics)
        nexttile;
        bar(cats, crossSummary.(metrics{k}));
        grid on; box on;
        title(titles{k}, 'FontSize', 11);
        xtickangle(45);
    end
    sgtitle('Cross-method preprocessing comparison', 'FontWeight', 'bold');
    save_figure(fig, savePath, 200);
    close(fig);
end

function plot_cross_method_timeseries(results, methodNames, savePath)
    nM = numel(methodNames);
    fig = figure('Visible','off','Color','w','Position',[50 50 1500 1000]);
    tiledlayout(3, 2, 'Padding', 'compact', 'TileSpacing', 'compact');

    colors = lines(nM);
    metrics = {'density','isolated_frac','modularity', ...
        'within_over_between','consec_cosine','support_jaccard'};
    titles  = {'Density','Isolated fraction','Sector modularity', ...
        'Within/between ratio','Consecutive cosine','Support Jaccard'};

    for mi = 1:numel(metrics)
        nexttile; hold on;
        for k = 1:nM
            field = matlab.lang.makeValidName(methodNames{k});
            d = results.(field).diagT;
            x = 1:height(d);
            plot(x, d.(metrics{mi}), '-', 'LineWidth', 1.2, 'Color', colors(k,:));
        end
        grid on; box on;
        xlabel('window'); ylabel(metrics{mi}, 'Interpreter','none');
        title(titles{mi});
        if mi == 1
            legend(strrep(methodNames, '_', '\_'), 'Location', 'eastoutside', 'FontSize', 8);
        end
    end
    sgtitle('Cross-method diagnostic time series', 'FontWeight', 'bold');
    save_figure(fig, savePath, 200);
    close(fig);
end

function save_sector_legend(sectorNames, sectorColors, savePath, dpi)
    n = numel(sectorNames);
    ncols = min(n, 3);
    nrows = ceil(n / ncols);
    fig = figure('Visible','off','Color','w','Position',[50 50 350*ncols 60*nrows + 60]);
    hold on;
    for ss = 1:n
        row = ceil(ss / ncols);
        col = ss - (row-1)*ncols;
        x = (col-1) * 5;
        y = -row;
        patch([x, x+0.6, x+0.6, x], [y, y, y+0.6, y+0.6], sectorColors(ss,:), ...
            'EdgeColor', 'k', 'LineWidth', 0.6);
        text(x + 0.8, y + 0.3, char(sectorNames(ss)), 'FontSize', 11, ...
            'VerticalAlignment', 'middle');
    end
    xlim([-0.5, ncols * 5]); ylim([-nrows - 0.5, 0.5]);
    axis off;
    title('GICS Sector legend', 'FontWeight', 'bold', 'FontSize', 12);
    save_figure(fig, savePath, dpi);
    close(fig);
end

function write_recommendation_report(crossSummary, cfg, path)
    fid = fopen(path, 'w');
    fprintf(fid, 'FINANCIAL PREPROCESSING COMPARISON REPORT\n');
    fprintf(fid, '==========================================\n\n');
    fprintf(fid, 'Common settings\n');
    fprintf(fid, '  Window length L      : %d trading days\n', cfg.windowLength);
    fprintf(fid, '  Step size s          : %d trading days\n', cfg.stepSize);
    fprintf(fid, '  Target edge density  : %.3f\n', cfg.targetDensity);
    fprintf(fid, '  Number of stocks p   : %d\n', cfg.numStocks);
    fprintf(fid, '  Correlation type     : %s\n', cfg.corrType);
    fprintf(fid, '\n');

    fprintf(fid, 'Methods compared:\n');
    fprintf(fid, '  01_baseline_abs       : Take |Pearson corr|, keep top-K edges by magnitude.\n');
    fprintf(fid, '  02_mantegna_mst       : MST on Mantegna distance d_ij = sqrt(2*(1 - rho_ij));\n');
    fprintf(fid, '                          weights on surviving edges = |rho|. Very sparse (p-1 edges).\n');
    fprintf(fid, '  03_mantegna_densified : MST + extra edges by |rho| until target density.\n');
    fprintf(fid, '  04_mp_filtered        : Replace Marchenko-Pastur bulk eigenvalues with bulk mean,\n');
    fprintf(fid, '                          renormalize to a valid correlation, then |.|, then threshold.\n');
    fprintf(fid, '  05_detone_1pc         : Remove top-1 eigencomponent (market mode), renormalize,\n');
    fprintf(fid, '                          take |.|, then threshold.\n');
    fprintf(fid, '  06_detone_2pc         : Same as 05 but remove top-2 eigencomponents.\n');
    fprintf(fid, '  07_detone_3pc         : Same as 05 but remove top-3 eigencomponents.\n');
    fprintf(fid, '\n');

    fprintf(fid, 'Cross-method results (mean over windows):\n\n');
    fprintf(fid, '%-24s | %7s | %8s | %9s | %8s | %9s | %8s | %9s\n', ...
        'method','density','isolated','largestCC','modular','w/b ratio','consCos','suppJac');
    fprintf(fid, '%s\n', repmat('-', 1, 116));
    for k = 1:height(crossSummary)
        fprintf(fid, '%-24s | %7.4f | %8.4f | %9.4f | %8.4f | %9.4f | %8.4f | %9.4f\n', ...
            crossSummary.method{k}, ...
            crossSummary.mean_density(k), ...
            crossSummary.mean_isolated_frac(k), ...
            crossSummary.mean_largest_comp_frac(k), ...
            crossSummary.mean_modularity(k), ...
            crossSummary.mean_within_over_between(k), ...
            crossSummary.mean_consec_cosine(k), ...
            crossSummary.mean_support_jaccard(k));
    end

    fprintf(fid, '\nInterpretation guide\n');
    fprintf(fid, '--------------------\n');
    fprintf(fid, '- mean_modularity: higher = clearer GICS-sector community structure preserved.\n');
    fprintf(fid, '  This is the most direct sanity check that the graph is financially meaningful.\n');
    fprintf(fid, '- mean_within_over_between: higher = within-sector edge weights dominate.\n');
    fprintf(fid, '- mean_consec_cosine: smoothness between consecutive windows. Too low (<0.5) =\n');
    fprintf(fid, '  jumpy/noisy. Too high (>0.99) = trivially smooth from heavy window overlap.\n');
    fprintf(fid, '- mean_support_jaccard: stability of which edges are active. Same caveats.\n');
    fprintf(fid, '- mean_isolated_frac: nodes with degree zero. High = sparsification too aggressive.\n');
    fprintf(fid, '- mean_largest_comp_frac: should be near 1.0 so the graph stays connected.\n');
    fprintf(fid, '\n');

    [~, bestMod] = max(crossSummary.mean_modularity);
    [~, bestRatio] = max(crossSummary.mean_within_over_between);
    [~, bestStable] = max(crossSummary.mean_support_jaccard);
    fprintf(fid, 'Top by sector modularity        : %s (%.4f)\n', ...
        crossSummary.method{bestMod}, crossSummary.mean_modularity(bestMod));
    fprintf(fid, 'Top by within/between ratio     : %s (%.3f)\n', ...
        crossSummary.method{bestRatio}, crossSummary.mean_within_over_between(bestRatio));
    fprintf(fid, 'Top by support stability (Jacc) : %s (%.3f)\n', ...
        crossSummary.method{bestStable}, crossSummary.mean_support_jaccard(bestStable));
    fprintf(fid, '\nNote on detoning\n');
    fprintf(fid, '----------------\n');
    fprintf(fid, 'Detoning removes the top-k eigencomponents of the correlation matrix.\n');
    fprintf(fid, 'For financial data the top-1 component is essentially the market mode and\n');
    fprintf(fid, 'usually inflates inter-sector correlations. Removing 1-3 components is the\n');
    fprintf(fid, 'standard range (Laloux et al. 1999; MacMahon & Garlaschelli 2015). Going\n');
    fprintf(fid, 'beyond 3 typically erodes legitimate sector signal as well.\n');
    fprintf(fid, '\nNote on Mantegna MST / PMFG family\n');
    fprintf(fid, '-----------------------------------\n');
    fprintf(fid, 'The pure MST is very sparse (p-1 edges) and density << 0.10, so it cannot\n');
    fprintf(fid, 'be compared at the same density as the others. mantegna_densified adds the\n');
    fprintf(fid, 'next-strongest |corr| edges on top of the MST backbone until target density,\n');
    fprintf(fid, 'which is a practical stand-in for a PMFG-like filtration.\n');

    fclose(fid);
end

function save_figure(fig, path, dpi)
    folder = fileparts(path);
    if ~isempty(folder) && ~exist(folder, 'dir'); mkdir(folder); end
    try
        exportgraphics(fig, path, 'Resolution', dpi);
    catch
        print(fig, path, '-dpng', sprintf('-r%d', dpi));
    end
end
