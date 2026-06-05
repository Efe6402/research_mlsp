function select_L_finance01_baseline_abs_snapshot_svd_only()
%SELECT_L_FINANCE01_BASELINE_ABS_SNAPSHOT_SVD_ONLY
% =========================================================================
% Purpose
%   Select candidate BTD block ranks L for the finance 01_baseline_abs
%   temporal adjacency sequence using ONLY:
%
%   Per-snapshot SVD energy rank
%       For each adjacency snapshot W_t, compute the smallest rank L_q(t)
%       whose squared singular values explain energy level q. Then summarize
%       the ranks across time by mean, ceil(mean), median, min, and max.
%
% This script intentionally does NOT run:
%   - mode-1 tensor unfolding SVD rank,
%   - Tensorlab / LL1 / BTD fit-vs-L sweeps,
%   - any preprocessing method construction.
%
% Expected input
%   A finance preprocessing output folder containing:
%       01_baseline_abs/adjacency_sequence.mat
%
% The MAT file should contain Y and preferably idx_i, idx_j, and mid_date.
%
% Outputs
%   snapshot_SVD_rank_01_baseline_abs_<timestamp>/
%       snapshot_energy_rank_summary.csv
%       snapshot_energy_ranks_by_time.csv
%       snapshot_energy_rank_diagnostics.png
%       snapshot_singular_values_long.csv
%       snapshot_rank_workspace.mat
% =========================================================================

clearvars -except dummy; %#ok<NASGU>
clc; close all force;
set(groot,'DefaultFigureVisible','off');
set(0,'DefaultFigureVisible','off');

%% ============================= USER CONFIG ==============================
cfg = struct();

% Option 1: set this to the parent folder containing 01_baseline_abs.
% Example:
% cfg.baseDir = '/path/to/finance_preprocessing_comparison_20260518_104822';
%
% Option 2: leave empty to auto-detect the newest finance_preprocessing_comparison_*
% folder under pwd or its parent that contains 01_baseline_abs/adjacency_sequence.mat.
cfg.baseDir = '';

cfg.methodSub = '01_baseline_abs';
cfg.energyLevels = [0.85 0.90 0.95 0.99];
cfg.zeroTol = 1e-12;
cfg.plotDPI = 220;

%% =========================== RESOLVE INPUT ==============================
[cfg.baseDir, matPath] = resolve_adjacency_sequence_path(cfg);

fprintf('\n============================================================\n');
fprintf('Per-snapshot SVD energy-rank selection only\n');
fprintf('============================================================\n');
fprintf('Base directory:\n  %s\n', cfg.baseDir);
fprintf('Method folder:\n  %s\n', cfg.methodSub);
fprintf('Input MAT:\n  %s\n', matPath);

S = load(matPath);
assert(isfield(S,'Y'), 'Loaded MAT file must contain variable Y.');
Y = double(S.Y);
Y(~isfinite(Y)) = 0;

[N, idx_i, idx_j] = infer_graph_indices(S, Y);
E = numel(idx_i);
T = size(Y,2);
assert(size(Y,1)==E, 'Y has %d rows but inferred upper-triangular E=%d.', size(Y,1), E);

fprintf('\nLoaded adjacency sequence:\n');
fprintf('  N       = %d\n', N);
fprintf('  E       = %d\n', E);
fprintf('  T       = %d\n', T);
fprintf('  density = %.6f mean active edges / E\n', mean(sum(Y > cfg.zeroTol,1))/E);

%% ============================ OUTPUT DIR ================================
stamp = datestr(now, 'yyyymmdd_HHMMSS');
outDir = fullfile(cfg.baseDir, ['snapshot_SVD_rank_' cfg.methodSub '_' stamp]);
if ~exist(outDir, 'dir'); mkdir(outDir); end

diary(fullfile(outDir, 'run_log.txt'));
fprintf('\nOutput directory:\n  %s\n', outDir);

%% ===================== PER-SNAPSHOT SVD ENERGY RANK =====================
fprintf('\nComputing per-snapshot SVD energy ranks...\n');
nQ = numel(cfg.energyLevels);
rankByT = zeros(T, nQ);

singularRows = {};

for t = 1:T
    Wt = edge_vector_to_symmat(Y(:,t), idx_i, idx_j, N);
    Wt = clean_adjacency(Wt);

    svals = svd(Wt, 'econ');
    svals = abs(double(svals(:)));
    cumEnergy = cumulative_energy(svals);
    rankByT(t,:) = ranks_at_energy(cumEnergy, cfg.energyLevels);

    totalEnergy = sum(svals.^2);
    for ell = 1:numel(svals)
        if totalEnergy > eps
            efrac = svals(ell)^2 / totalEnergy;
            ecum = cumEnergy(ell);
        else
            efrac = 0;
            ecum = 0;
        end
        singularRows(end+1,:) = {t, ell, svals(ell), ... %#ok<AGROW>
            svals(ell)/max(svals(1), eps), efrac, ecum};
    end
end

%% ========================== SUMMARY TABLE ===============================
snapSummary = table();
snapSummary.energyLevel = cfg.energyLevels(:);
snapSummary.meanRank    = mean(rankByT,1)';
snapSummary.ceilMeanL   = ceil(mean(rankByT,1))';
snapSummary.medianRank  = median(rankByT,1)';
snapSummary.roundMeanL  = round(mean(rankByT,1))';
snapSummary.minRank     = min(rankByT,[],1)';
snapSummary.maxRank     = max(rankByT,[],1)';
snapSummary.stdRank     = std(rankByT,0,1)';

summaryPath = fullfile(outDir, 'snapshot_energy_rank_summary.csv');
writetable(snapSummary, summaryPath);

fprintf('\nSnapshot SVD energy-rank summary:\n');
disp(snapSummary);

%% ======================= PER-SNAPSHOT TABLE =============================
rankByTTable = array2table(rankByT, 'VariableNames', energy_var_names(cfg.energyLevels));
rankByTTable.snapshot = (1:T)';
rankByTTable = movevars(rankByTTable, 'snapshot', 'Before', 1);

if isfield(S,'mid_date')
    try
        rankByTTable.mid_date = S.mid_date(:);
        rankByTTable = movevars(rankByTTable, 'mid_date', 'After', 'snapshot');
    catch
        warning('mid_date was present but could not be attached to the rank table.');
    end
end

rankByTimePath = fullfile(outDir, 'snapshot_energy_ranks_by_time.csv');
writetable(rankByTTable, rankByTimePath);

%% ======================= SINGULAR VALUE TABLE ===========================
singularTable = cell2table(singularRows, 'VariableNames', { ...
    'snapshot', 'singular_index', 'singular_value', ...
    'singular_value_relative_to_top', 'energy_fraction', 'cumulative_energy'});
singularPath = fullfile(outDir, 'snapshot_singular_values_long.csv');
writetable(singularTable, singularPath);

%% =============================== PLOTS ==================================
plot_snapshot_ranks(rankByT, cfg.energyLevels, ...
    fullfile(outDir, 'snapshot_energy_rank_diagnostics.png'), cfg.plotDPI);

%% =============================== SAVE ===================================
save(fullfile(outDir, 'snapshot_rank_workspace.mat'), ...
    'cfg','matPath','N','E','T','Y','idx_i','idx_j', ...
    'snapSummary','rankByT','rankByTTable','singularTable','-v7.3');

fprintf('\nSaved outputs:\n');
fprintf('  %s\n', summaryPath);
fprintf('  %s\n', rankByTimePath);
fprintf('  %s\n', singularPath);
fprintf('  %s\n', fullfile(outDir, 'snapshot_energy_rank_diagnostics.png'));
fprintf('  %s\n', fullfile(outDir, 'snapshot_rank_workspace.mat'));
fprintf('\nDONE.\n');

diary off;
set(groot,'DefaultFigureVisible','on');
set(0,'DefaultFigureVisible','on');
end

%% =========================================================================
%% LOCAL FUNCTIONS
%% =========================================================================

function [baseDir, matPath] = resolve_adjacency_sequence_path(cfg)
if isfield(cfg,'baseDir') && ~isempty(cfg.baseDir)
    baseDir = cfg.baseDir;
    matPath = fullfile(baseDir, cfg.methodSub, 'adjacency_sequence.mat');
    assert(isfolder(baseDir), 'cfg.baseDir does not exist:\n%s', baseDir);
    assert(isfile(matPath), 'Cannot find adjacency_sequence.mat at:\n%s', matPath);
    return;
end

candidates = {};
D0 = dir(fullfile(pwd, 'finance_preprocessing_comparison_*'));
D1 = dir(fullfile(fileparts(pwd), 'finance_preprocessing_comparison_*'));
D = [D0(:); D1(:)];
D = D([D.isdir]);

for i = 1:numel(D)
    bd = fullfile(D(i).folder, D(i).name);
    mp = fullfile(bd, cfg.methodSub, 'adjacency_sequence.mat');
    if isfile(mp)
        candidates{end+1,1} = bd; %#ok<AGROW>
        candidates{end,2} = mp; %#ok<AGROW>
        candidates{end,3} = D(i).datenum; %#ok<AGROW>
    end
end

if isempty(candidates)
    error(['Could not auto-detect a finance_preprocessing_comparison_* folder ', ...
           'with %s/adjacency_sequence.mat. Set cfg.baseDir manually.'], cfg.methodSub);
end

[~,ord] = sort(cell2mat(candidates(:,3)), 'descend');
baseDir = candidates{ord(1),1};
matPath = candidates{ord(1),2};
end

function [N, idx_i, idx_j] = infer_graph_indices(S, Y)
if isfield(S,'p')
    N = double(S.p);
elseif isfield(S,'N')
    N = double(S.N);
elseif isfield(S,'idx_i') && isfield(S,'idx_j')
    N = double(max(max(S.idx_i(:)), max(S.idx_j(:))));
else
    E = size(Y,1);
    Nfloat = (1 + sqrt(1 + 8*E))/2;
    N = round(Nfloat);
    if abs(N - Nfloat) > 1e-8
        error('Cannot infer N from E=%d.', E);
    end
end

if isfield(S,'idx_i') && isfield(S,'idx_j')
    idx_i = double(S.idx_i(:));
    idx_j = double(S.idx_j(:));
else
    [idx_i, idx_j] = find(triu(true(N),1));
end
end

function W = edge_vector_to_symmat(y, idx_i, idx_j, N)
W = zeros(N,N);
lin1 = sub2ind([N,N], idx_i, idx_j);
lin2 = sub2ind([N,N], idx_j, idx_i);
W(lin1) = y;
W(lin2) = y;
W(1:N+1:end) = 0;
end

function W = clean_adjacency(W)
W = double(W);
W(~isfinite(W)) = 0;
W = 0.5*(W + W.');
W(1:size(W,1)+1:end) = 0;
end

function e = cumulative_energy(s)
s = double(s(:));
den = sum(s.^2);
if den <= eps
    e = zeros(size(s));
else
    e = cumsum(s.^2) / den;
end
end

function Ls = ranks_at_energy(cumEnergy, qLevels)
Ls = zeros(1,numel(qLevels));
for ii = 1:numel(qLevels)
    q = qLevels(ii);
    hit = find(cumEnergy >= q, 1, 'first');
    if isempty(hit); hit = numel(cumEnergy); end
    Ls(ii) = hit;
end
end

function names = energy_var_names(qLevels)
names = strings(1,numel(qLevels));
for i = 1:numel(qLevels)
    names(i) = sprintf('L_%02d', round(100*qLevels(i)));
end
names = cellstr(names);
end

function plot_snapshot_ranks(rankByT, qLevels, savePath, dpi)
fig = figure('Visible','off','Color','w','Position',[100 100 1200 480]);
tiledlayout(1,2,'Padding','compact','TileSpacing','compact');

nexttile;
plot(rankByT, 'LineWidth', 1.3); grid on; box on;
xlabel('snapshot'); ylabel('energy rank');
legend(energy_var_names(qLevels), 'Location','best');
title('Per-snapshot SVD energy rank over time');

nexttile;
boxplot(rankByT, 'Labels', energy_var_names(qLevels)); grid on; box on;
ylabel('energy rank');
title('Distribution of per-snapshot ranks');

try
    exportgraphics(fig, savePath, 'Resolution', dpi);
catch
    print(fig, savePath, '-dpng', sprintf('-r%d', dpi));
end
close(fig);
end
