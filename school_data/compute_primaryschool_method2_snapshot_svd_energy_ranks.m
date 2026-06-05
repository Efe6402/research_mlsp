function compute_primaryschool_method2_snapshot_svd_energy_ranks()
%COMPUTE_PRIMARYSCHOOL_METHOD2_SNAPSHOT_SVD_ENERGY_RANKS
% Method 2 only: per-snapshot SVD energy ranks for the Primary School data.
%
% This script loads the primary-school temporal adjacency sequence, computes
% the singular-value energy rank of each adjacency snapshot independently,
% and prints candidate BTD block ranks for 80%, 90%, 95%, and 99% energy.
%
% Expected data file, following the existing primary-school scripts:
%   PrimarySchoolTN_SecondDay_WeightedMean_13min.mat
%
% The script first looks in the current folder. If the file is not found, it
% searches recursively under the current folder.
%
% Outputs saved under:
%   primaryschool_method2_snapshot_svd_energy_ranks_<timestamp>/
%
% Main reported candidate L uses ceil(mean per-snapshot rank), which is a
% conservative integer choice.

clc; close all;

%% ----------------------------- USER CONFIG -----------------------------
cfg = struct();
cfg.sequenceFile = 'PrimarySchoolTN_SecondDay_WeightedMean_13min.mat';
cfg.energyLevels = [0.85 0.90 0.95];
cfg.saveOutputs = true;
cfg.makePlot = true;
cfg.saveDPI = 220;

%% ----------------------------- SETUP ----------------------------------
stamp = datestr(now, 'yyyymmdd_HHMMSS');
outDir = fullfile(pwd, ['primaryschool_method2_snapshot_svd_energy_ranks_' stamp]);
if cfg.saveOutputs && ~exist(outDir, 'dir')
    mkdir(outDir);
end

fprintf('\n============================================================\n');
fprintf('PRIMARY SCHOOL: METHOD 2 PER-SNAPSHOT SVD ENERGY RANKS\n');
fprintf('============================================================\n');

matFile = resolve_school_data_file(cfg.sequenceFile);
fprintf('Using school data file:\n  %s\n', matFile);

%% ----------------------------- LOAD DATA -------------------------------
X = load_temporal_network(matFile);
[N1,N2,T] = size(X);
if N1 ~= N2
    error('Loaded temporal network is not square: size = %s', mat2str(size(X)));
end
N = N1;

fprintf('Loaded temporal network: N=%d nodes, T=%d snapshots.\n', N, T);
fprintf('Energy levels: %s\n', mat2str(cfg.energyLevels));

%% -------------------- METHOD 2: PER-SNAPSHOT RANKS ---------------------
Q = numel(cfg.energyLevels);
ranks = zeros(T, Q);
froEnergy = zeros(T,1);
nonzeroEdges = zeros(T,1);

for t = 1:T
    Wt = clean_adjacency(X(:,:,t));
    nonzeroEdges(t) = nnz(triu(Wt,1) > 0);

    s = svd(Wt, 'econ');
    e = s.^2;
    froEnergy(t) = sum(e);

    if froEnergy(t) <= eps
        ranks(t,:) = 0;
        continue;
    end

    cumEnergy = cumsum(e) / froEnergy(t);
    for qi = 1:Q
        q = cfg.energyLevels(qi);
        ranks(t,qi) = find(cumEnergy >= q, 1, 'first');
    end
end

%% ----------------------------- SUMMARY ---------------------------------
meanRank = mean(ranks, 1);
ceilMeanRank = ceil(meanRank);
roundMeanRank = round(meanRank);
medianRank = median(ranks, 1);
minRank = min(ranks, [], 1);
maxRank = max(ranks, [], 1);
stdRank = std(ranks, 0, 1);

energyPercent = 100 * cfg.energyLevels(:);
summaryT = table(energyPercent, meanRank(:), ceilMeanRank(:), roundMeanRank(:), ...
    medianRank(:), minRank(:), maxRank(:), stdRank(:), ...
    'VariableNames', {'EnergyPercent','MeanRank','CeilMeanRank_candidateL', ...
    'RoundMeanRank','MedianRank','MinRank','MaxRank','StdRank'});

fprintf('\nMethod 2 summary: per-snapshot SVD energy rank averaged over snapshots.\n');
fprintf('Candidate L is reported as ceil(mean rank).\n\n');
disp(summaryT);

fprintf('\nCandidate BTD block sizes from Method 2:\n');
for qi = 1:Q
    fprintf('  L_%02d = %d   (mean rank %.3f, median %.3f, range [%d,%d])\n', ...
        round(100*cfg.energyLevels(qi)), ceilMeanRank(qi), meanRank(qi), ...
        medianRank(qi), minRank(qi), maxRank(qi));
end

%% -------------------------- PER-SNAPSHOT CSV ---------------------------
snapT = table((1:T).', froEnergy, nonzeroEdges, ...
    'VariableNames', {'Snapshot','FrobeniusEnergy','NonzeroUpperTriEdges'});
for qi = 1:Q
    varName = sprintf('Rank_%02d', round(100*cfg.energyLevels(qi)));
    snapT.(varName) = ranks(:,qi);
end

if cfg.saveOutputs
    writetable(summaryT, fullfile(outDir, 'method2_per_snapshot_svd_energy_rank_summary.csv'));
    writetable(snapT, fullfile(outDir, 'method2_per_snapshot_svd_energy_ranks_by_snapshot.csv'));
    save(fullfile(outDir, 'method2_per_snapshot_svd_energy_rank_results.mat'), ...
        'cfg', 'matFile', 'N', 'T', 'ranks', 'summaryT', 'snapT', ...
        'meanRank', 'ceilMeanRank', 'roundMeanRank', 'medianRank', ...
        'minRank', 'maxRank', 'stdRank', '-v7.3');

    fid = fopen(fullfile(outDir, 'method2_candidate_L_values.txt'), 'w');
    fprintf(fid, 'Primary School Method 2: per-snapshot SVD energy ranks\n');
    fprintf(fid, 'Data file: %s\n', matFile);
    fprintf(fid, 'N=%d, T=%d\n\n', N, T);
    fprintf(fid, 'Candidate L uses ceil(mean per-snapshot rank).\n\n');
    for qi = 1:Q
        fprintf(fid, 'L_%02d = %d   mean=%.6f   median=%.6f   min=%d   max=%d   std=%.6f\n', ...
            round(100*cfg.energyLevels(qi)), ceilMeanRank(qi), meanRank(qi), ...
            medianRank(qi), minRank(qi), maxRank(qi), stdRank(qi));
    end
    fclose(fid);
end

%% ------------------------------- PLOT ----------------------------------
if cfg.makePlot
    fig = figure('Visible','off','Color','w','Position',[80 80 1100 520]);
    hold on;
    for qi = 1:Q
        plot(1:T, ranks(:,qi), '-o', 'LineWidth', 1.5, 'MarkerSize', 4);
    end
    grid on; box on;
    xlabel('snapshot');
    ylabel('per-snapshot SVD energy rank');
    title('Primary School: Method 2 per-snapshot SVD energy ranks');
    legend(arrayfun(@(q) sprintf('%d%% energy', round(100*q)), cfg.energyLevels, ...
        'UniformOutput', false), 'Location','best');
    set(gca, 'FontSize', 12, 'LineWidth', 1);

    if cfg.saveOutputs
        save_figure(fig, fullfile(outDir, 'method2_per_snapshot_svd_energy_ranks.png'), cfg.saveDPI);
    else
        set(fig, 'Visible', 'on');
    end
    close(fig);
end

if cfg.saveOutputs
    fprintf('\nSaved outputs to:\n  %s\n', outDir);
end
fprintf('\nDone.\n');
end

%% ========================================================================
%% Local helper functions
%% ========================================================================

function matFile = resolve_school_data_file(sequenceFile)
if isfile(sequenceFile)
    matFile = which(sequenceFile);
    if isempty(matFile)
        matFile = fullfile(pwd, sequenceFile);
    end
    return;
end

D = dir(fullfile(pwd, '**', sequenceFile));
D = D(~[D.isdir]);
if isempty(D)
    error(['Cannot find %s. Put this script in the same folder as the ', ...
        'Primary School .mat file, or run it from a parent folder.'], sequenceFile);
end

matFile = fullfile(D(1).folder, D(1).name);
if numel(D) > 1
    fprintf('Warning: found multiple matching data files. Using the first one:\n  %s\n', matFile);
end
end

function X = load_temporal_network(matFile)
S = load(matFile);
fields = fieldnames(S);

if isfield(S, 'W_Cube2')
    raw = S.W_Cube2;
elseif isfield(S, 'W_Cube')
    raw = S.W_Cube;
else
    raw = [];
    for k = 1:numel(fields)
        val = S.(fields{k});
        if iscell(val)
            if ~isempty(val) && isnumeric(val{1}) && size(val{1},1) == size(val{1},2)
                raw = val;
                fprintf('Using cell variable %s from %s\n', fields{k}, matFile);
                break;
            end
        elseif isnumeric(val) && ndims(val) >= 2
            sz = size(val);
            if (ndims(val) == 3 && (sz(1) == sz(2) || sz(2) == sz(3))) || ...
               (ismatrix(val) && sz(1) == sz(2))
                raw = val;
                fprintf('Using numeric variable %s from %s\n', fields{k}, matFile);
                break;
            end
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
    if ismatrix(raw) && sz(1) == sz(2)
        X = clean_adjacency(raw);
        X = reshape(X, sz(1), sz(2), 1);
    elseif ndims(raw) == 3 && sz(1) == sz(2)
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
Xt = double(Xt);
Xt(~isfinite(Xt)) = 0;
Xt = 0.5 * (Xt + Xt.');
Xt(1:size(Xt,1)+1:end) = 0;
Xt(Xt < 0 & Xt > -1e-12) = 0;
if any(Xt(:) < -1e-10)
    warning('Detected negative entries. Clipping to zero for unsigned rank diagnostic.');
    Xt = max(Xt, 0);
end
end

function save_figure(fig, path, dpi)
folder = fileparts(path);
if ~isempty(folder) && ~exist(folder, 'dir')
    mkdir(folder);
end
try
    exportgraphics(fig, path, 'Resolution', dpi);
catch
    print(fig, path, '-dpng', sprintf('-r%d', dpi));
end
end
