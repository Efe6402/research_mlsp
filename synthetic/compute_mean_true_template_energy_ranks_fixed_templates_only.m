function compute_mean_true_template_energy_ranks_90_99_stable_rank_fixed_only()
%COMPUTE_MEAN_TRUE_TEMPLATE_ENERGY_RANKS_90_99_STABLE_RANK_FIXED_ONLY
%
% Computes rank-style spectral diagnostics of the TRUE/generated templates
% only for:
%
%   synthetic_fixed_templates_F_B_20260526_150821
%      - expects synthetic_fixed_templates_F_B_data.mat
%
% For each dataset case and each true template A_r, the script computes:
%
%   energy_rank90(A_r) = smallest k such that
%       sum_{i=1}^k sigma_i(A_r)^2 / sum_i sigma_i(A_r)^2 >= 0.90
%
%   energy_rank99(A_r) = smallest k such that
%       sum_{i=1}^k sigma_i(A_r)^2 / sum_i sigma_i(A_r)^2 >= 0.99
%
%   stable_rank(A_r) = ||A_r||_F^2 / ||A_r||_2^2
%                    = sum_i sigma_i^2 / sigma_1^2
%
% It reports the MEAN across true templates only:
%
%   mean_energy_rank90 = mean_r energy_rank90(A_r)
%   mean_energy_rank99 = mean_r energy_rank99(A_r)
%   mean_stable_rank   = mean_r stable_rank(A_r)
%
% No max-rank summaries are computed or reported.
%
% Outputs:
%   mean_true_template_energy90_99_stable_rank_summary.csv
%   per_template_true_template_energy90_99_stable_rank.csv
%   singular_values_true_templates_long.csv
%   mean_true_template_energy90_99_stable_rank_results.mat
%
% Run:
%   compute_mean_true_template_energy_ranks_90_99_stable_rank_fixed_only

clc;
close all force;

cfg = struct();

% -------------------------------------------------------------------------
% User datasets: to be replaced by the used 
% -------------------------------------------------------------------------
cfg.datasetRoots = { ...
    'synthetic_fixed_templates_F_B_20260526_150821'};  %replace it with your own generated data 

cfg.energyLevels = [0.90 0.99];

stamp = datestr(now, 'yyyymmdd_HHMMSS');
outBase = fullfile(pwd, ['fixed_templates_true_template_rank_energy90_99_stable_' stamp]);
if ~exist(outBase, 'dir'); mkdir(outBase); end

diary(fullfile(outBase, 'run_log.txt'));

fprintf('\n============================================================\n');
fprintf('Fixed-template true-template rank diagnostics: energy 90/99 + stable rank\n');
fprintf('============================================================\n');
fprintf('Output directory:\n  %s\n', outBase);

summaryRows = {};
perTemplateRows = {};
singularRows = {};

for didx = 1:numel(cfg.datasetRoots)
    rootName = cfg.datasetRoots{didx};
    rootDir = resolve_dir(rootName);

    fprintf('\n############################################################\n');
    fprintf('Dataset root %d/%d:\n  %s\n', didx, numel(cfg.datasetRoots), rootDir);
    fprintf('############################################################\n');

    cases = discover_dataset_cases(rootDir, cfg);

    for cidx = 1:numel(cases)
        ds = cases(cidx);

        fprintf('\n--- Case %d/%d: %s ---\n', cidx, numel(cases), ds.caseName);
        fprintf('MAT file:\n  %s\n', ds.matFile);

        trueData = load_true_templates_from_mat(ds.matFile, ds.datasetName, ds.caseName);

        fprintf('Loaded true templates: N=%d, E=%d, R=%d\n', ...
            trueData.N, trueData.E, trueData.R);

        perCaseEnergy90 = zeros(trueData.R, 1);
        perCaseEnergy99 = zeros(trueData.R, 1);
        perCaseStable   = zeros(trueData.R, 1);

        for r = 1:trueData.R
            M = clean_template_matrix(trueData.Amats(:,:,r));
            s = svd(M);
            s = abs(s(:));

            energyRank90 = energy_rank_from_singulars(s, 0.90);
            energyRank99 = energy_rank_from_singulars(s, 0.99);
            stableRank   = stable_rank_from_singulars(s);

            perCaseEnergy90(r) = energyRank90;
            perCaseEnergy99(r) = energyRank99;
            perCaseStable(r)   = stableRank;

            frob = sqrt(sum(s.^2));
            nuclearVal = sum(s);
            exactRankMatlab = rank(M);

            perTemplateRows(end+1,:) = { ...
                string(trueData.datasetName), ...
                string(trueData.caseName), ...
                string(trueData.sourceFile), ...
                trueData.N, trueData.E, trueData.R, r, ...
                energyRank90, energyRank99, stableRank, ...
                frob, nuclearVal, exactRankMatlab}; %#ok<AGROW>

            totalEnergy = sum(s.^2);
            if totalEnergy <= eps
                cumEnergy = zeros(size(s));
            else
                cumEnergy = cumsum(s.^2) / totalEnergy;
            end

            for k = 1:numel(s)
                singularRows(end+1,:) = { ...
                    string(trueData.datasetName), ...
                    string(trueData.caseName), ...
                    r, k, s(k), ...
                    s(k)/max(s(1), eps), ...
                    s(k)^2/max(totalEnergy, eps), ...
                    cumEnergy(k)}; %#ok<AGROW>
            end
        end

        meanEnergy90 = mean(perCaseEnergy90);
        meanEnergy99 = mean(perCaseEnergy99);
        meanStable   = mean(perCaseStable);

        fprintf('Mean energy-rank 90%% over templates: %.6g\n', meanEnergy90);
        fprintf('Mean energy-rank 99%% over templates: %.6g\n', meanEnergy99);
        fprintf('Mean stable rank over templates:      %.6g\n', meanStable);

        summaryRows(end+1,:) = { ...
            string(trueData.datasetName), ...
            string(trueData.caseName), ...
            string(trueData.sourceFile), ...
            trueData.N, trueData.E, trueData.R, ...
            meanEnergy90, meanEnergy99, meanStable}; %#ok<AGROW>
    end
end

% -------------------------------------------------------------------------
% Write outputs
% -------------------------------------------------------------------------
summaryTable = cell2table(summaryRows, 'VariableNames', { ...
    'dataset', 'case_name', 'source_file', ...
    'N', 'E', 'num_templates', ...
    'mean_energy_rank90', 'mean_energy_rank99', 'mean_stable_rank'});

perTemplateTable = cell2table(perTemplateRows, 'VariableNames', { ...
    'dataset', 'case_name', 'source_file', ...
    'N', 'E', 'num_templates', 'template_index', ...
    'energy_rank90', 'energy_rank99', 'stable_rank', ...
    'frobenius_norm', 'nuclear_norm', 'matlab_exact_rank'});

singularTable = cell2table(singularRows, 'VariableNames', { ...
    'dataset', 'case_name', 'template_index', 'singular_index', ...
    'singular_value', 'singular_value_relative_to_top', ...
    'energy_fraction', 'cumulative_energy'});

summaryPath = fullfile(outBase, 'mean_true_template_energy90_99_stable_rank_summary.csv');
perTemplatePath = fullfile(outBase, 'per_template_true_template_energy90_99_stable_rank.csv');
singularPath = fullfile(outBase, 'singular_values_true_templates_long.csv');
matPath = fullfile(outBase, 'mean_true_template_energy90_99_stable_rank_results.mat');

writetable(summaryTable, summaryPath);
writetable(perTemplateTable, perTemplatePath);
writetable(singularTable, singularPath);

save(matPath, 'cfg', 'summaryTable', 'perTemplateTable', 'singularTable', '-v7.3');

fprintf('\n============================================================\n');
fprintf('DONE. Saved:\n');
fprintf('  %s\n', summaryPath);
fprintf('  %s\n', perTemplatePath);
fprintf('  %s\n', singularPath);
fprintf('  %s\n', matPath);
fprintf('============================================================\n');

diary off;

end

%% ========================================================================
% Dataset discovery
%% ========================================================================
function cases = discover_dataset_cases(rootDir, cfg)

[~, rootName] = fileparts(rootDir);
cases = struct('datasetName', {}, 'caseName', {}, 'matFile', {});

% Fixed-template F+B style.
fixedMat = fullfile(rootDir, 'synthetic_fixed_templates_F_B_data.mat');
if isfile(fixedMat)
    cases(1).datasetName = rootName;
    cases(1).caseName = 'fixed_templates_F_B';
    cases(1).matFile = fixedMat;
    return;
end

% R=3 fixed-template style, if present.
fixedR3Mat = fullfile(rootDir, 'synthetic_fixed_templates_R3_F_B_data.mat');
if isfile(fixedR3Mat)
    cases(1).datasetName = rootName;
    cases(1).caseName = 'fixed_templates_R3_F_B';
    cases(1).matFile = fixedR3Mat;
    return;
end

% Generic fallback: try to find fixed-template MAT files recursively.
D2 = dir(fullfile(rootDir, '**', 'synthetic_fixed_templates_F_B_data.mat'));
D3 = dir(fullfile(rootDir, '**', 'synthetic_fixed_templates_R3_F_B_data.mat'));
D = [D2(:); D3(:)];

for i = 1:numel(D)
    matFile = fullfile(D(i).folder, D(i).name);
    relCase = erase(D(i).folder, [rootDir filesep]);
    if strcmp(relCase, D(i).folder)
        relCase = D(i).name;
    end
    cases(end+1).datasetName = rootName; %#ok<AGROW>
    cases(end).caseName = relCase;
    cases(end).matFile = matFile;
end

if isempty(cases)
    error('Could not find a known synthetic data MAT file under:\n  %s', rootDir);
end

end

%% ========================================================================
% Load true templates
%% ========================================================================
function trueData = load_true_templates_from_mat(matFile, datasetName, caseName)

S = load(matFile);

[N, E, idx_i, idx_j] = infer_dimensions_and_edges(S);
[Aedges, Amats] = extract_true_templates(S, N, idx_i, idx_j);

trueData = struct();
trueData.datasetName = datasetName;
trueData.caseName = caseName;
trueData.sourceFile = matFile;
trueData.N = N;
trueData.E = E;
trueData.idx_i = idx_i;
trueData.idx_j = idx_j;
trueData.Aedges = Aedges;
trueData.Amats = Amats;
trueData.R = size(Aedges, 2);

end

function [N, E, idx_i, idx_j] = infer_dimensions_and_edges(S)

if isfield(S, 'idx_i') && isfield(S, 'idx_j')
    idx_i = double(S.idx_i(:));
    idx_j = double(S.idx_j(:));
elseif isfield(S, 'iu') && isfield(S, 'ju')
    idx_i = double(S.iu(:));
    idx_j = double(S.ju(:));
else
    idx_i = [];
    idx_j = [];
end

N = [];
E = [];

% Prefer direct N if saved.
if isfield(S, 'N')
    N = double(S.N);
end

% Infer from edge matrices if possible.
edgeFields = {'Aedges', 'A_true', 'Atrue'};
for fidx = 1:numel(edgeFields)
    f = edgeFields{fidx};
    if isfield(S, f)
        A = double(S.(f));
        if ismatrix(A) && ~isempty(A)
            if isempty(N)
                nCandidate = infer_N_from_E(size(A,1));
                if ~isnan(nCandidate)
                    N = nCandidate;
                    E = size(A,1);
                    break;
                end
            else
                if size(A,1) == N*(N-1)/2
                    E = size(A,1);
                    break;
                end
            end
        elseif ndims(A) == 3 && size(A,1) == size(A,2)
            N = size(A,1);
            E = N*(N-1)/2;
            break;
        end
    end
end

% Infer from template matrices if needed.
if isempty(N)
    matFields = {'A1_mat', 'A2_mat', 'A3_mat'};
    for fidx = 1:numel(matFields)
        f = matFields{fidx};
        if isfield(S, f)
            M = double(S.(f));
            if ismatrix(M) && size(M,1) == size(M,2)
                N = size(M,1);
                E = N*(N-1)/2;
                break;
            end
        end
    end
end

% Infer from Y if needed.
if isempty(N)
    yFields = {'Yobs', 'Y_obs', 'Y', 'Yclean', 'Y_clean', 'YcleanClipped', 'Yobs'};
    for fidx = 1:numel(yFields)
        f = yFields{fidx};
        if isfield(S, f)
            Y = double(S.(f));
            if ismatrix(Y)
                Etry = size(Y,1);
                Ntry = infer_N_from_E(Etry);
                if ~isnan(Ntry)
                    N = Ntry;
                    E = Etry;
                    break;
                end
            end
        end
    end
end

if isempty(N)
    error('Could not infer N from MAT file.');
end

if isempty(E)
    E = N*(N-1)/2;
end

if isempty(idx_i) || isempty(idx_j)
    [idx_i, idx_j] = upper_tri_indices(N);
end

if numel(idx_i) ~= E || numel(idx_j) ~= E
    % If N was inferred from matrices, trust the corresponding upper-triangular indices.
    [idx_i, idx_j] = upper_tri_indices(N);
    E = numel(idx_i);
end

end

function [Aedges, Amats] = extract_true_templates(S, N, idx_i, idx_j)

E = numel(idx_i);

% Case 1: data may save true templates as Aedges.
if isfield(S, 'Aedges')
    AedgesRaw = double(S.Aedges);
    if size(AedgesRaw,1) == E
        R = size(AedgesRaw,2);
        Aedges = zeros(E,R);
        Amats = zeros(N,N,R);
        for r = 1:R
            M = vec_to_symmat(AedgesRaw(:,r), N, idx_i, idx_j);
            M = clean_template_matrix(M);
            Amats(:,:,r) = M;
            Aedges(:,r) = symmat_to_vec(M, idx_i, idx_j);
        end
        return;
    end
end

% Case 2: fixed-template scripts may save A_true as E x R.
if isfield(S, 'A_true')
    Atrue = double(S.A_true);
    if ismatrix(Atrue) && size(Atrue,1) == E
        R = size(Atrue,2);
        Aedges = zeros(E,R);
        Amats = zeros(N,N,R);
        for r = 1:R
            M = vec_to_symmat(Atrue(:,r), N, idx_i, idx_j);
            M = clean_template_matrix(M);
            Amats(:,:,r) = M;
            Aedges(:,r) = symmat_to_vec(M, idx_i, idx_j);
        end
        return;
    elseif ndims(Atrue) == 3
        [Aedges, Amats] = matrix_templates_to_edges(Atrue, N, idx_i, idx_j);
        return;
    end
end

% Case 3: data may save Atrue as N x N x R.
if isfield(S, 'Atrue')
    Atrue = double(S.Atrue);
    if ndims(Atrue) == 3
        [Aedges, Amats] = matrix_templates_to_edges(Atrue, N, idx_i, idx_j);
        return;
    elseif ismatrix(Atrue) && size(Atrue,1) == E
        R = size(Atrue,2);
        Aedges = zeros(E,R);
        Amats = zeros(N,N,R);
        for r = 1:R
            M = vec_to_symmat(Atrue(:,r), N, idx_i, idx_j);
            M = clean_template_matrix(M);
            Amats(:,:,r) = M;
            Aedges(:,r) = symmat_to_vec(M, idx_i, idx_j);
        end
        return;
    end
end

% Case 4: fixed-template data may save explicit A1_mat, A2_mat, A3_mat, ...
matList = {};
counter = 1;
while true
    f = sprintf('A%d_mat', counter);
    if isfield(S, f)
        matList{end+1} = double(S.(f)); %#ok<AGROW>
        counter = counter + 1;
    else
        break;
    end
end

if ~isempty(matList)
    R = numel(matList);
    Aedges = zeros(E,R);
    Amats = zeros(N,N,R);
    for r = 1:R
        M = clean_template_matrix(matList{r});
        if size(M,1) ~= N || size(M,2) ~= N
            error('Template A%d_mat has inconsistent size.', r);
        end
        Amats(:,:,r) = M;
        Aedges(:,r) = symmat_to_vec(M, idx_i, idx_j);
    end
    return;
end

error('Could not find true templates. Expected Aedges, A_true, Atrue, or A1_mat/A2_mat/...');

end

function [Aedges, Amats] = matrix_templates_to_edges(Araw, N, idx_i, idx_j)

if size(Araw,1) ~= N || size(Araw,2) ~= N
    error('Template tensor has inconsistent first two dimensions.');
end

R = size(Araw,3);
E = numel(idx_i);
Aedges = zeros(E,R);
Amats = zeros(N,N,R);

for r = 1:R
    M = clean_template_matrix(Araw(:,:,r));
    Amats(:,:,r) = M;
    Aedges(:,r) = symmat_to_vec(M, idx_i, idx_j);
end

end

%% ========================================================================
% Rank metrics
%% ========================================================================
function k = energy_rank_from_singulars(s, level)

s = abs(s(:));
e = s.^2;
totalEnergy = sum(e);

if totalEnergy <= eps
    k = 0;
    return;
end

cumEnergy = cumsum(e) / totalEnergy;
idx = find(cumEnergy >= level, 1, 'first');

if isempty(idx)
    k = numel(s);
else
    k = idx;
end

end

function sr = stable_rank_from_singulars(s)

s = abs(s(:));
if isempty(s) || s(1) <= eps
    sr = 0;
    return;
end

sr = sum(s.^2) / max(s(1)^2, eps);

end

%% ========================================================================
% Matrix/vector helpers
%% ========================================================================
function M = clean_template_matrix(M)

M = double(M);
M(~isfinite(M)) = 0;
M = 0.5*(M + M.');
M(1:size(M,1)+1:end) = 0;

end

function [idx_i, idx_j] = upper_tri_indices(N)

mask = triu(true(N), 1);
[idx_i, idx_j] = find(mask);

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

function N = infer_N_from_E(E)

Nfloat = (1 + sqrt(1 + 8*E))/2;
Nround = round(Nfloat);

if abs(Nround - Nfloat) > 1e-8
    N = NaN;
else
    N = Nround;
end

end

function rootDir = resolve_dir(nameOrPath)

if isfolder(nameOrPath)
    rootDir = nameOrPath;
    return;
end

candidates = { ...
    fullfile(pwd, nameOrPath), ...
    fullfile(fileparts(pwd), nameOrPath), ...
    fullfile(fileparts(fileparts(pwd)), nameOrPath)};

for i = 1:numel(candidates)
    if isfolder(candidates{i})
        rootDir = candidates{i};
        return;
    end
end

D = dir(fullfile(pwd, '**', nameOrPath));
D = D([D.isdir]);
if ~isempty(D)
    rootDir = fullfile(D(1).folder, D(1).name);
    return;
end

error(['Could not resolve directory:\n  %s\n\n', ...
       'Run this script from a parent folder that contains the dataset directories, ', ...
       'or edit cfg.datasetRoots to use absolute paths.'], nameOrPath);

end
