function generate_fixed_templates_F_B_temporal_adjacencies()
%GENERATE_FIXED_TEMPLATES_F_B_TEMPORAL_ADJACENCIES
%
% Synthetic temporal-graph generator using the same latent dynamics convention
% as the learned-B solver:
%
%       C(t+1,:) = C(t,:)*F + B(t,:)
%       y_t      = A_true * C(t,:)'
%       W_t      = M(y_t)
%
% The generator fixes two interpretable adjacency templates A1,A2, builds a
% damped-rotational progression matrix F, designs a smooth pulse-like forcing
% B(t,:), recursively generates C, and then constructs temporal adjacencies.
%
% Output variables are saved in a solver-friendly .mat file. In particular,
% W_Cube2 is saved so that the existing primary-school loader can read the
% generated temporal adjacency tensor directly.
%
% Run:
%   generate_fixed_templates_F_B_temporal_adjacencies

clc; close all;
set(0, 'DefaultFigureVisible', 'off');
rng(23);

%% ============================ CONFIG ====================================
cfg = struct();
cfg.N = 60;
cfg.R = 2;
cfg.T = 40;
cfg.startHour = 8.5;    % 08:30
cfg.endHour   = 16.5;   % 16:30
cfg.dtHours   = 13/60;

% Template mass/cap. With C magnitudes around 50--80, max template entries
% around 9e-3 create adjacency weights of order 0.4--0.7.
cfg.mA = 1.0;
cfg.uA = 9.5e-3;

% Continuous-generator parameters. These produce eigenvalues of F near
% exp((-0.08 +/- 0.21i)*dt), i.e. a weakly damped latent rotation.
cfg.thetaReal = -0.08;
cfg.thetaImag =  0.21;

% Initial latent coefficient row vector.
cfg.c0 = [52, 0];

% Smooth forcing design. First pchip-interpolate anchor values, then apply
% the affine scaling below. These numbers mimic the learned B(t,:) plots.
cfg.BScale = 1.20;
cfg.BOffset = [1.30, -0.40];
cfg.BJitterStd = 0.5;  % set to e.g. 0.05 for tiny forcing jitter

% Optional observation noise on generated edge-vector Y. Keep zero when you
% want the exact ground-truth model Y=A*C'.
cfg.noiseRelStd = 0.04;

% Plotting.
cfg.plotDPI = 220;
cfg.numAdjSnapshots = 6;

stamp = datestr(now, 'yyyymmdd_HHMMSS');
outDir = fullfile(pwd, ['synthetic_fixed_templates_F_B_' stamp]);
if ~exist(outDir, 'dir'); mkdir(outDir); end

fprintf('\n=== Synthetic fixed-template F+B temporal graph generator ===\n');
fprintf('Output directory:\n  %s\n', outDir);
fprintf('N=%d, R=%d, T=%d, mA=%.4g, uA=%.4g\n', cfg.N, cfg.R, cfg.T, cfg.mA, cfg.uA);

%% ======================= EDGE INDEXING ==================================
[idx_i, idx_j] = upper_tri_indices(cfg.N);
E = numel(idx_i);
fprintf('Number of undirected edges E=%d\n', E);

%% ======================= TRUE TEMPLATES =================================
[A1_mat, A2_mat] = make_two_fixed_templates(cfg.N, cfg.mA, cfg.uA);
a1 = symmat_to_vec(A1_mat, idx_i, idx_j);
a2 = symmat_to_vec(A2_mat, idx_i, idx_j);
A_true = [a1, a2];

fprintf('Template masses: sum(a1)=%.6g, sum(a2)=%.6g\n', sum(a1), sum(a2));
fprintf('Template maxima: max(a1)=%.6g, max(a2)=%.6g\n', max(a1), max(a2));
fprintf('Template active edges: nnz(a1)=%.0f, nnz(a2)=%.0f\n', nnz(a1 > 1e-12), nnz(a2 > 1e-12));

%% ======================= TRUE F AND B ===================================
[F_true, Theta_true] = make_damped_rotation_F(cfg.thetaReal, cfg.thetaImag, cfg.dtHours);
B_true = make_pulse_forcing(cfg);

rhoF = max(abs(eig(F_true)));
fprintf('F_true =\n'); disp(F_true);
fprintf('eig(F) magnitude rho = %.6f\n', rhoF);
fprintf('Theta_true = logm(F)/dt =\n'); disp(Theta_true);

%% ======================= GENERATE C =====================================
C_true = zeros(cfg.T, cfg.R);
C_true(1,:) = cfg.c0;
for t = 1:cfg.T-1
    C_true(t+1,:) = C_true(t,:)*F_true + B_true(t,:);
end

if min(C_true(:)) < -1e-8
    warning('Generated C has negative entries. Minimum C = %.6g. Consider changing BOffset/BScale.', min(C_true(:)));
end
fprintf('C ranges: c1=[%.3f, %.3f], c2=[%.3f, %.3f]\n', ...
    min(C_true(:,1)), max(C_true(:,1)), min(C_true(:,2)), max(C_true(:,2)));

% Check exact rollout from c0 using B.
C_roll = rollout_C_learnedB(C_true(1,:), F_true, B_true, cfg.T);
rollErr = norm(C_roll - C_true, 'fro')/max(norm(C_true,'fro'), eps);
fprintf('Internal rollout check ||Croll-C||/||C|| = %.3e\n', rollErr);

%% ======================= GENERATE TEMPORAL ADJACENCIES ==================
Y_clean = A_true * C_true.';  % E x T
Y_obs = Y_clean;
if cfg.noiseRelStd > 0
    sigma = cfg.noiseRelStd * mean(Y_clean(Y_clean > 0));
    if ~isfinite(sigma) || sigma <= 0; sigma = cfg.noiseRelStd; end
    Y_obs = max(Y_clean + sigma*randn(size(Y_clean)), 0);
end

X_clean = zeros(cfg.N, cfg.N, cfg.T);
X_obs   = zeros(cfg.N, cfg.N, cfg.T);
for t = 1:cfg.T
    X_clean(:,:,t) = vec_to_symmat(Y_clean(:,t), cfg.N, idx_i, idx_j);
    X_obs(:,:,t)   = vec_to_symmat(Y_obs(:,t),   cfg.N, idx_i, idx_j);
end

% Solver-compatible name.
W_Cube2 = X_obs; %#ok<NASGU>

%% ======================= SAVE DATA ======================================
matPath = fullfile(outDir, 'synthetic_fixed_templates_F_B_data.mat');
save(matPath, ...
    'cfg', 'A_true', 'A1_mat', 'A2_mat', 'C_true', 'F_true', 'Theta_true', 'B_true', ...
    'Y_clean', 'Y_obs', 'X_clean', 'X_obs', 'W_Cube2', 'idx_i', 'idx_j', '-v7.3');

% Also save a lightweight file with only the adjacency tensor under W_Cube2.
matPathSolverOnly = fullfile(outDir, 'Synthetic_FixedTemplates_Day1_W_Cube2.mat');
save(matPathSolverOnly, 'W_Cube2', '-v7.3');

fprintf('Saved full data:\n  %s\n', matPath);
fprintf('Saved solver-only W_Cube2 file:\n  %s\n', matPathSolverOnly);

%% ======================= PLOTS ==========================================
plot_templates(A1_mat, A2_mat, cfg, fullfile(outDir, 'true_templates_A1_A2.png'));
plot_C_time(C_true, cfg, fullfile(outDir, 'true_C_time.png'));
plot_B_time(B_true, cfg, fullfile(outDir, 'true_B_time.png'));
plot_C_phase(C_true, C_roll, cfg, fullfile(outDir, 'true_C_phase_and_rollout.png'));
plot_F_theta(F_true, Theta_true, cfg, fullfile(outDir, 'true_F_theta_diagnostics.png'));
plot_adjacency_slices(Y_obs, idx_i, idx_j, cfg, fullfile(outDir, 'true_temporal_adjacency_slices.png'));
plot_reconstruction_check(Y_clean, Y_obs, cfg, fullfile(outDir, 'Y_mass_and_noise_check.png'));

fprintf('\nAll done. Generated figures and MAT files under:\n  %s\n', outDir);
end

%% ========================================================================
%% Template generation
%% ========================================================================
function [A1, A2] = make_two_fixed_templates(N, mA, uA)
% Construct two visually distinct sparse block/community templates.
% A1: mostly diagonal/community blocks.
% A2: a different set of blocks plus cross-community interactions.

A1raw = zeros(N,N);
A2raw = zeros(N,N);

% A1: diagonal community-like patches.
A1raw = add_random_block(A1raw,  1:8,   1:8,  0.72, [0.65, 1.00]);
A1raw = add_random_block(A1raw, 15:23, 15:23, 0.60, [0.55, 1.00]);
A1raw = add_random_block(A1raw, 28:36, 28:36, 0.58, [0.55, 1.00]);
A1raw = add_random_block(A1raw, 40:48, 40:48, 0.65, [0.65, 1.00]);
A1raw = add_random_block(A1raw, 52:60, 52:60, 0.68, [0.65, 1.00]);
% A few weak bridging blocks to avoid perfectly disconnected visual atoms.
A1raw = add_random_block(A1raw, 25:35, 38:44, 0.18, [0.30, 0.65]);
A1raw = add_random_block(A1raw,  5:11, 12:18, 0.14, [0.25, 0.55]);

% A2: shifted/cross-sector interactions and different diagonal patches.
A2raw = add_random_block(A2raw, 38:46, 38:46, 0.65, [0.65, 1.00]);
A2raw = add_random_block(A2raw, 50:58, 50:58, 0.62, [0.65, 1.00]);
A2raw = add_random_block(A2raw,  1:9,  38:47, 0.36, [0.55, 1.00]);
A2raw = add_random_block(A2raw, 14:23, 38:46, 0.38, [0.55, 1.00]);
A2raw = add_random_block(A2raw, 28:36, 50:58, 0.35, [0.55, 1.00]);
A2raw = add_random_block(A2raw,  4:13, 42:48, 0.18, [0.30, 0.60]);
A2raw = add_random_block(A2raw, 15:22, 50:56, 0.16, [0.30, 0.60]);

A1raw = clean_sym(A1raw);
A2raw = clean_sym(A2raw);

A1 = normalize_template_on_support(A1raw, mA, uA);
A2 = normalize_template_on_support(A2raw, mA, uA);
end

function M = add_random_block(M, rows, cols, density, weightRange)
% Add a random weighted rectangular block and symmetrize its counterpart.
for ii = 1:numel(rows)
    for jj = 1:numel(cols)
        i = rows(ii); j = cols(jj);
        if i == j; continue; end
        if rand <= density
            w = weightRange(1) + (weightRange(2)-weightRange(1))*rand;
            M(i,j) = max(M(i,j), w);
            M(j,i) = max(M(j,i), w);
        end
    end
end
end

function M = clean_sym(M)
M(~isfinite(M)) = 0;
M = max(M,0);
M = 0.5*(M+M.');
M(1:size(M,1)+1:end) = 0;
end

function M = normalize_template_on_support(Mraw, mA, uA)
% Normalize positive support to sum mA while respecting cap uA.
N = size(Mraw,1);
[idx_i, idx_j] = upper_tri_indices(N);
w = Mraw(sub2ind([N,N], idx_i, idx_j));
supp = find(w > 0);
if isempty(supp)
    error('Template support is empty.');
end
if numel(supp)*uA < mA - 1e-12
    error('Template support too small for mass/cap: support=%d, support*cap=%.4g, mass=%.4g.', ...
        numel(supp), numel(supp)*uA, mA);
end

% Project only on the preselected support, so zeros remain zeros.
a = zeros(size(w));
aSupp = project_capped_simplex(w(supp), mA, uA);
a(supp) = aSupp;
M = zeros(N,N);
lin1 = sub2ind([N,N], idx_i, idx_j);
lin2 = sub2ind([N,N], idx_j, idx_i);
M(lin1) = a;
M(lin2) = a;
M(1:N+1:end) = 0;
end

%% ========================================================================
%% Dynamics and forcing
%% ========================================================================
function [F, Theta] = make_damped_rotation_F(thetaReal, thetaImag, dt)
rho = exp(thetaReal*dt);
phi = thetaImag*dt;
% Row-vector convention: c_{t+1} = c_t F.
F = rho * [cos(phi),  sin(phi); ...
          -sin(phi),  cos(phi)];
Theta = logm(F)/dt;
Theta = real_if_close(Theta);
end

function B = make_pulse_forcing(cfg)
T = cfg.T;
timeB = linspace(cfg.startHour, cfg.endHour, T-1).';

% Anchor curves approximate the qualitative learned forcing shape:
% B1 goes mildly positive, negative around late morning, strongly positive
% early afternoon, then decays. B2 is almost opposite-phase.
t1 = [8.5 9.1 10.0 11.5 12.3 13.5 14.2 15.5 16.3].';
v1 = [0.6 1.2 0.0 -3.6 -1.5 4.5 3.7 0.5 -0.2].';

t2 = [8.5 9.1 9.8 10.8 11.5 11.9 12.5 13.5 14.3 15.5 16.3].';
v2 = [-1.8 -1.5 0.0 4.0 7.2 5.5 -2.0 -6.0 -3.5 -2.0 -0.6].';

b1 = pchip(t1, v1, timeB);
b2 = pchip(t2, v2, timeB);
b1 = gaussian_smooth_1d(b1, 1.0, 3);
b2 = gaussian_smooth_1d(b2, 1.0, 3);

B = cfg.BScale * [b1, b2] + repmat(cfg.BOffset, T-1, 1);
if cfg.BJitterStd > 0
    B = B + cfg.BJitterStd*randn(size(B));
end
end

function y = gaussian_smooth_1d(x, sigma, halfWidth)
grid = (-halfWidth:halfWidth).';
g = exp(-0.5*(grid/sigma).^2);
g = g/sum(g);
% Replicate-pad manually so end points are not artificially pulled to zero.
xpad = [repmat(x(1), halfWidth, 1); x(:); repmat(x(end), halfWidth, 1)];
ypad = conv(xpad, g, 'same');
y = ypad(halfWidth+1:end-halfWidth);
end

function Croll = rollout_C_learnedB(c0, F, B, T)
R = size(F,1);
Croll = zeros(T,R);
Croll(1,:) = c0;
for t = 1:T-1
    Croll(t+1,:) = Croll(t,:)*F + B(t,:);
end
end

%% ========================================================================
%% Vectorization helpers
%% ========================================================================
function [idx_i, idx_j] = upper_tri_indices(N)
mask = triu(true(N),1);
[idx_i, idx_j] = find(mask);
end

function a = symmat_to_vec(M, idx_i, idx_j)
N = size(M,1);
linIdx = sub2ind([N,N], idx_i, idx_j);
a = M(linIdx);
end

function M = vec_to_symmat(a, N, idx_i, idx_j)
M = zeros(N,N);
lin1 = sub2ind([N,N], idx_i, idx_j);
lin2 = sub2ind([N,N], idx_j, idx_i);
M(lin1) = a;
M(lin2) = a;
M(1:N+1:end) = 0;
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

% Tiny correction on free variables.
diffMass = mass - sum(a);
if abs(diffMass) > 1e-10
    free = find(a > 1e-10 & a < cap-1e-10);
    if ~isempty(free)
        a(free) = a(free) + diffMass/numel(free);
        a = min(cap, max(a,0));
    end
end
end

function X = real_if_close(X)
if norm(imag(X), 'fro') <= 1e-10*max(1,norm(real(X),'fro'))
    X = real(X);
end
end

%% ========================================================================
%% Plotting
%% ========================================================================
function plot_templates(A1, A2, cfg, savePath)
fig = figure('Visible','off','Color','w','Position',[80 80 1200 480]);
tiledlayout(1,2,'Padding','compact','TileSpacing','compact');
cm = parula(256);

nexttile;
imagesc(A1); axis image; colormap(gca, cm); colorbar;
title('True template A_1','FontWeight','bold'); xlabel('node'); ylabel('node');
caxis([0, max([A1(:); A2(:)])]);

nexttile;
imagesc(A2); axis image; colormap(gca, cm); colorbar;
title('True template A_2','FontWeight','bold'); xlabel('node'); ylabel('node');
caxis([0, max([A1(:); A2(:)])]);

sgtitle('Fixed ground-truth adjacency templates','FontWeight','bold');
save_figure(fig, savePath, cfg.plotDPI);
end

function plot_C_time(C, cfg, savePath)
T = size(C,1);
time = linspace(cfg.startHour, cfg.endHour, T);
fig = figure('Visible','off','Color','w','Position',[80 80 1200 420]);
plot(time, C(:,1), '-o', 'LineWidth', 2.2, 'MarkerSize', 4); hold on;
plot(time, C(:,2), '-s', 'LineWidth', 2.2, 'MarkerSize', 4);
grid on; box on;
xlabel('time'); ylabel('coefficient value');
title('Generated coefficient trajectory C(t,:)','FontWeight','bold');
legend({'c_1(t)','c_2(t)'}, 'Location','best');
format_time_axis(gca, cfg);
save_figure(fig, savePath, cfg.plotDPI);
end

function plot_B_time(B, cfg, savePath)
T = size(B,1)+1;
timeB = linspace(cfg.startHour, cfg.endHour, T-1);
fig = figure('Visible','off','Color','w','Position',[80 80 1200 420]);
plot(timeB, B(:,1), '-', 'LineWidth', 2.8); hold on;
plot(timeB, B(:,2), '-', 'LineWidth', 2.8);
yline(0, ':'); grid on; box on;
xlabel('transition midpoint time'); ylabel('B forcing value');
title('Generated external forcing B(t,:)','FontWeight','bold');
legend({'B(:,1)','B(:,2)'}, 'Location','best');
format_time_axis(gca, cfg);
save_figure(fig, savePath, cfg.plotDPI);
end

function plot_C_phase(C, Croll, cfg, savePath)
fig = figure('Visible','off','Color','w','Position',[80 80 760 700]);
plot(C(:,1), C(:,2), '-o', 'LineWidth', 2.8, 'MarkerSize', 5); hold on;
plot(Croll(:,1), Croll(:,2), '--s', 'LineWidth', 2.0, 'MarkerSize', 4);
scatter(C(1,1), C(1,2), 120, 'filled');
scatter(C(end,1), C(end,2), 120, 'filled');
grid on; box on;
xlabel('c_1'); ylabel('c_2');
title('Generated latent plane: true C and F+B rollout','FontWeight','bold');
legend({'generated C path','rollout from c_1 using B(t)','start','end'}, 'Location','best');
save_figure(fig, savePath, cfg.plotDPI);
end

function plot_F_theta(F, Theta, cfg, savePath)
fig = figure('Visible','off','Color','w','Position',[60 60 1500 480]);
tiledlayout(1,3,'Padding','compact','TileSpacing','compact');

nexttile;
imagesc(F); axis image; colorbar; title('True F','FontWeight','bold');
xlabel('to mode'); ylabel('from mode');
set(gca,'XTick',1:2,'YTick',1:2);

nexttile;
lamF = eig(F);
plot(real(lamF), imag(lamF), 'x', 'LineWidth', 2.5, 'MarkerSize', 12); hold on;
th = linspace(0,2*pi,300);
plot(cos(th), sin(th), 'k--', 'LineWidth', 1.2);
xline(0,':'); yline(0,':'); grid on; box on; axis equal;
xlabel('Real'); ylabel('Imag');
title(sprintf('Eigenvalues of F, rho=%.3f', max(abs(lamF))), 'FontWeight','bold');

nexttile;
imagesc(real(Theta)); axis image; colorbar;
title('Real(Theta)=Real(logm(F)/dt)','FontWeight','bold');
xlabel('to mode'); ylabel('from mode');
set(gca,'XTick',1:2,'YTick',1:2);

sgtitle('Ground-truth progressor diagnostics','FontWeight','bold');
save_figure(fig, savePath, cfg.plotDPI);

% Separate eigenvalue plot for Theta.
fig2 = figure('Visible','off','Color','w','Position',[80 80 620 520]);
lamT = eig(Theta);
plot(real(lamT), imag(lamT), 'x', 'LineWidth', 2.8, 'MarkerSize', 13); hold on;
yline(0,'k--'); grid on; box on;
xlabel('Real'); ylabel('Imag');
title('Eigenvalues of Theta = logm(F)/dt','FontWeight','bold');
save_figure(fig2, strrep(savePath, '.png', '_theta_eigs.png'), cfg.plotDPI);
end

function plot_adjacency_slices(Y, idx_i, idx_j, cfg, savePath)
T = size(Y,2);
snapIdx = unique(round(linspace(1,T,cfg.numAdjSnapshots)));
while numel(snapIdx) < cfg.numAdjSnapshots
    snapIdx = unique([snapIdx, T]); %#ok<AGROW>
end
snapIdx = snapIdx(1:min(cfg.numAdjSnapshots, numel(snapIdx)));
vals = Y(Y>0);
if isempty(vals); cmax = 1; else; cmax = quantile(vals, 0.995); end
if ~isfinite(cmax) || cmax <= 0; cmax = max(vals); end
if ~isfinite(cmax) || cmax <= 0; cmax = 1; end

fig = figure('Visible','off','Color','w','Position',[40 40 1900 620]);
tiledlayout(1,numel(snapIdx),'Padding','compact','TileSpacing','compact');
for k = 1:numel(snapIdx)
    t = snapIdx(k);
    W = vec_to_symmat(Y(:,t), cfg.N, idx_i, idx_j);
    nexttile;
    imagesc(W); axis image off; colormap(gca, parula(256)); caxis([0,cmax]);
    title(sprintf('t=%d', t), 'FontWeight','bold');
end
cb = colorbar;
cb.Layout.Tile = 'east';
ylabel(cb, 'edge weight');
sgtitle('Generated temporal adjacency snapshots W_t = c_{t,1}A_1 + c_{t,2}A_2', 'FontWeight','bold');
save_figure(fig, savePath, cfg.plotDPI);
end

function plot_reconstruction_check(Y_clean, Y_obs, cfg, savePath)
T = size(Y_clean,2);
time = linspace(cfg.startHour, cfg.endHour, T);
fig = figure('Visible','off','Color','w','Position',[80 80 1200 420]);
plot(time, sum(Y_clean,1), 'LineWidth', 2.2); hold on;
plot(time, sum(Y_obs,1), '--', 'LineWidth', 2.2);
grid on; box on;
xlabel('time'); ylabel('total upper-triangular edge mass');
title('Generated adjacency mass over time','FontWeight','bold');
legend({'clean Y mass','observed Y mass'}, 'Location','best');
format_time_axis(gca, cfg);
save_figure(fig, savePath, cfg.plotDPI);
end

function format_time_axis(ax, cfg)
xticks(ax, linspace(cfg.startHour, cfg.endHour, 9));
xticklabels(ax, {'08:30','09:30','10:30','11:30','12:30','13:30','14:30','15:30','16:30'});
end

function save_figure(fig, path, dpi)
folder = fileparts(path);
if ~isempty(folder) && ~exist(folder, 'dir'); mkdir(folder); end
try
    exportgraphics(fig, path, 'Resolution', dpi);
catch
    print(fig, path, '-dpng', sprintf('-r%d', dpi));
end
close(fig);
end
