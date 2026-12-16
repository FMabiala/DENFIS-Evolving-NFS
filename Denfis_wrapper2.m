


%% ===================== FLOYD L. MABIALA =========================
%% =============== DENFIS Wrapper2 ================================

function [y_out, num_rules] = denfis_wrapper2(x, y_target, isTrain)

%#codegen

coder.extrinsic('DENFISCL2');

persistent denfis

% --------------------------------------------------------------
% Ensure row-vector input
% --------------------------------------------------------------
x = x(:)';

% --------------------------------------------------------------
% Lazy initialization
% --------------------------------------------------------------
if isempty(denfis)

    denfis = DENFISCL2( ...
        50,...      % m_max
        0.25,...    % theta
        3,...       % K
        0.05,...    % learning rate
        0.30);      % initial sigma

    % ==========================================================
    % Initial adaptation
    % ==========================================================
    denfis.init_lr    = 0.15;
    denfis.init_steps = 20;

    % ==========================================================
    % Dynamic threshold parameters
    % ==========================================================
    denfis.alpha_dist = 0.05;
    denfis.alpha_dev  = 0.05;
    denfis.kappa      = 2.0;

    denfis.theta_min  = 0.125;
    denfis.theta_max  = 0.50;

    % ==========================================================
    % Rule merging
    % ==========================================================
    denfis.theta_merge   = 0.125;
    denfis.consequent_tol = 0.10;

    % ==========================================================
    % Rule pruning
    % ==========================================================
    denfis.m_min         = 1;
    denfis.utility_decay = 0.995;
    denfis.utility_min   = 1e-3;
    denfis.min_rule_age  = 50;

end

% --------------------------------------------------------------
% Training or prediction
% --------------------------------------------------------------
if isTrain

    y_out = denfis.train(x, y_target);

else

    y_out = denfis.predict(x);

end

% --------------------------------------------------------------
% Diagnostics
% --------------------------------------------------------------
num_rules = denfis.getNumRules();

end
