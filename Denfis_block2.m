
%% ++++++++++++++++ Wind Turbine DENFIS Model ++++++++++++++++++
% +++++ Main Inputs: Wind Speed (W) and Pitch Angle (A) +++++++
%
% DENFIS-based MPPT block for PMSG-based WECS
%
% Inputs:
%   W      : Wind speed
%   A      : Blade pitch angle
%   Pmeas  : Measured active power
%
% Outputs:
%   Pref   : DENFIS reference power
%   nRules : Current number of active DENFIS rules
%
% Notes:
%   - DENFIS performs online learning continuously.
%   - Dynamic thresholding, rule creation, merging and pruning
%     are handled internally by DENFISCL2.
%   - Input normalization limits should correspond to the
%     operating region used during DENFIS design.

function [Pref, nRules] = denfis_block(W, A, Pmeas)

%#codegen

%% ============================================================
% Simulink interface
%% ============================================================

coder.extrinsic('denfis_wrapper2');

%% ============================================================
% Mandatory output preallocation
%
% Required for Simulink compatibility.
%% ============================================================

Pref   = 0.0;
nRules = int32(0);

%% ============================================================
% Force double precision
%% ============================================================

W     = double(W);
A     = double(A);
Pmeas = double(Pmeas);

%% ============================================================
% Input normalization parameters
%
% These values should be selected according to the expected
% operating range of the WECS and may be replaced by
% Simulink mask parameters if desired.
%% ============================================================

W_max = 12.0;      % Maximum expected wind speed (m/s)
A_max = 10.0;      % Maximum expected pitch angle (deg)

%% ============================================================
% Input normalization
%
% Saturation prevents excessive rule creation caused by
% out-of-range operating conditions.
%% ============================================================

Wn = min(max(W / W_max, 0.0), 1.0);
An = min(max(A / A_max, 0.0), 1.0);

x = [Wn, An];

%% ============================================================
% Online learning control
%
% Disable learning if the measured target becomes invalid.
%% ============================================================

if isnan(Pmeas) || isinf(Pmeas)

    learn_en = false;
    Pmeas = 0.0;

else

    learn_en = true;

end

%% ============================================================
% DENFIS update / prediction
%
% During learning:
%   - Rule evolution
%   - Dynamic threshold adaptation
%   - Rule merging
%   - Rule pruning
%
% are performed internally by DENFISCL2.
%% ============================================================

[Pref_tmp, nRules_tmp] = ...
    denfis_wrapper2(x, Pmeas, learn_en);

%% ============================================================
% Assign outputs with fixed Simulink-compatible types
%% ============================================================

Pref   = double(Pref_tmp);
nRules = int32(nRules_tmp);

%% ============================================================
% Output safeguard
%% ============================================================

if isnan(Pref) || isinf(Pref)

    Pref = 0.0;

end

end
