%% #+++++Floyd L. Mabiala++++++
% # DENFIS MATLAB Version 16/12/2026

% # Dynamic Evolving Neuro-Fuzzy Inference System (DENFIS) - MATLAB Function Block
% This is a MATLAB Function block for the DENFIS. It acts as a predictor and is called inside a Simulink model to compute
% real-time predictions during simulation.

%%++++++++++++++++ Wind Turbine DENFIS Model ++++++++++++++

%++++Main Inputs Wind Speed (W) and Pitch Angle (A) ++++++++++++

function [Pref, nRules] = denfis_block(W, A, Pmeas)
%#codegen
% Vmeas, Pmeas= Vmeasured, Pmeasured
% Simulink interface for DENFIS (learning always enabled)

coder.extrinsic('denfis_wrapper2');

% -------------------------------------------------
% Mandatory preinitialization (codegen requirement)
% -------------------------------------------------
Pref   = 0.0;        % scalar double
nRules = int32(0);   % scalar int32

% -------------------------------------------------
% Input vector
% -------------------------------------------------
x = [W, A];
x = [W/12, (A-0)/10];   % normalization

% -------------------------------------------------
% FORCE online learning (no external signal)
% -------------------------------------------------
%learn_en = true;
epsilon = 8;%5;
learn_en = abs(Pmeas - Pref) > epsilon; %Freeze learning at Staedy State

% -------------------------------------------------
% Call extrinsic wrapper
% -------------------------------------------------
[Pref_tmp, nRules_tmp] = denfis_wrapper2(x, Pmeas, learn_en);

% -------------------------------------------------
% Assign back with fixed types
% -------------------------------------------------
Pref   = double(Pref_tmp);
nRules = int32(nRules_tmp);

end
