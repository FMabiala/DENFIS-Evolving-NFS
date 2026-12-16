%% # DENFIS MATLAB Version 16/12/2026

%% =====================FLOYD L. MABIALA=========================
%% ===========+++++++++++DENFIS Wrapper Function+++++++++++==================

%#This is a MATLAB Wrapper Function of the Dynamic Evolving Neuro-Fuzzy Inference System (DENFIS)
% This  Wrapper Function is a bridge between the DENFIS Class and the Call Block  in Simulink
% This function serves as a MATLAB wrapper for the DENFIS class, providing a clean interface for Simulink integration. 
% It includes functionality for both online learning and prediction.


function [y_out, num_rules] = denfis_wrapper2(x, y_target, isTrain)
% DENFIS_WRAPPER
% Clean Simulink-safe interface for DENFISCL
%
% Inputs:
%   x        : [1x2] input vector
%   y_target : scalar (only used if isTrain = true)
%   isTrain  : boolean (true = online learning)
%
% Outputs:
%   y_out    : DENFIS output
%   num_rules: current number of rules

%#codegen
coder.extrinsic('DENFISCL2');

persistent denfis

% -------------------------------------------------
% Lazy initialization (rule index always starts at 1)
% -------------------------------------------------
if isempty(denfis)
    denfis = DENFISCL2(50, 0.25, 3, 0.05, 0.3);

    % Force first rule to avoid empty prediction
    denfis.train(x, y_target);
end

% -------------------------------------------------
% Online learning or prediction
% -------------------------------------------------
if isTrain
    y_out = denfis.train(x, y_target);
else
    y_out = denfis.predict(x);
end

% -------------------------------------------------
% Diagnostics (safe for Simulink)
% -------------------------------------------------
num_rules = denfis.getNumRules();

end
