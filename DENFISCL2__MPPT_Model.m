%% ===================== FLOYD L. MABIALA =========================
%% ===== DENFIS with Dynamic Threshold, Merging and Pruning ========

%# DENFIS CLASS MATLAB Version 16/12/2026

%# This is a MATLAB CLASS version of the Dynamic Evolving Neuro-Fuzzy Inference System (DENFIS) 
%# Implemented in my PhD Project
%#  In the present DENFIS algorithm, the Online Rule generation is used and
%# The project was implemented in MATLAB/Simulink for a DC-DC Converter Control System 

%# Dynamic Evolving Neuro-Fuzzy Inference System (DENFIS)
%### MATLAB Class Implementation — Version 16 December 2026

%{
This repository contains a MATLAB class implementation of the **Dynamic Evolving Neuro-Fuzzy Inference System (DENFIS)**, developed as part of my PhD research.
The implementation incorporates an online evolving rule-based learning mechanism, enabling the neuro-fuzzy system to dynamically generate, adapt, merge, and 
prune fuzzy rules in response to incoming data.
%}

%{
### Key Features
- **Online Rule Generation:** Dynamically generates fuzzy rules as new input samples are received.
- **Dynamic Thresholding:** Adaptively regulates rule generation based on evolving data distributions.
- **Rule Merging:** Identifies and combines overlapping or similar fuzzy rules to maintain a compact rule base.
- **Rule Pruning:** Removes redundant or insignificant rules to control model complexity.
- **Adaptive Neuro-Fuzzy Inference:** Supports evolving rule-based modelling for nonlinear and dynamic systems.
%}

%{
### Application
The algorithm was developed and implemented in **MATLAB/Simulink** as part of a DC–DC converter control system within my PhD research.
The implementation explores the application of evolving neuro-fuzzy intelligence to adaptive modelling and control of nonlinear power electronic systems.
%}



% Dynamic Evolving Neural-Fuzzy Inference System
%
% Features:
%   1. Online rule evolution
%   2. Dynamic rule creation
%   3. Dynamic novelty threshold
%   4. Online center and width adaptation
%   5. Online TSK consequent adaptation
%   6. Rule age and utility tracking
%   7. Rule merging
%   8. Rule pruning
%   9. K-nearest-rule prediction
%  10. Initial high-rate adaptation
%
% Designed for Simulink / MATLAB code generation use.
%
% Rule management sequence:
%
% Rule evolution
%       ->
% Winning-rule adaptation
%       ->
% Rule age and utility update
%       ->
% Rule merging
%       ->
% Rule pruning
%       ->
% DENFIS prediction
%
% ==================================================================

classdef DENFISCL2 < handle

    properties

        % ==========================================================
        % Main DENFIS hyperparameters
        % ==========================================================
        m_max
        theta
        K
        lr
        init_sigma
        % ==========================================================
        % Dynamic threshold parameters
        %
        % alpha_dist:
        %   Adaptation rate for running mean nearest-rule distance.
        %
        % alpha_dev:
        %   Adaptation rate for running distance deviation.
        %
        % kappa:
        %   Sensitivity factor for distance dispersion.
        %
        % theta_min / theta_max:
        %   Bounds of the dynamic novelty threshold.
        % ==========================================================
        alpha_dist
        alpha_dev
        kappa
        theta_min
        theta_max
        % ==========================================================
        % Dynamic threshold state variables
        % ==========================================================
        distance_mean
        distance_dev
        dynamic_theta
        % ==========================================================
        % Initialization parameters
        %
        % init_lr:
        %   Higher learning rate during initial adaptation.
        %
        % init_steps:
        %   Number of initial adaptation samples.
        % ==========================================================
        init_lr
        init_steps

        % ==========================================================
        % Rule merging parameters
        %
        % theta_merge:
        %   Maximum distance between rule centers for merging.
        %
        % consequent_tol:
        %   Maximum difference between TSK consequent parameters.
        % ==========================================================
        theta_merge
        consequent_tol
        % ==========================================================
        % Rule storage
        % ==========================================================
        centers
        sigmas
        consequents

        % ==========================================================
        % Rule management state
        % ==========================================================
        num_rules
        rule_age
        rule_utility
        time_step

        % ==========================================================
        % Rule pruning parameters
        %
        % m_min:
        %   Minimum number of rules retained.
        %
        % utility_decay:
        %   Utility decay factor, lambda.
        %
        % utility_min:
        %   Minimum utility threshold, U_min.
        %
        % min_rule_age:
        %   Minimum age before pruning eligibility, A_min.
        % ==========================================================
        m_min
        utility_decay
        utility_min
        min_rule_age

    end
    methods

        %% ========================================================
        % Constructor
        %% ========================================================
        function obj = DENFISCL2( ...
                m_max, theta, K, lr, init_sigma)

            % ------------------------------------------------------
            % Default parameters
            % ------------------------------------------------------
            if nargin < 1
                m_max = 50;
            end

            if nargin < 2
                theta = 0.25;
            end

            if nargin < 3
                K = 3;
            end

            if nargin < 4
                lr = 0.05;
            end

            if nargin < 5
                init_sigma = 0.30;
            end
            % ------------------------------------------------------
            % Main parameters
            % ------------------------------------------------------
            obj.m_max      = m_max;
            obj.theta      = theta;
            obj.K          = K;
            obj.lr         = lr;
            obj.init_sigma = init_sigma;


            % ======================================================
            % Dynamic threshold parameters
            % ======================================================
            obj.alpha_dist = 0.05;
            obj.alpha_dev  = 0.05;

            obj.kappa = 2.0;

            obj.theta_min = 0.50 * theta;
            obj.theta_max = 2.00 * theta;


            % ======================================================
            % Initialize dynamic threshold state
            % ======================================================
            obj.distance_mean = 0.0;
            obj.distance_dev  = 0.0;
            obj.dynamic_theta = theta;


            % ======================================================
            % Initial adaptation parameters
            % ======================================================
            obj.init_lr    = 0.15;
            obj.init_steps = 20;


            % ======================================================
            % Rule merging parameters
            %
            % Independent from dynamic novelty threshold
            % ======================================================
            obj.theta_merge   = 0.5 * theta;
            obj.consequent_tol = 0.10;
            % ======================================================
            % Rule pruning parameters
            %
            % Correspondence with Algorithm 1:
            %
            % m_min         -> minimum retained rules
            % utility_decay  -> lambda
            % utility_min    -> U_min
            % min_rule_age   -> A_min
            % ======================================================
            obj.m_min         = 1;
            obj.utility_decay = 0.995;
            obj.utility_min   = 1e-3;
            obj.min_rule_age  = 50;
            % ======================================================
            % Preallocation
            % ======================================================
            obj.centers = cell(1, m_max);

            obj.sigmas = ...
                zeros(1, m_max);

            obj.consequents = ...
                cell(1, m_max);

            obj.rule_age = ...
                zeros(1, m_max);

            obj.rule_utility = ...
                zeros(1, m_max);
            % ------------------------------------------------------
            % Initialize rule storage
            % ------------------------------------------------------
            for i = 1:m_max

                obj.centers{i} = ...
                    zeros(1,2);

                obj.consequents{i} = ...
                    zeros(1,3);

            end
            % ------------------------------------------------------
            % Initialize rule base
            % ------------------------------------------------------
            obj.num_rules = 0;
            obj.time_step = 0;

        end
        %% ========================================================
        % Gaussian membership function
        %% ========================================================
        function mu = gaussian(~, x, c, sigma)

            % Prevent excessively small Gaussian width
            sigma = max(sigma, 0.01);

            % Squared Euclidean distance
            d2 = sum((x - c).^2);

            % Gaussian exponent
            e = -d2 / (2*sigma^2);

            % Numerical safeguard
            if e < -700

                mu = 0;

            else

                mu = exp(e);

            end

        end

        %% ========================================================
        % TSK consequent output
        %% ========================================================
        function y = tsk_output(~, x, w)

            % Bound consequent parameters
            w = max(min(w,1e6),-1e6);

            % First-order TSK consequent
            %
            % y = w0 + w1*x1 + w2*x2
            %
            y = ...
                w(1) + ...
                w(2)*x(1) + ...
                w(3)*x(2);

            % Output safeguard
            y = max(min(y,1e6),-1e6);

        end

        %% ========================================================
        % Add a new rule
        %% ========================================================
        function addRule(obj, center, y)

            % Increase rule count
            obj.num_rules = ...
                obj.num_rules + 1;

            idx = obj.num_rules;

            % Initialize antecedent center
            obj.centers{idx} = ...
                center;

            % Initialize Gaussian width
            obj.sigmas(idx) = ...
                obj.init_sigma;

            % Initialize TSK consequent
            %
            % Initial local output equals current target
            %
            obj.consequents{idx} = ...
                [y, 0, 0];

            % Initialize age
            obj.rule_age(idx) = 0;

            % Initialize utility
            obj.rule_utility(idx) = 1.0;

        end
        %% ========================================================
        % Select learning rate
        %% ========================================================
        function eta = getLearningRate(obj)

            % Higher learning rate during initial adaptation
            if obj.time_step <= obj.init_steps

                eta = obj.init_lr;

            else

                eta = obj.lr;

            end

        end
        %% ========================================================
        % Update dynamic novelty threshold
        %% ========================================================
        function updateDynamicThreshold(obj, dmin)

            % ------------------------------------------------------
            % Initialize distance statistics with first available
            % nearest-rule distance
            % ------------------------------------------------------
            if obj.distance_mean <= 0

                obj.distance_mean = dmin;
                obj.distance_dev  = 0;

            else

                % Running mean nearest-rule distance
                obj.distance_mean = ...
                    (1 - obj.alpha_dist) * ...
                    obj.distance_mean + ...
                    obj.alpha_dist * dmin;

                % Running absolute distance deviation
                obj.distance_dev = ...
                    (1 - obj.alpha_dev) * ...
                    obj.distance_dev + ...
                    obj.alpha_dev * ...
                    abs(dmin - obj.distance_mean);

            end
            % ------------------------------------------------------
            % Dynamic novelty threshold
            %
            % theta(t) = distance_mean + kappa*distance_dev
            % ------------------------------------------------------
            obj.dynamic_theta = ...
                obj.distance_mean + ...
                obj.kappa * obj.distance_dev;
            % ------------------------------------------------------
            % Bound dynamic threshold
            % ------------------------------------------------------
            obj.dynamic_theta = ...
                max( ...
                obj.theta_min, ...
                min(obj.dynamic_theta, obj.theta_max));

        end
        %% ========================================================
        % Online training
        %% ========================================================
        function y_pred = train(obj, x, y_t)

            % Force row-vector representation
            x = x(:)';

            % ------------------------------------------------------
            % Advance time
            % ------------------------------------------------------
            obj.time_step = ...
                obj.time_step + 1;

            % ------------------------------------------------------
            % Current learning rate
            % ------------------------------------------------------
            eta = obj.getLearningRate();

            % ======================================================
            % FIRST RULE
            % ======================================================
            if obj.num_rules == 0

                obj.addRule(x, y_t);

                % Initialize dynamic threshold state
                obj.distance_mean = 0.0;
                obj.distance_dev  = 0.0;
                obj.dynamic_theta = obj.theta;

                % First prediction through DENFIS
                y_pred = obj.predict(x);

                return;

            end

            % ======================================================
            % DISTANCE COMPUTATION
            % ======================================================
            d = ...
                zeros(1, obj.num_rules);

            for i = 1:obj.num_rules

                d(i) = ...
                    norm(x - obj.centers{i});

            end

            % ------------------------------------------------------
            % Winning rule
            % ------------------------------------------------------
            [dmin, ibest] = min(d);
            % ======================================================
            % UPDATE DYNAMIC THRESHOLD
            % ======================================================
            obj.updateDynamicThreshold(dmin);
            % ======================================================
            % NOVELTY DETECTION
            %
            % Create a rule if:
            %
            % dmin > dynamic_theta
            % and
            % m < m_max
            % ======================================================
            new_rule = false;

            if (dmin > obj.dynamic_theta) && ...
               (obj.num_rules < obj.m_max)

                % Create new rule
                obj.addRule(x, y_t);

                new_rule = true;

            end
            % ======================================================
            % UPDATE EXISTING WINNING RULE
            %
            % A newly created rule is not updated again using the
            % same sample.
            % ======================================================
            if ~new_rule

                % Retrieve winning rule parameters
                c = obj.centers{ibest};
                s = obj.sigmas(ibest);
                w = obj.consequents{ibest};
                % --------------------------------------------------
                % Update center
                % --------------------------------------------------
                obj.centers{ibest} = ...
                    c + eta*(x - c);

                % --------------------------------------------------
                % Update Gaussian width
                % --------------------------------------------------
                obj.sigmas(ibest) = ...
                    max( ...
                    s + eta*(mean(abs(x-c)) - s), ...
                    0.01);
                % --------------------------------------------------
                % Local rule output
                % --------------------------------------------------
                y_r = ...
                    obj.tsk_output(x, w);
                % --------------------------------------------------
                % Clipped prediction error
                % --------------------------------------------------
                err = ...
                    max(min(y_t-y_r, 100), -100);

                % --------------------------------------------------
                % Update TSK consequent
                % --------------------------------------------------
                w = ...
                    w + ...
                    eta*err*[1, x(1), x(2)];

                % Bound consequent parameters
                obj.consequents{ibest} = ...
                    max(min(w,1e6),-1e6);

            end
            % ======================================================
            % UPDATE RULE AGE AND UTILITY
            %
            % A_i <- A_i + 1
            %
            % U_i <- lambda*U_i
            % ======================================================
            for i = 1:obj.num_rules

                % Update age
                obj.rule_age(i) = ...
                    obj.rule_age(i) + 1;

                % Decay utility
                obj.rule_utility(i) = ...
                    obj.rule_utility(i) * obj.utility_decay;

            end
            % ======================================================
            % REWARD ACTIVE RULE
            %
            % U_i* <- U_i* + 1
            % ======================================================
            if new_rule

                % Newly created rule is the active rule
                ibest = obj.num_rules;

            end

            obj.rule_utility(ibest) = ...
                obj.rule_utility(ibest) + 1;
            % ======================================================
            % RULE MERGING
            % ======================================================
            obj.mergeRules();
            % ======================================================
            % RULE PRUNING
            %
            % Pruning criterion:
            %
            % A_i >= A_min
            % U_i < U_min
            % m > m_min
            % ======================================================
            obj.pruneRules();
            % ======================================================
            % FINAL DENFIS PREDICTION
            % ======================================================
            y_pred = ...
                obj.predict(x);

        end

        %% ========================================================
        % Rule merging
        %% ========================================================
        function mergeRules(obj)

            % Merging requires at least two rules
            if obj.num_rules <= 1

                return;

            end
            % Start pairwise search
            i = 1;

            while i <= obj.num_rules - 1

                j = i + 1;
                merged = false;

                while j <= obj.num_rules

                    % Distance between rule centers
                    d_center = ...
                        norm( ...
                        obj.centers{i} - ...
                        obj.centers{j});

                    % Difference between TSK consequents
                    d_consequent = ...
                        norm( ...
                        obj.consequents{i} - ...
                        obj.consequents{j});
                    % --------------------------------------------------
                    % Rule merging condition
                    %
                    % theta_merge is independent from the dynamic
                    % novelty threshold.
                    % --------------------------------------------------
                    if (d_center <= obj.theta_merge) && ...
                       (d_consequent <= obj.consequent_tol)

                        % ----------------------------------------------
                        % Utility-based weights
                        % ----------------------------------------------
                        qi = ...
                            obj.rule_utility(i) + 1;

                        qj = ...
                            obj.rule_utility(j) + 1;

                        qsum = qi + qj;

                        % ----------------------------------------------
                        % Merge centers
                        % ----------------------------------------------
                        c_merge = ...
                            (qi*obj.centers{i} + ...
                             qj*obj.centers{j}) / qsum;
                        % ----------------------------------------------
                        % Merge Gaussian widths
                        % ----------------------------------------------
                        sigma_merge = ...
                            (qi*obj.sigmas(i) + ...
                             qj*obj.sigmas(j)) / qsum;
                        % ----------------------------------------------
                        % Merge TSK consequents
                        % ----------------------------------------------
                        w_merge = ...
                            (qi*obj.consequents{i} + ...
                             qj*obj.consequents{j}) / qsum;
                        % ----------------------------------------------
                        % Merge age
                        % ----------------------------------------------
                        age_merge = ...
                            min( ...
                            obj.rule_age(i), ...
                            obj.rule_age(j));
                        % ----------------------------------------------
                        % Combine utilities
                        % ----------------------------------------------
                        utility_merge = ...
                            obj.rule_utility(i) + ...
                            obj.rule_utility(j);
                        % ----------------------------------------------
                        % Store merged rule in rule i
                        % ----------------------------------------------
                        obj.centers{i} = ...
                            c_merge;

                        obj.sigmas(i) = ...
                            max(sigma_merge, 0.01);

                        obj.consequents{i} = ...
                            max(min(w_merge,1e6),-1e6);

                        obj.rule_age(i) = ...
                            age_merge;

                        obj.rule_utility(i) = ...
                            utility_merge;

                        % ----------------------------------------------
                        % Remove rule j by shifting subsequent rules
                        % left
                        % ----------------------------------------------
                        for k = j:obj.num_rules-1

                            obj.centers{k} = ...
                                obj.centers{k+1};

                            obj.sigmas(k) = ...
                                obj.sigmas(k+1);

                            obj.consequents{k} = ...
                                obj.consequents{k+1};

                            obj.rule_age(k) = ...
                                obj.rule_age(k+1);

                            obj.rule_utility(k) = ...
                                obj.rule_utility(k+1);

                        end
                        % ----------------------------------------------
                        % Store old final index before reducing count
                        % ----------------------------------------------
                        lastIdx = obj.num_rules;

                        % Reduce rule count
                        obj.num_rules = ...
                            obj.num_rules - 1;
                        % ----------------------------------------------
                        % Clear unused final slot
                        % ----------------------------------------------
                        obj.centers{lastIdx} = ...
                            zeros(1,2);

                        obj.sigmas(lastIdx) = ...
                            0;

                        obj.consequents{lastIdx} = ...
                            zeros(1,3);

                        obj.rule_age(lastIdx) = ...
                            0;
                        obj.rule_utility(lastIdx) = ...
                            0;
                        % Successful merge
                        merged = true;

                        % Recheck merged rule against remaining rules
                        break;

                    end

                    j = j + 1;

                end
                % Continue to the next rule only if no merge occurred
                if ~merged

                    i = i + 1;

                end
            end
        end
        %% ========================================================
        % Rule pruning
        %
        % A rule i is pruned if:
        %
        % A_i >= A_min
        % AND
        % U_i < U_min
        % AND
        % m > m_min
        %% ========================================================
        function pruneRules(obj)

            % ------------------------------------------------------
            % Start from the first active rule
            % ------------------------------------------------------
            i = 1;

            while i <= obj.num_rules

                % ==================================================
                % Pruning criterion
                % ==================================================
                if (obj.rule_age(i) >= obj.min_rule_age) && ...
                   (obj.rule_utility(i) < obj.utility_min) && ...
                   (obj.num_rules > obj.m_min)

                    % ----------------------------------------------
                    % Remove rule i by shifting subsequent rules
                    % one position to the left
                    % ----------------------------------------------
                    for j = i:obj.num_rules-1

                        obj.centers{j} = ...
                            obj.centers{j+1};

                        obj.sigmas(j) = ...
                            obj.sigmas(j+1);

                        obj.consequents{j} = ...
                            obj.consequents{j+1};

                        obj.rule_age(j) = ...
                            obj.rule_age(j+1);

                        obj.rule_utility(j) = ...
                            obj.rule_utility(j+1);

                    end
                    % ----------------------------------------------
                    % Store final active position
                    % ----------------------------------------------
                    lastIdx = obj.num_rules;
                    % ----------------------------------------------
                    % Clear unused final storage position
                    % ----------------------------------------------
                    obj.centers{lastIdx} = ...
                        zeros(1,2);

                    obj.sigmas(lastIdx) = ...
                        0;

                    obj.consequents{lastIdx} = ...
                        zeros(1,3);

                    obj.rule_age(lastIdx) = ...
                        0;

                    obj.rule_utility(lastIdx) = ...
                        0;
                    % ----------------------------------------------
                    % Reduce active rule count
                    % ----------------------------------------------
                    obj.num_rules = ...
                        obj.num_rules - 1;
                    % Do not increment i.
                    %
                    % The rule shifted into position i must also be
                    % tested against the pruning criterion.
                else

                    % Current rule is retained
                    i = i + 1;

                end
            end
        end
        %% ========================================================
        % Prediction
        %% ========================================================
        function y_pred = predict(obj, x)

            % Force row-vector representation
            x = x(:)';
            % ------------------------------------------------------
            % No rules
            % ------------------------------------------------------
            if obj.num_rules < 1

                y_pred = 0;
                return;

            end
            % ======================================================
            % Distance calculation
            % ======================================================
            d = ...
                zeros(1, obj.num_rules);

            for i = 1:obj.num_rules

                d(i) = ...
                    norm(x - obj.centers{i});
            end
            % ======================================================
            % Select K nearest rules
            % ======================================================
            Kact = ...
                min(obj.K, obj.num_rules);

            [~,idx] = ...
                sort(d);

            idx = ...
                idx(1:Kact);
            % ======================================================
            % Compute Gaussian activations and local outputs
            % ======================================================
            acts = ...
                zeros(1, Kact);
            outs = ...
                zeros(1, Kact);
            for k = 1:Kact

                r = idx(k);
                % Gaussian activation
                acts(k) = ...
                    obj.gaussian( ...
                    x, ...
                    obj.centers{r}, ...
                    obj.sigmas(r));
                % Local TSK output
                outs(k) = ...
                    obj.tsk_output( ...
                    x, ...
                    obj.consequents{r});

            end
            % ======================================================
            % Weighted fuzzy aggregation
            % ======================================================
            S = sum(acts);

            if S < 1e-10

                % Fallback if all activations are negligible
                y_pred = ...
                    mean(outs);
            else

                y_pred = ...
                    sum(acts .* outs) / S;
            end
            % ======================================================
            % Final output safeguard
            % ======================================================
            if isnan(y_pred) || ...
               isinf(y_pred) || ...
               abs(y_pred) > 1e6

                y_pred = 0;

            end
        end

        %% ========================================================
        % Get number of active rules
        %% ========================================================
        function n = getNumRules(obj)

            n = ...
                obj.num_rules;
        end
        %% ========================================================
        % Get current dynamic threshold
        %% ========================================================
        function theta_current = getDynamicThreshold(obj)

            theta_current = ...
                obj.dynamic_theta;

        end
        %% ========================================================
        % Get running distance statistics
        %% ========================================================
        function [dmean,ddev] = getDistanceStatistics(obj)

            dmean = ...
                obj.distance_mean;

            ddev = ...
                obj.distance_dev;
        end
    end
end
