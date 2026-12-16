%# DENFIS MATLAB Version 16/12/2026


%% =====================FLOYD L. MABIALA=========================
%% ===========+++++++++++DENFIS Model+++++++++++=================
%# Dynamic Evolving Neuro-Fuzzy Inference System (DENFIS) — MATLAB Class

%An object-oriented MATLAB implementation of the **Dynamic Evolving Neuro-Fuzzy Inference System (DENFIS)**, developed as part of a PhD research project. 

%## Key Features
%- **Online Rule Generation:** Dynamically creates fuzzy rules in real time as new data arrives.
%- **Rule Pruning:** Removes redundant or inactive rules using a **static distance threshold** parameter to keep the model compact.
%- **Simulink Integration:** Implemented in MATLAB/Simulink for a MPPT **DC-DC converter control system** in a **Wind Energy Conversion System (WECS)**.


classdef DENFISCL2 < handle
    % DENFISCL
    % Dynamic Evolving Neural-Fuzzy Inference System
    % With online learning, rule aging, and pruning
    % Safe for Simulink (extrinsic use)

    properties
        % Hyperparameters
        m_max   % Max rules
        theta        % Distance threshold for novelty
        K              % Nearest neighbors for prediction
        lr              % Learning rate (default
        init_sigma  % Initial Gaussian width

        % Rule storage
        centers
        sigmas
        consequents

        % Rule management
        num_rules
        rule_age
        rule_utility
        time_step

        % Pruning parameters
        utility_decay
        utility_min
        min_rule_age
    end

    methods

        %% ------------------------------------------------------------
        % Constructor
        %% ------------------------------------------------------------
        function obj = DENFISCL2(m_max, theta, K, lr, init_sigma)

            if nargin < 1, m_max = 50; end
            if nargin < 2, theta = 0.25; end
            if nargin < 3, K = 3; end
            if nargin < 4, lr = 0.05; end
            if nargin < 5, init_sigma = 0.3; end

            obj.m_max = m_max;
            obj.theta = theta;
            obj.K = K;
            obj.lr = lr;
            obj.init_sigma = init_sigma;

            % Pruning defaults (robust)
            obj.utility_decay = 0.995;
            obj.utility_min   = 1e-3;
            obj.min_rule_age  = 50;

            % Preallocation (codegen-safe)
            obj.centers     = cell(1, m_max);
            obj.sigmas      = zeros(1, m_max);
            obj.consequents = cell(1, m_max);
            obj.rule_age    = zeros(1, m_max);
            obj.rule_utility= zeros(1, m_max);

            for i = 1:m_max
                obj.centers{i}     = zeros(1,2);
                obj.consequents{i}= zeros(1,3);
            end

            obj.num_rules = 0;
            obj.time_step = 0;
        end

        %% ------------------------------------------------------------
        function mu = gaussian(~, x, c, sigma)
            sigma = max(sigma, 0.01);
            d2 = sum((x - c).^2);
            e = -d2 / (2*sigma^2);
            if e < -700
                mu = 0;
            else
                mu = exp(e);
            end
        end

        %% ------------------------------------------------------------
        function y = tsk_output(~, x, w)
            w = max(min(w,1e6),-1e6);
            y = w(1) + w(2)*x(1) + w(3)*x(2);
            y = max(min(y,1e6),-1e6);
        end

        %% ------------------------------------------------------------
        function addRule(obj, center, y)
            obj.num_rules = obj.num_rules + 1;
            idx = obj.num_rules;

            obj.centers{idx}      = center;
            obj.sigmas(idx)       = obj.init_sigma;
            obj.consequents{idx}  = [y, 0, 0];
            obj.rule_age(idx)     = 0;
            obj.rule_utility(idx) = 1.0;
        end

        %% ------------------------------------------------------------
        function y_pred = train(obj, x, y_t)

            x = x(:)';
            obj.time_step = obj.time_step + 1;

            % --- First rule ---
            if obj.num_rules == 0
                obj.addRule(x, y_t);
                y_pred = y_t;
                return;
            end

            % --- Distance computation ---
            d = zeros(1, obj.num_rules);
            for i = 1:obj.num_rules
                d(i) = norm(x - obj.centers{i});
            end

            [dmin, ibest] = min(d);

            % --- Novelty detection ---
            if (dmin > obj.theta) && (obj.num_rules < obj.m_max)
                obj.addRule(x, y_t);
                y_pred = y_t;
                return;
            end

            % --- Winning rule update ---
            c = obj.centers{ibest};
            s = obj.sigmas(ibest);
            w = obj.consequents{ibest};

            obj.centers{ibest} = c + obj.lr*(x - c);
            obj.sigmas(ibest)  = max(s + obj.lr*(mean(abs(x-c))-s),0.01);

            y_r = obj.tsk_output(x, w);
            err = max(min(y_t - y_r,100),-100);

            w = w + obj.lr * err * [1, x(1), x(2)];
            obj.consequents{ibest} = max(min(w,1e6),-1e6);

            % --- Update utilities & age ---
            for i = 1:obj.num_rules
                obj.rule_age(i) = obj.rule_age(i) + 1;
                obj.rule_utility(i) = obj.rule_utility(i)*obj.utility_decay;
            end

            obj.rule_utility(ibest) = obj.rule_utility(ibest) + 1;

            % --- Prune weak rules ---
            obj.pruneRules();

            % --- Final prediction ---
            y_pred = obj.predict(x);
        end

        %% ------------------------------------------------------------
        function pruneRules(obj)

            if obj.num_rules <= 1
                return;
            end

            i = 1;
            while i <= obj.num_rules
                if obj.rule_age(i) > obj.min_rule_age && ...
                   obj.rule_utility(i) < obj.utility_min && ...
                   obj.num_rules > 1

                    % Shift left
                    for j = i:obj.num_rules-1
                        obj.centers{j}      = obj.centers{j+1};
                        obj.sigmas(j)       = obj.sigmas(j+1);
                        obj.consequents{j}  = obj.consequents{j+1};
                        obj.rule_age(j)     = obj.rule_age(j+1);
                        obj.rule_utility(j) = obj.rule_utility(j+1);
                    end

                    obj.num_rules = obj.num_rules - 1;
                else
                    i = i + 1;
                end
            end
        end

        %% ------------------------------------------------------------
        function y_pred = predict(obj, x)

            x = x(:)';

            if obj.num_rules < 1
                y_pred = 0;
                return;
            end

            d = zeros(1, obj.num_rules);
            for i = 1:obj.num_rules
                d(i) = norm(x - obj.centers{i});
            end

            Kact = min(obj.K, obj.num_rules);
            [~, idx] = sort(d);
            idx = idx(1:Kact);

            acts = zeros(1, Kact);
            outs = zeros(1, Kact);

            for k = 1:Kact
                r = idx(k);
                acts(k) = obj.gaussian(x, obj.centers{r}, obj.sigmas(r));
                outs(k) = obj.tsk_output(x, obj.consequents{r});
            end

            S = sum(acts);
            if S < 1e-10
                y_pred = mean(outs);
            else
                y_pred = sum(acts .* outs) / S;
            end

            if isnan(y_pred) || isinf(y_pred) || abs(y_pred) > 1e6
                y_pred = 0;
            end
        end

        %% ------------------------------------------------------------
        function n = getNumRules(obj)
            n = obj.num_rules;
        end

    end
end
